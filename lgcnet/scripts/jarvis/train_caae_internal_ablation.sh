#!/usr/bin/env bash
# Internal CAAE ablations for JARVIS Ehull, formation energy, and MBJ bandgap.
#
# The completed full-model runs remain the control.  This script changes one
# CAAE component at a time while keeping the split, model seed, training
# budget and property-specific head/projector fixed.  USE_MVN controls whether
# the virtual-node bridge is present; it defaults to the current full model.
#
# Default GPU slots:
#   GPU 1: one process
#   GPU 4: one process
#   GPU 5: two processes
# Repeating GPU 5 in GPU_IDS intentionally creates its second slot.
#
# Examples:
#   bash scripts/jarvis/train_caae_internal_ablation.sh
#   SEEDS="0" CANDIDATES="no_oxidation_stats no_element_context" \
#     bash scripts/jarvis/train_caae_internal_ablation.sh
#   CANDIDATES="no_position_embedding one_formula_layer" \
#     bash scripts/jarvis/train_caae_internal_ablation.sh
#
# Available candidates:
#   full                     optional control rerun
#   no_oxidation_stats       remove four latent-state summary scalars
#   no_reduced_formula       use unreduced atom-count formula tokens
#   no_global_context        retain only the element-resolved context branch
#   no_element_context       retain only the graph-level context branch
#   no_fusion_gate           replace the learned gate with additive fusion
#   ehull_mlp_projector      replace Ehull Fourier-KAN projector with an MLP
#   no_position_embedding    supplementary encoder-design ablation
#   one_formula_layer        supplementary encoder-depth ablation

set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LGCNET_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${LGCNET_DIR}"

# ============================================================
# Visible runtime configuration
# ============================================================
SEEDS="${SEEDS:-0 1 2 3}"
TARGETS="${TARGETS:-ehull formation_energy_peratom}"
CANDIDATES="${CANDIDATES:-no_oxidation_stats no_reduced_formula no_global_context no_element_context no_fusion_gate ehull_mlp_projector}"

# GPU_IDS is a list of process slots, not merely a list of unique devices.
GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

DATASET_NAME="${DATASET_NAME:-jarvis_local}"
DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/jarvis/jdft_3d-8-18-2021.json}"
SPLIT_STRATEGY="${SPLIT_STRATEGY:-random}"
SPLIT_SEED="${SPLIT_SEED:-123}"

EPOCHS="${EPOCHS:-600}"
BATCH_SIZE="${BATCH_SIZE:-64}"
BATCH_ACCUMULATION="${BATCH_ACCUMULATION:-1}"
LR_EHULL="${LR_EHULL:-0.0005}"
LR_FORMATION="${LR_FORMATION:-0.0005}"
LR_MBJ="${LR_MBJ:-0.001}"
WARMUP="${WARMUP:-0.01}"

VIRTUAL_DROPOUT="${VIRTUAL_DROPOUT:-0.10}"
USE_MVN="${USE_MVN:-true}"
EHULL_CONTEXT_DROPOUT="${EHULL_CONTEXT_DROPOUT:-0.10}"
FORMATION_CONTEXT_DROPOUT="${FORMATION_CONTEXT_DROPOUT:-0.15}"
MBJ_CONTEXT_DROPOUT="${MBJ_CONTEXT_DROPOUT:-0.10}"

WORKERS="${WORKERS:-4}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"
THREADS="${THREADS:-4}"
INTEROP_THREADS="${INTEROP_THREADS:-1}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
FULL_METRICS_EVERY="${FULL_METRICS_EVERY:-0}"

RESULT_GROUP="${RESULT_GROUP:-xiaoron/jarvis_caae_internal_ablation}"
WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-jarvis-caae-internal-ablation}"
LOG_DIR="${LOG_DIR:-logs/jarvis_caae_internal_ablation}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"

CPU_LIB_THREADS="${CPU_LIB_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${CPU_LIB_THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${CPU_LIB_THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${CPU_LIB_THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${CPU_LIB_THREADS}}"

read -r -a GPU_SLOTS <<< "${GPU_IDS}"
if (( ${#GPU_SLOTS[@]} == 0 )); then
    echo "[error] GPU_IDS is empty" >&2
    exit 2
fi
if (( MAX_PARALLEL < 1 || MAX_PARALLEL > ${#GPU_SLOTS[@]} )); then
    echo "[error] MAX_PARALLEL must be between 1 and ${#GPU_SLOTS[@]}" >&2
    exit 2
fi
if (( BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1) )); then
    echo "[error] Dynamic slot scheduling requires Bash >= 5.1" >&2
    exit 2
fi
if [[ ! -f "${DATASET_PATH}" ]]; then
    echo "[error] DATASET_PATH does not exist: ${DATASET_PATH}" >&2
    exit 2
fi

bool_true() {
    case "${1:-false}" in
        true|TRUE|True|1|yes|YES|Yes|on|ON|On) return 0 ;;
        *) return 1 ;;
    esac
}

declare -a SLOT_PIDS=()
declare -A PID_TO_SLOT=()
RUNNING_JOBS=0
FAILED_STATUS=0
FREE_SLOT=-1

wait_one_job() {
    local finished_pid=""
    local status=0
    set +e
    wait -n -p finished_pid
    status=$?
    set -e

    if [[ -z "${finished_pid}" || -z "${PID_TO_SLOT[${finished_pid}]:-}" ]]; then
        echo "[error] Could not identify the completed GPU slot" >&2
        exit 2
    fi

    local slot="${PID_TO_SLOT[${finished_pid}]}"
    if (( status != 0 )); then
        FAILED_STATUS=1
        echo "[failed] pid=${finished_pid} gpu=${GPU_SLOTS[${slot}]} status=${status}" >&2
    else
        echo "[free] pid=${finished_pid} gpu=${GPU_SLOTS[${slot}]}"
    fi
    unset "SLOT_PIDS[${slot}]"
    unset "PID_TO_SLOT[${finished_pid}]"
    RUNNING_JOBS=$((RUNNING_JOBS - 1))
}

acquire_slot() {
    while true; do
        local slot
        for ((slot = 0; slot < MAX_PARALLEL; slot++)); do
            if [[ -z "${SLOT_PIDS[${slot}]:-}" ]]; then
                FREE_SLOT="${slot}"
                return 0
            fi
        done
        wait_one_job
    done
}

drain_jobs() {
    while (( RUNNING_JOBS > 0 )); do
        wait_one_job
    done
    if (( FAILED_STATUS != 0 )); then
        echo "[error] At least one run failed; inspect ${LOG_DIR}" >&2
        exit 1
    fi
}

validate_candidate() {
    case "$1" in
        full|no_oxidation_stats|no_reduced_formula|no_global_context|\
        no_element_context|no_fusion_gate|ehull_mlp_projector|\
        no_position_embedding|one_formula_layer) return 0 ;;
        *)
            echo "[error] Unknown candidate '$1'" >&2
            exit 2
            ;;
    esac
}

launch_run() {
    local candidate="$1"
    local seed="$2"
    local target="$3"

    validate_candidate "${candidate}"
    if [[ "${candidate}" == "ehull_mlp_projector" && "${target}" != "ehull" ]]; then
        return 0
    fi
    if [[ "${target}" != "ehull" && "${target}" != "formation_energy_peratom" && "${target}" != "mbj_bandgap" ]]; then
        echo "[error] Unsupported target '${target}'" >&2
        exit 2
    fi

    local run_tag="${candidate}_seed${seed}_${target}"
    local run_name="${RESULT_GROUP}/${run_tag}"
    local result_file="results/${run_name}/${seed}/test/stats.json"
    local log_file="${LOG_DIR}/${run_tag}.log"
    if bool_true "${SKIP_EXISTING}" && [[ -f "${result_file}" ]]; then
        echo "[skip] ${result_file} already exists"
        return 0
    fi

    local use_reduced=true
    local use_element=true
    local use_fourier=false
    local formula_layers=2
    local property_head="legacy"
    local context_dropout="${EHULL_CONTEXT_DROPOUT}"
    local learning_rate="${LR_EHULL}"
    local -a ablation_args=()

    case "${target}" in
        ehull)
            use_fourier=true
            ;;
        formation_energy_peratom)
            property_head="composition_residual"
            context_dropout="${FORMATION_CONTEXT_DROPOUT}"
            learning_rate="${LR_FORMATION}"
            ;;
        mbj_bandgap)
            property_head="legacy"
            context_dropout="${MBJ_CONTEXT_DROPOUT}"
            learning_rate="${LR_MBJ}"
            ;;
    esac

    case "${candidate}" in
        full) ;;
        no_oxidation_stats)
            ablation_args+=(--bertos_no_oxidation_stats)
            ;;
        no_reduced_formula)
            use_reduced=false
            ;;
        no_global_context)
            ablation_args+=(--bertos_no_global_context)
            ;;
        no_element_context)
            use_element=false
            use_fourier=false
            ;;
        no_fusion_gate)
            ablation_args+=(--bertos_no_fusion_gate)
            ;;
        ehull_mlp_projector)
            use_fourier=false
            ;;
        no_position_embedding)
            ablation_args+=(--bertos_no_position_embedding)
            ;;
        one_formula_layer)
            formula_layers=1
            ;;
    esac

    local -a composition_args=(
        --use_composition_fingerprint
        --bertos_max_formula_tokens 100
        --bertos_num_layers "${formula_layers}"
        --bertos_num_heads 4
        --context_dropout "${context_dropout}"
    )
    if bool_true "${use_reduced}"; then
        composition_args+=(--bertos_reduce_formula_tokens)
    fi
    if bool_true "${use_element}"; then
        composition_args+=(--bertos_element_context)
    fi
    if bool_true "${use_fourier}"; then
        composition_args+=(
            --bertos_fourier_element_projector
            --bertos_element_kan_harmonics 1
            --bertos_element_kan_hidden_dim 96
            --bertos_element_kan_dropout 0.0
        )
    fi

    local -a model_args=(
        --num_layers 4
        --dim_in 256
        --dim_rbf 64
    )
    if bool_true "${USE_MVN}"; then
        model_args+=(
            --use_virtual_bridge
            --virtual_num_nodes 8
            --virtual_hidden_dim 256
            --virtual_num_heads 4
            --virtual_basis_dim 16
            --virtual_dropout "${VIRTUAL_DROPOUT}"
            --virtual_position interleave
            --virtual_mix_slots
        )
    fi

    acquire_slot
    local slot="${FREE_SLOT}"
    local gpu="${GPU_SLOTS[${slot}]}"
    mkdir -p "${LOG_DIR}"

    echo "[run] candidate=${candidate} seed=${seed} target=${target} gpu=${gpu} slot=${slot}"
    CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
        --seed "${seed}" \
        --name "${run_name}" \
        --model LGCNet \
        --dataset "${DATASET_NAME}" \
        --dataset_path "${DATASET_PATH}" \
        --figshare_target "${target}" \
        --wandb_project "${WANDB_PROJECT}" \
        --split_strategy "${SPLIT_STRATEGY}" \
        --split_seed "${SPLIT_SEED}" \
        --property_head "${property_head}" \
        --batch "${BATCH_SIZE}" \
        --batch_accumulation "${BATCH_ACCUMULATION}" \
        --epochs "${EPOCHS}" \
        --lr "${learning_rate}" \
        --warmup "${WARMUP}" \
        --workers "${WORKERS}" \
        --eval_workers "${EVAL_WORKERS}" \
        --threads "${THREADS}" \
        --interop_threads "${INTEROP_THREADS}" \
        --prefetch_factor "${PREFETCH_FACTOR}" \
        --full_metrics_every "${FULL_METRICS_EVERY}" \
        "${model_args[@]}" \
        "${composition_args[@]}" \
        "${ablation_args[@]}" \
        --save_test_predictions \
        --disable_tqdm > "${log_file}" 2>&1 &

    local pid=$!
    SLOT_PIDS[${slot}]="${pid}"
    PID_TO_SLOT[${pid}]="${slot}"
    RUNNING_JOBS=$((RUNNING_JOBS + 1))
}

echo "============================================================"
echo "[start] CAAE internal ablations"
echo "        candidates=${CANDIDATES}"
echo "        seeds=${SEEDS}"
echo "        targets=${TARGETS}"
echo "        gpu_slots=${GPU_IDS} max_parallel=${MAX_PARALLEL}"
echo "        use_mvn=${USE_MVN}"
echo "        split=${SPLIT_STRATEGY} split_seed=${SPLIT_SEED}"
echo "        result_group=${RESULT_GROUP}"
echo "============================================================"

# The target loop is innermost so Ehull and formation energy for the same
# candidate and seed enter the scheduler consecutively.
for candidate in ${CANDIDATES}; do
    for seed in ${SEEDS}; do
        for target in ${TARGETS}; do
            launch_run "${candidate}" "${seed}" "${target}"
        done
    done
done

drain_jobs
echo "[done] CAAE internal ablations completed"
