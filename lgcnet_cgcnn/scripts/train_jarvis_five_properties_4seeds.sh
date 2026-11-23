#!/usr/bin/env bash
set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


# ============================================================
# Visible runtime configuration. GPU IDs are process slots, so repeated IDs
# intentionally place more than one training process on a physical GPU.
# ============================================================
GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/jarvis/jdft_3d-8-18-2021.json}"
CACHE_DIR="${CACHE_DIR:-${RELEASE_ROOT}/data/jarvis/cgcnn_lgc_graph_cache}"
RESULTS_DIR="${RESULTS_DIR:-results}"
RUN_GROUP="${RUN_GROUP:-jarvis_best_five_4seeds}"
LOG_DIR="${LOG_DIR:-logs/${RUN_GROUP}}"
SEEDS_TEXT="${SEEDS:-0 1 2 3}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
PRECOMPUTE="${PRECOMPUTE:-true}"
PRECOMPUTE_WORKERS="${PRECOMPUTE_WORKERS:-8}"

# Experiment profile. Defaults reproduce all results made with this script
# before the official-CGCNN compatibility options were added.
FRAMEWORK="${FRAMEWORK:-full}"
PROPERTY_PROFILE="${PROPERTY_PROFILE:-matched}"
EHULL_SPLIT_STRATEGY="${EHULL_SPLIT_STRATEGY:-reduced_formula_group}"
CGCNN_HEAD_ORDER="${CGCNN_HEAD_ORDER:-current}"
TARGET_SET="${TARGET_SET:-five}"
FORMATION_COMPOSITION_DROPOUT="${FORMATION_COMPOSITION_DROPOUT:-}"

EPOCHS="${EPOCHS:-600}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-0.001}"
WARMUP="${WARMUP:-0.01}"
OPTIMIZER="${OPTIMIZER:-adam}"
MOMENTUM="${MOMENTUM:-0.9}"
LOSS="${LOSS:-mae}"
SCHEDULER="${SCHEDULER:-onecycle}"
LR_MILESTONES="${LR_MILESTONES:-100,150}"
WORKERS="${WORKERS:-4}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
MEMORY_CACHE_SIZE="${MEMORY_CACHE_SIZE:-8192}"
SPLIT_SEED="${SPLIT_SEED:-123}"
RADIUS="${RADIUS:-5.0}"
MAX_NUM_NBR="${MAX_NUM_NBR:-25}"
DISTANCE_STEP="${DISTANCE_STEP:-0.07936507936507936}"
ATOM_FEA_LEN="${ATOM_FEA_LEN:-256}"
N_CONV="${N_CONV:-4}"
H_FEA_LEN="${H_FEA_LEN:-128}"
N_HIDDEN="${N_HIDDEN:-1}"

read -r -a GPU_LIST <<< "${GPU_IDS}"
read -r -a SEED_LIST <<< "${SEEDS_TEXT}"
NUM_SLOTS=${#GPU_LIST[@]}
if (( NUM_SLOTS != 3 && NUM_SLOTS != 4 )); then
    echo "[error] This scheduler supports exactly 3 or 4 GPU process slots." >&2
    exit 2
fi
if (( MAX_PARALLEL != NUM_SLOTS )); then
    echo "[error] MAX_PARALLEL must equal the number of entries in GPU_IDS." >&2
    exit 2
fi
if (( ${#SEED_LIST[@]} != 4 )); then
    echo "[error] Exactly four model seeds are required." >&2
    exit 2
fi
if [[ "${FRAMEWORK}" != "baseline" && "${FRAMEWORK}" != "global" && \
      "${FRAMEWORK}" != "composition" && "${FRAMEWORK}" != "full" ]]; then
    echo "[error] FRAMEWORK must be baseline, global, composition, or full." >&2
    exit 2
fi
if [[ "${PROPERTY_PROFILE}" != "matched" && "${PROPERTY_PROFILE}" != "official" ]]; then
    echo "[error] PROPERTY_PROFILE must be matched or official." >&2
    exit 2
fi
if [[ "${TARGET_SET}" != "five" && "${TARGET_SET}" != "ehull" && \
      "${TARGET_SET}" != "formation_ehull" ]]; then
    echo "[error] TARGET_SET must be five, ehull, or formation_ehull." >&2
    exit 2
fi
if [[ ! -f "${DATASET_PATH}" ]]; then
    echo "[error] JARVIS JSON not found: ${DATASET_PATH}" >&2
    exit 2
fi

mkdir -p "${LOG_DIR}" "${CACHE_DIR}"

common_args=(
    --dataset-format jarvis_json
    --framework "${FRAMEWORK}"
    --epochs "${EPOCHS}"
    --batch-size "${BATCH_SIZE}"
    --workers "${WORKERS}"
    --eval-workers "${EVAL_WORKERS}"
    --prefetch-factor "${PREFETCH_FACTOR}"
    --cache-size "${MEMORY_CACHE_SIZE}"
    --lr "${LR}"
    --optimizer "${OPTIMIZER}"
    --momentum "${MOMENTUM}"
    --loss "${LOSS}"
    --scheduler "${SCHEDULER}"
    --lr-milestones "${LR_MILESTONES}"
    --warmup "${WARMUP}"
    --split-seed "${SPLIT_SEED}"
    --radius "${RADIUS}"
    --max-num-nbr "${MAX_NUM_NBR}"
    --distance-step "${DISTANCE_STEP}"
    --jarvis-cache-dir "${CACHE_DIR}"
    --atom-fea-len "${ATOM_FEA_LEN}"
    --n-conv "${N_CONV}"
    --h-fea-len "${H_FEA_LEN}"
    --n-hidden "${N_HIDDEN}"
    --cgcnn-head-order "${CGCNN_HEAD_ORDER}"
    --virtual-num-nodes 8
    --virtual-hidden-dim 256
    --virtual-num-heads 4
    --virtual-basis-dim 16
    --virtual-dropout 0.1
    --virtual-mix-slots
    --max-formula-tokens 100
    --composition-num-layers 2
    --composition-num-heads 4
    --composition-dropout 0.1
)

if [[ "${PRECOMPUTE}" == "true" ]]; then
    echo "[precompute] building/reusing property-independent JARVIS graph cache"
    CUDA_VISIBLE_DEVICES="" python train.py "${DATASET_PATH}" \
        --target formation_energy_peratom \
        --precompute-only \
        --precompute-workers "${PRECOMPUTE_WORKERS}" \
        "${common_args[@]}" \
        > "${LOG_DIR}/precompute.log" 2>&1
    echo "[precompute] complete"
fi

bool_true() {
    case "${1:-false}" in
        true|TRUE|True|1|yes|YES|Yes|on|ON|On) return 0 ;;
        *) return 1 ;;
    esac
}

run_job() {
    local gpu="$1"
    local target="$2"
    local seed="$3"
    local result_file="${RESULTS_DIR}/${RUN_GROUP}/${target}/${seed}/test/stats.json"
    local log_file="${LOG_DIR}/${target}_seed${seed}_gpu${gpu}.log"
    if bool_true "${SKIP_EXISTING}" && [[ -f "${result_file}" ]]; then
        echo "[skip] target=${target} seed=${seed} already complete"
        return 0
    fi

    local property_args=()
    if [[ "${PROPERTY_PROFILE}" == "official" ]]; then
        # Strict CGCNN prediction head for every property. Framework-specific
        # composition heads are intentionally excluded from this reference.
        property_args=(
            --property-head legacy
            --split-strategy random
            --reduce-formula-tokens
            --no-use-element-context
        )
    else
      case "${target}" in
        ehull)
            property_args=(
                --property-head legacy
                --split-strategy "${EHULL_SPLIT_STRATEGY}"
                --reduce-formula-tokens
                --use-element-context
                --use-fourier-element-projector
                --element-kan-harmonics 1
                --element-kan-hidden-dim 96
                --element-kan-dropout 0.0
            )
            ;;
        mbj_bandgap)
            property_args=(
                --property-head legacy
                --split-strategy random
                --no-reduce-formula-tokens
                --no-use-element-context
            )
            ;;
        formation_energy_peratom|optb88vdw_total_energy)
            property_args=(
                --property-head composition_residual
                --split-strategy random
                --reduce-formula-tokens
                --use-element-context
            )
            ;;
        optb88vdw_bandgap)
            property_args=(
                --property-head legacy
                --split-strategy random
                --reduce-formula-tokens
                --use-element-context
            )
            ;;
        *)
            echo "[error] unknown target: ${target}" >&2
            return 2
            ;;
      esac
      if [[ "${target}" == "formation_energy_peratom" && \
            -n "${FORMATION_COMPOSITION_DROPOUT}" ]]; then
          property_args+=(
              --composition-dropout "${FORMATION_COMPOSITION_DROPOUT}"
          )
      fi
    fi

    echo "[run] gpu=${gpu} target=${target} seed=${seed} log=${log_file}"
    CUDA_VISIBLE_DEVICES="${gpu}" python train.py "${DATASET_PATH}" \
        --target "${target}" \
        --name "${RUN_GROUP}/${target}" \
        --results-dir "${RESULTS_DIR}" \
        --seed "${seed}" \
        "${common_args[@]}" \
        "${property_args[@]}" \
        > "${log_file}" 2>&1
}

barrier_dir="$(mktemp -d "${TMPDIR:-/tmp}/cgcnn-lgc-barrier.XXXXXX")"
cleanup() {
    rm -rf "${barrier_dir}"
}
trap cleanup EXIT

worker() {
    local slot="$1"
    local gpu="$2"
    shift 2
    local status=0
    local task target seed
    for task in "$@"; do
        target="${task%%:*}"
        seed="${task##*:}"
        if ! run_job "${gpu}" "${target}" "${seed}"; then
            status=1
            break
        fi
    done
    touch "${barrier_dir}/slot-${slot}.done"
    # End barrier: all persistent workers exit together after their queues.
    while (( $(find "${barrier_dir}" -maxdepth 1 -name 'slot-*.done' | wc -l) < NUM_SLOTS )); do
        sleep 5
    done
    return "${status}"
}

s0="${SEED_LIST[0]}"
s1="${SEED_LIST[1]}"
s2="${SEED_LIST[2]}"
s3="${SEED_LIST[3]}"

pids=()
if [[ "${TARGET_SET}" == "ehull" ]]; then
    if (( NUM_SLOTS == 4 )); then
        # One equal-cost seed per process slot.
        worker 0 "${GPU_LIST[0]}" "ehull:${s0}" & pids+=("$!")
        worker 1 "${GPU_LIST[1]}" "ehull:${s1}" & pids+=("$!")
        worker 2 "${GPU_LIST[2]}" "ehull:${s2}" & pids+=("$!")
        worker 3 "${GPU_LIST[3]}" "ehull:${s3}" & pids+=("$!")
    else
        # Four equal-cost runs on three slots. Slot zero processes two seeds.
        worker 0 "${GPU_LIST[0]}" "ehull:${s0}" "ehull:${s3}" & pids+=("$!")
        worker 1 "${GPU_LIST[1]}" "ehull:${s1}" & pids+=("$!")
        worker 2 "${GPU_LIST[2]}" "ehull:${s2}" & pids+=("$!")
    fi
elif [[ "${TARGET_SET}" == "formation_ehull" ]]; then
    if (( NUM_SLOTS == 4 )); then
        # Two equal-size tasks per slot; each slot owns one model seed.
        worker 0 "${GPU_LIST[0]}" \
            "ehull:${s0}" "formation_energy_peratom:${s0}" & pids+=("$!")
        worker 1 "${GPU_LIST[1]}" \
            "ehull:${s1}" "formation_energy_peratom:${s1}" & pids+=("$!")
        worker 2 "${GPU_LIST[2]}" \
            "ehull:${s2}" "formation_energy_peratom:${s2}" & pids+=("$!")
        worker 3 "${GPU_LIST[3]}" \
            "ehull:${s3}" "formation_energy_peratom:${s3}" & pids+=("$!")
    else
        # Balanced 3-slot fallback for eight approximately equal-size tasks.
        worker 0 "${GPU_LIST[0]}" \
            "ehull:${s0}" "formation_energy_peratom:${s0}" \
            "ehull:${s3}" & pids+=("$!")
        worker 1 "${GPU_LIST[1]}" \
            "ehull:${s1}" "formation_energy_peratom:${s1}" \
            "formation_energy_peratom:${s3}" & pids+=("$!")
        worker 2 "${GPU_LIST[2]}" \
            "ehull:${s2}" "formation_energy_peratom:${s2}" & pids+=("$!")
    fi
elif (( NUM_SLOTS == 4 )); then
    # Exactly balanced by seed: every slot gets four ~55k tasks and one MBJ
    # task. Repeated GPU IDs therefore create two concurrent processes/GPU.
    worker 0 "${GPU_LIST[0]}" \
        "ehull:${s0}" "formation_energy_peratom:${s0}" \
        "optb88vdw_bandgap:${s0}" "optb88vdw_total_energy:${s0}" \
        "mbj_bandgap:${s0}" & pids+=("$!")
    worker 1 "${GPU_LIST[1]}" \
        "ehull:${s1}" "formation_energy_peratom:${s1}" \
        "optb88vdw_bandgap:${s1}" "optb88vdw_total_energy:${s1}" \
        "mbj_bandgap:${s1}" & pids+=("$!")
    worker 2 "${GPU_LIST[2]}" \
        "ehull:${s2}" "formation_energy_peratom:${s2}" \
        "optb88vdw_bandgap:${s2}" "optb88vdw_total_energy:${s2}" \
        "mbj_bandgap:${s2}" & pids+=("$!")
    worker 3 "${GPU_LIST[3]}" \
        "ehull:${s3}" "formation_energy_peratom:${s3}" \
        "optb88vdw_bandgap:${s3}" "optb88vdw_total_energy:${s3}" \
        "mbj_bandgap:${s3}" & pids+=("$!")
else
    # Three LPT-style queues. MBJ has ~18k rows versus ~55k for the other tasks.
    worker 0 "${GPU_LIST[0]}" \
        "ehull:${s0}" "formation_energy_peratom:${s0}" \
        "optb88vdw_bandgap:${s0}" "optb88vdw_total_energy:${s0}" \
        "ehull:${s3}" "formation_energy_peratom:${s3}" & pids+=("$!")
    worker 1 "${GPU_LIST[1]}" \
        "ehull:${s1}" "formation_energy_peratom:${s1}" \
        "optb88vdw_bandgap:${s1}" "optb88vdw_total_energy:${s1}" \
        "optb88vdw_bandgap:${s3}" "mbj_bandgap:${s0}" \
        "mbj_bandgap:${s1}" & pids+=("$!")
    worker 2 "${GPU_LIST[2]}" \
        "ehull:${s2}" "formation_energy_peratom:${s2}" \
        "optb88vdw_bandgap:${s2}" "optb88vdw_total_energy:${s2}" \
        "optb88vdw_total_energy:${s3}" "mbj_bandgap:${s2}" \
        "mbj_bandgap:${s3}" & pids+=("$!")
fi

failed=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        failed=1
    fi
done
if (( failed != 0 )); then
    echo "[error] at least one training queue failed; inspect ${LOG_DIR}" >&2
    exit 1
fi

echo "[done] JARVIS target_set=${TARGET_SET} completed: ${RESULTS_DIR}/${RUN_GROUP}"
