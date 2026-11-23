#!/usr/bin/env bash
# Shared runner for matched MP bulk/shear experiments on the MEGNet splits.

set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LGCNET_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${LGCNET_DIR}"

SEEDS="${SEEDS:-0 1}"
TARGET_KEYS="${TARGET_KEYS:-bulk shear}"
CANDIDATES="${CANDIDATES:-original}"

read -r -a GPU_LIST <<< "${GPU_IDS}"
if (( ${#GPU_LIST[@]} == 0 )); then
    echo "[error] GPU_IDS is empty" >&2
    exit 1
fi
if (( MAX_PARALLEL < 1 || MAX_PARALLEL > ${#GPU_LIST[@]} )); then
    echo "[error] MAX_PARALLEL must be between 1 and the number of GPU_IDS" >&2
    exit 1
fi

DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/mp}"
EPOCHS="${EPOCHS:-500}"
LR="${LR:-0.001}"
BATCH_SIZE="${BATCH_SIZE:-64}"
BATCH_ACCUMULATION="${BATCH_ACCUMULATION:-1}"
WARMUP="${WARMUP:-0.01}"
RADIUS="${RADIUS:-5.0}"
WORKERS="${WORKERS:-4}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"
THREADS="${THREADS:-4}"
INTEROP_THREADS="${INTEROP_THREADS:-1}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
FULL_METRICS_EVERY="${FULL_METRICS_EVERY:-1}"

VIRTUAL_NUM_NODES="${VIRTUAL_NUM_NODES:-8}"
VIRTUAL_HIDDEN_DIM="${VIRTUAL_HIDDEN_DIM:-256}"
VIRTUAL_NUM_HEADS="${VIRTUAL_NUM_HEADS:-4}"
VIRTUAL_BASIS_DIM="${VIRTUAL_BASIS_DIM:-16}"
VIRTUAL_DROPOUT="${VIRTUAL_DROPOUT:-0.10}"
VIRTUAL_POSITION="${VIRTUAL_POSITION:-interleave}"

BERTOS_MAX_FORMULA_TOKENS="${BERTOS_MAX_FORMULA_TOKENS:-100}"
BERTOS_NUM_LAYERS="${BERTOS_NUM_LAYERS:-2}"
BERTOS_NUM_HEADS="${BERTOS_NUM_HEADS:-4}"
CONTEXT_DROPOUT="${CONTEXT_DROPOUT:-0.10}"

SKIP_EXISTING="${SKIP_EXISTING:-true}"
PREPARE_DATASET_CACHE="${PREPARE_DATASET_CACHE:-true}"
RESULT_GROUP="${RESULT_GROUP:?RESULT_GROUP must be set by the experiment script}"
WANDB_PROJECT="${WANDB_PROJECT:?WANDB_PROJECT must be set by the experiment script}"
LOG_DIR="${LOG_DIR:?LOG_DIR must be set by the experiment script}"

CPU_LIB_THREADS="${CPU_LIB_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${CPU_LIB_THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${CPU_LIB_THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${CPU_LIB_THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${CPU_LIB_THREADS}}"

RUNNING_JOBS=0
FAILED_STATUS=0
NEXT_GPU_INDEX=0

bool_true() {
    case "${1:-false}" in
        true|TRUE|True|1|yes|YES|Yes|on|ON|On) return 0 ;;
        *) return 1 ;;
    esac
}

target_label() {
    case "$1" in
        bulk) echo "bulk modulus" ;;
        shear) echo "shear modulus" ;;
        *)
            echo "[error] unknown target key '$1'; use bulk or shear" >&2
            exit 1
            ;;
    esac
}

expected_params() {
    case "$1" in
        original) echo "2497281" ;;
        bridge_only) echo "6487813" ;;
        rfec_only) echo "4073240" ;;
        bridge_composition) echo "7735068" ;;
        bridge_composition_rc) echo "7735068" ;;
        bridge_composition_ec) echo "8063772" ;;
        full) echo "8063772" ;;
        *)
            echo "[error] unknown candidate '$1'" >&2
            exit 1
            ;;
    esac
}

require_dataset() {
    if [[ ! -d "${DATASET_PATH}" ]]; then
        echo "[error] DATASET_PATH must be a directory: ${DATASET_PATH}" >&2
        exit 1
    fi

    local file_name
    for file_name in \
        bulk_megnet_train.pkl bulk_megnet_val.pkl bulk_megnet_test.pkl \
        shear_megnet_train.pkl shear_megnet_val.pkl shear_megnet_test.pkl
    do
        if [[ ! -f "${DATASET_PATH}/${file_name}" ]]; then
            echo "[error] missing MEGNet split file: ${DATASET_PATH}/${file_name}" >&2
            exit 1
        fi
    done
}

prepare_dataset_cache() {
    if ! bool_true "${PREPARE_DATASET_CACHE}"; then
        echo "[cache] preparation disabled"
        return 0
    fi

    mkdir -p "${LOG_DIR}"
    local target_key target log_file
    for target_key in ${TARGET_KEYS}; do
        target="$(target_label "${target_key}")"
        log_file="${LOG_DIR}/prepare_${target_key}_cache.log"
        echo "[cache] preparing ${target_key} processed splits"
        if ! python main.py \
            --seed 0 \
            --name "${RESULT_GROUP}/_cache_prepare_${target_key}" \
            --model LGCNet \
            --dataset megnet \
            --dataset_path "${DATASET_PATH}" \
            --figshare_target "${target}" \
            --radius "${RADIUS}" \
            --batch "${BATCH_SIZE}" \
            --batch_accumulation "${BATCH_ACCUMULATION}" \
            --workers "${WORKERS}" \
            --eval_workers "${EVAL_WORKERS}" \
            --threads "${THREADS}" \
            --interop_threads "${INTEROP_THREADS}" \
            --prefetch_factor "${PREFETCH_FACTOR}" \
            --disable_tqdm \
            --prepare_dataset_only > "${log_file}" 2>&1; then
            echo "[error] cache preparation failed; see ${log_file}" >&2
            exit 1
        fi
    done
}

wait_for_slot() {
    while (( RUNNING_JOBS >= MAX_PARALLEL )); do
        if ! wait -n; then FAILED_STATUS=1; fi
        RUNNING_JOBS=$((RUNNING_JOBS - 1))
    done
}

drain_jobs() {
    while (( RUNNING_JOBS > 0 )); do
        if ! wait -n; then FAILED_STATUS=1; fi
        RUNNING_JOBS=$((RUNNING_JOBS - 1))
    done
    if (( FAILED_STATUS != 0 )); then
        echo "[error] at least one job failed; check ${LOG_DIR}" >&2
        exit "${FAILED_STATUS}"
    fi
}

run_job() {
    local candidate="$1"
    local target_key="$2"
    local seed="$3"
    local target run_tag run_name result_file log_file gpu
    local -a architecture_args=()

    target="$(target_label "${target_key}")"
    case "${candidate}" in
        original)
            ;;
        bridge_only)
            architecture_args+=(
                --use_virtual_bridge
                --virtual_num_nodes "${VIRTUAL_NUM_NODES}"
                --virtual_hidden_dim "${VIRTUAL_HIDDEN_DIM}"
                --virtual_num_heads "${VIRTUAL_NUM_HEADS}"
                --virtual_basis_dim "${VIRTUAL_BASIS_DIM}"
                --virtual_dropout "${VIRTUAL_DROPOUT}"
                --virtual_position "${VIRTUAL_POSITION}"
                --virtual_mix_slots
            )
            ;;
        rfec_only)
            architecture_args+=(
                --use_composition_fingerprint
                --bertos_max_formula_tokens "${BERTOS_MAX_FORMULA_TOKENS}"
                --bertos_num_layers "${BERTOS_NUM_LAYERS}"
                --bertos_num_heads "${BERTOS_NUM_HEADS}"
                --bertos_reduce_formula_tokens
                --bertos_element_context
                --context_dropout "${CONTEXT_DROPOUT}"
            )
            ;;
        bridge_composition)
            architecture_args+=(
                --use_virtual_bridge
                --virtual_num_nodes "${VIRTUAL_NUM_NODES}"
                --virtual_hidden_dim "${VIRTUAL_HIDDEN_DIM}"
                --virtual_num_heads "${VIRTUAL_NUM_HEADS}"
                --virtual_basis_dim "${VIRTUAL_BASIS_DIM}"
                --virtual_dropout "${VIRTUAL_DROPOUT}"
                --virtual_position "${VIRTUAL_POSITION}"
                --virtual_mix_slots
                --use_composition_fingerprint
                --bertos_max_formula_tokens "${BERTOS_MAX_FORMULA_TOKENS}"
                --bertos_num_layers "${BERTOS_NUM_LAYERS}"
                --bertos_num_heads "${BERTOS_NUM_HEADS}"
                --context_dropout "${CONTEXT_DROPOUT}"
            )
            ;;
        bridge_composition_rc)
            architecture_args+=(
                --use_virtual_bridge
                --virtual_num_nodes "${VIRTUAL_NUM_NODES}"
                --virtual_hidden_dim "${VIRTUAL_HIDDEN_DIM}"
                --virtual_num_heads "${VIRTUAL_NUM_HEADS}"
                --virtual_basis_dim "${VIRTUAL_BASIS_DIM}"
                --virtual_dropout "${VIRTUAL_DROPOUT}"
                --virtual_position "${VIRTUAL_POSITION}"
                --virtual_mix_slots
                --use_composition_fingerprint
                --bertos_max_formula_tokens "${BERTOS_MAX_FORMULA_TOKENS}"
                --bertos_num_layers "${BERTOS_NUM_LAYERS}"
                --bertos_num_heads "${BERTOS_NUM_HEADS}"
                --bertos_reduce_formula_tokens
                --context_dropout "${CONTEXT_DROPOUT}"
            )
            ;;
        bridge_composition_ec)
            architecture_args+=(
                --use_virtual_bridge
                --virtual_num_nodes "${VIRTUAL_NUM_NODES}"
                --virtual_hidden_dim "${VIRTUAL_HIDDEN_DIM}"
                --virtual_num_heads "${VIRTUAL_NUM_HEADS}"
                --virtual_basis_dim "${VIRTUAL_BASIS_DIM}"
                --virtual_dropout "${VIRTUAL_DROPOUT}"
                --virtual_position "${VIRTUAL_POSITION}"
                --virtual_mix_slots
                --use_composition_fingerprint
                --bertos_max_formula_tokens "${BERTOS_MAX_FORMULA_TOKENS}"
                --bertos_num_layers "${BERTOS_NUM_LAYERS}"
                --bertos_num_heads "${BERTOS_NUM_HEADS}"
                --bertos_element_context
                --context_dropout "${CONTEXT_DROPOUT}"
            )
            ;;
        full)
            architecture_args+=(
                --use_virtual_bridge
                --virtual_num_nodes "${VIRTUAL_NUM_NODES}"
                --virtual_hidden_dim "${VIRTUAL_HIDDEN_DIM}"
                --virtual_num_heads "${VIRTUAL_NUM_HEADS}"
                --virtual_basis_dim "${VIRTUAL_BASIS_DIM}"
                --virtual_dropout "${VIRTUAL_DROPOUT}"
                --virtual_position "${VIRTUAL_POSITION}"
                --virtual_mix_slots
                --use_composition_fingerprint
                --bertos_max_formula_tokens "${BERTOS_MAX_FORMULA_TOKENS}"
                --bertos_num_layers "${BERTOS_NUM_LAYERS}"
                --bertos_num_heads "${BERTOS_NUM_HEADS}"
                --bertos_reduce_formula_tokens
                --bertos_element_context
                --context_dropout "${CONTEXT_DROPOUT}"
            )
            ;;
        *)
            echo "[error] unknown candidate '${candidate}'" >&2
            exit 1
            ;;
    esac

    run_tag="${candidate}_${target_key}_seed${seed}"
    run_name="${RESULT_GROUP}/${run_tag}"
    result_file="results/${run_name}/${seed}/test/stats.json"
    log_file="${LOG_DIR}/${run_tag}.log"
    if bool_true "${SKIP_EXISTING}" && [[ -f "${result_file}" ]]; then
        echo "[skip] ${run_name} already has test/stats.json"
        return 0
    fi

    wait_for_slot
    mkdir -p "${LOG_DIR}"
    gpu="${GPU_LIST[$((NEXT_GPU_INDEX % ${#GPU_LIST[@]}))]}"
    NEXT_GPU_INDEX=$((NEXT_GPU_INDEX + 1))

    echo "[run] candidate=${candidate} target=${target_key} seed=${seed} gpu=${gpu} expected_params=$(expected_params "${candidate}")"
    CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
        --seed "${seed}" \
        --name "${run_name}" \
        --model LGCNet \
        --dataset megnet \
        --dataset_path "${DATASET_PATH}" \
        --figshare_target "${target}" \
        --wandb_project "${WANDB_PROJECT}" \
        --batch "${BATCH_SIZE}" \
        --batch_accumulation "${BATCH_ACCUMULATION}" \
        --epochs "${EPOCHS}" \
        --lr "${LR}" \
        --warmup "${WARMUP}" \
        --radius "${RADIUS}" \
        --workers "${WORKERS}" \
        --eval_workers "${EVAL_WORKERS}" \
        --threads "${THREADS}" \
        --interop_threads "${INTEROP_THREADS}" \
        --prefetch_factor "${PREFETCH_FACTOR}" \
        --full_metrics_every "${FULL_METRICS_EVERY}" \
        --disable_tqdm \
        --property_head legacy \
        --num_layers 4 \
        --dim_in 256 \
        --dim_rbf 64 \
        --save_test_predictions \
        "${architecture_args[@]}" > "${log_file}" 2>&1 &

    RUNNING_JOBS=$((RUNNING_JOBS + 1))
}

run_mp_bulk_shear_experiment() {
    require_dataset

    echo "============================================================"
    echo "[start] ${EXPERIMENT_LABEL:-MP bulk/shear experiment}"
    echo "        candidates=${CANDIDATES}"
    echo "        targets=${TARGET_KEYS}"
    echo "        seeds=${SEEDS}"
    echo "        epochs=${EPOCHS} lr=${LR} radius=${RADIUS}"
    echo "        gpu_ids=${GPU_IDS} max_parallel=${MAX_PARALLEL}"
    echo "        result_group=${RESULT_GROUP}"
    echo "============================================================"

    prepare_dataset_cache

    local candidate target_key seed
    for candidate in ${CANDIDATES}; do
        for target_key in ${TARGET_KEYS}; do
            for seed in ${SEEDS}; do
                run_job "${candidate}" "${target_key}" "${seed}"
            done
        done
    done
    drain_jobs

    echo "[done] ${EXPERIMENT_LABEL:-MP bulk/shear experiment}"
}
