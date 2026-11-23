#!/usr/bin/env bash
# Train the selected MP PBE-bandgap configuration on the new JSON dataset:
# Virtual Bridge + RF+EC + graph_mean_mlp, without LES.
#
# Run from the LGCNet root:
#   bash scripts/mp/train_mp_bandgap_new_dataset_virtual_rf_ec_graph_mlp_multiseed.sh
#
# Override example:
#   SEEDS="0 1 2 3 4" GPU_IDS="2 3 6 7" MAX_PARALLEL=4 \
#     bash scripts/mp/train_mp_bandgap_new_dataset_virtual_rf_ec_graph_mlp_multiseed.sh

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
COMMON_SCRIPT="$(cd "${SCRIPT_DIR}/../jarvis" && pwd)/_common.sh"

# ============================================================
# Multi-seed and multi-GPU runtime configuration
# ============================================================

SEEDS="${SEEDS:-0 1 2 3 4}"
GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

SKIP_EXISTING="${SKIP_EXISTING:-true}"
PREPARE_DATASET_CACHE="${PREPARE_DATASET_CACHE:-true}"

# ============================================================
# Dataset, split and optimization configuration
# ============================================================

DATASET_NAME="${DATASET_NAME:-mp}"
DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/mp/megnet.json}"
TARGET="${TARGET:-gap pbe}"
SPLIT_STRATEGY="${SPLIT_STRATEGY:-random}"
SPLIT_SEED="${SPLIT_SEED:-123}"
RADIUS="${RADIUS:-5.0}"

LR="${LR:-0.001}"
EPOCHS="${EPOCHS:-600}"
BATCH_SIZE="${BATCH_SIZE:-64}"
BATCH_ACCUMULATION="${BATCH_ACCUMULATION:-1}"
WARMUP="${WARMUP:-0.01}"
WORKERS="${WORKERS:-4}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"
THREADS="${THREADS:-4}"
INTEROP_THREADS="${INTEROP_THREADS:-1}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
FULL_METRICS_EVERY="${FULL_METRICS_EVERY:-1}"

# ============================================================
# Selected architecture
# ============================================================

NUM_LAYERS="${NUM_LAYERS:-4}"
DIM_IN="${DIM_IN:-256}"
DIM_RBF="${DIM_RBF:-64}"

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

# ============================================================
# Output configuration
# ============================================================

RESULT_GROUP="${RESULT_GROUP:-mp_bandgap_new_dataset_virtual_rf_ec_graph_mlp_multiseed}"
WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-mp-bandgap-new-data-virtual-rfec-graph-mlp-multiseed}"
LOG_DIR="${LOG_DIR:-logs/mp_bandgap_new_dataset_virtual_rf_ec_graph_mlp_multiseed}"
CACHE_PREPARE_NAME="${CACHE_PREPARE_NAME:-${RESULT_GROUP}/_cache_prepare_${TARGET}}"
CACHE_PREPARE_LOG="${CACHE_PREPARE_LOG:-${LOG_DIR}/prepare_dataset_cache.log}"

# GPU_IDS and MAX_PARALLEL are intentionally defined above before the shared
# helper reads them.
source "${COMMON_SCRIPT}"

if (( MAX_PARALLEL < 1 || MAX_PARALLEL > ${#GPU_LIST[@]} )); then
    echo "[error] MAX_PARALLEL must be between 1 and the number of GPU_IDS" >&2
    exit 1
fi

require_dataset

prepare_dataset_cache() {
    if ! bool_true "${PREPARE_DATASET_CACHE}"; then
        echo "[cache] preparation disabled: PREPARE_DATASET_CACHE=${PREPARE_DATASET_CACHE}"
        return 0
    fi

    mkdir -p "${LOG_DIR}"
    echo "[cache] preparing the shared MP bandgap split cache"
    echo "        log=${CACHE_PREPARE_LOG}"

    if ! python main.py \
        --seed 0 \
        --name "${CACHE_PREPARE_NAME}" \
        --model LGCNet \
        --dataset "${DATASET_NAME}" \
        --dataset_path "${DATASET_PATH}" \
        --figshare_target "${TARGET}" \
        --split_strategy "${SPLIT_STRATEGY}" \
        --split_seed "${SPLIT_SEED}" \
        --radius "${RADIUS}" \
        --batch "${BATCH_SIZE}" \
        --batch_accumulation "${BATCH_ACCUMULATION}" \
        --workers "${WORKERS}" \
        --eval_workers "${EVAL_WORKERS}" \
        --threads "${THREADS}" \
        --interop_threads "${INTEROP_THREADS}" \
        --prefetch_factor "${PREFETCH_FACTOR}" \
        --disable_tqdm \
        --prepare_dataset_only > "${CACHE_PREPARE_LOG}" 2>&1; then
        echo "[error] Dataset cache preparation failed; see ${CACHE_PREPARE_LOG}" >&2
        exit 1
    fi
}

submit_job() {
    local seed="$1"

    run_lgcnet_job \
        "${RESULT_GROUP}" \
        "virtual_rf_ec_graph_mlp_seed${seed}" \
        "${seed}" \
        "${TARGET}" \
        "${WANDB_PROJECT}" \
        "${LOG_DIR}" \
        --split_strategy "${SPLIT_STRATEGY}" \
        --split_seed "${SPLIT_SEED}" \
        --property_head graph_mean_mlp \
        --num_layers "${NUM_LAYERS}" \
        --dim_in "${DIM_IN}" \
        --dim_rbf "${DIM_RBF}" \
        --radius "${RADIUS}" \
        --use_virtual_bridge \
        --virtual_num_nodes "${VIRTUAL_NUM_NODES}" \
        --virtual_hidden_dim "${VIRTUAL_HIDDEN_DIM}" \
        --virtual_num_heads "${VIRTUAL_NUM_HEADS}" \
        --virtual_basis_dim "${VIRTUAL_BASIS_DIM}" \
        --virtual_dropout "${VIRTUAL_DROPOUT}" \
        --virtual_position "${VIRTUAL_POSITION}" \
        --virtual_mix_slots \
        --use_composition_fingerprint \
        --bertos_max_formula_tokens "${BERTOS_MAX_FORMULA_TOKENS}" \
        --bertos_num_layers "${BERTOS_NUM_LAYERS}" \
        --bertos_num_heads "${BERTOS_NUM_HEADS}" \
        --bertos_reduce_formula_tokens \
        --bertos_element_context \
        --context_dropout "${CONTEXT_DROPOUT}" \
        --save_test_predictions
}

echo "============================================================"
echo "[start] MP bandgap Virtual Bridge + RF+EC + graph-mean MLP"
echo "        seeds=${SEEDS}"
echo "        gpu_ids=${GPU_IDS}"
echo "        max_parallel=${MAX_PARALLEL}"
echo "        dataset_path=${DATASET_PATH}"
echo "        target=${TARGET}"
echo "        split_strategy=${SPLIT_STRATEGY}"
echo "        split_seed=${SPLIT_SEED}"
echo "        lr=${LR} epochs=${EPOCHS}"
echo "        virtual_dropout=${VIRTUAL_DROPOUT}"
echo "        context_dropout=${CONTEXT_DROPOUT}"
echo "        les=false"
echo "        result_group=${RESULT_GROUP}"
echo "============================================================"

prepare_dataset_cache

for seed in ${SEEDS}; do
    submit_job "${seed}"
done

drain_jobs

echo "[done] MP bandgap multi-seed runs completed"
echo "       results=results/${RESULT_GROUP}/"

