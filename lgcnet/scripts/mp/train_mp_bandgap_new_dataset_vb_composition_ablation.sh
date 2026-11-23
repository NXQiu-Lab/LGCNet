#!/usr/bin/env bash
# Train three MP bandgap graph_mean_mlp ablations on the new dataset:
#   1) virtual bridge only
#   2) full Composition only (unreduced formula tokens, no element context)
#   3) full Composition + virtual bridge
#
# RF+EC and LES are disabled in all three configurations.
#
# Default scheduling for SEEDS="0" and GPU_IDS="0 1 2":
#   GPU 0: virtual bridge only
#   GPU 1: full Composition only
#   GPU 2: full Composition + virtual bridge
#
# Run from the LGCNet root:
#   bash scripts/mp/train_mp_bandgap_new_dataset_vb_composition_ablation.sh
#
# Override example:
#   SEEDS="0 1" GPU_IDS="2 3 4" MAX_PARALLEL=3 \
#     DATASET_PATH="${RELEASE_ROOT}/data/mp/megnet.json" \
#     bash scripts/mp/train_mp_bandgap_new_dataset_vb_composition_ablation.sh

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
# Multi-seed and multi-GPU configuration
# ============================================================

# Model seeds. All three configurations use every seed listed here.
SEEDS="${SEEDS:-0}"

# Physical GPU IDs.
GPU_IDS="${GPU_IDS:-0}"

# Keep this together with GPU_IDS. Use at most one process per GPU.
MAX_PARALLEL="${MAX_PARALLEL:-1}"

# Skip a run only when its test/stats.json already exists.
SKIP_EXISTING="${SKIP_EXISTING:-true}"

# Validate/build the shared processed cache with one process before launching
# the three training jobs. Keep enabled for a new or replaced dataset.
PREPARE_DATASET_CACHE="${PREPARE_DATASET_CACHE:-true}"

# ============================================================
# Dataset and split configuration
# ============================================================

DATASET_NAME="${DATASET_NAME:-mp}"
DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/mp/megnet.json}"
TARGET="${TARGET:-gap pbe}"
RADIUS="${RADIUS:-5.0}"

SPLIT_STRATEGY="${SPLIT_STRATEGY:-random}"
SPLIT_SEED="${SPLIT_SEED:-123}"

# ============================================================
# Training hyperparameters
# ============================================================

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

# MAE/MSE are still computed every epoch and final test metrics remain full.
# Disabling per-epoch R2/Spearman makes seed-0 configuration search faster.
FULL_METRICS_EVERY="${FULL_METRICS_EVERY:-0}"

# ============================================================
# Shared CartNet architecture
# ============================================================

PROPERTY_HEAD="${PROPERTY_HEAD:-graph_mean_mlp}"
NUM_LAYERS="${NUM_LAYERS:-4}"
DIM_IN="${DIM_IN:-256}"
DIM_RBF="${DIM_RBF:-64}"

# ============================================================
# Virtual bridge configuration
# ============================================================

VIRTUAL_NUM_NODES="${VIRTUAL_NUM_NODES:-8}"
VIRTUAL_HIDDEN_DIM="${VIRTUAL_HIDDEN_DIM:-256}"
VIRTUAL_NUM_HEADS="${VIRTUAL_NUM_HEADS:-4}"
VIRTUAL_BASIS_DIM="${VIRTUAL_BASIS_DIM:-16}"
VIRTUAL_DROPOUT="${VIRTUAL_DROPOUT:-0.10}"
VIRTUAL_POSITION="${VIRTUAL_POSITION:-interleave}"

# ============================================================
# Full Composition configuration
# ============================================================

# These settings use the unreduced full Composition path. Do not add
# --bertos_reduce_formula_tokens or --bertos_element_context in this script.
BERTOS_MAX_FORMULA_TOKENS="${BERTOS_MAX_FORMULA_TOKENS:-100}"
BERTOS_NUM_LAYERS="${BERTOS_NUM_LAYERS:-2}"
BERTOS_NUM_HEADS="${BERTOS_NUM_HEADS:-4}"
CONTEXT_DROPOUT="${CONTEXT_DROPOUT:-0.10}"

# ============================================================
# Output and logging configuration
# ============================================================

RESULT_GROUP="${RESULT_GROUP:-mp_bandgap_new_dataset_vb_composition_ablation}"
WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-mp-bandgap-new-data-vb-composition-ablation}"
LOG_DIR="${LOG_DIR:-logs/mp_bandgap_new_dataset_vb_composition_ablation}"
CACHE_PREPARE_NAME="${CACHE_PREPARE_NAME:-${RESULT_GROUP}/_cache_prepare}"
CACHE_PREPARE_LOG="${CACHE_PREPARE_LOG:-${LOG_DIR}/prepare_dataset_cache.log}"

# GPU_IDS, MAX_PARALLEL, dataset and training variables are defined before
# sourcing _common.sh so its scheduler reads the intended values.
source "${COMMON_SCRIPT}"

if (( MAX_PARALLEL > ${#GPU_LIST[@]} )); then
    echo "[error] MAX_PARALLEL=${MAX_PARALLEL} exceeds the number of GPU_IDS (${#GPU_LIST[@]})." >&2
    echo "        Use at most one training process per GPU." >&2
    exit 1
fi

require_dataset

prepare_dataset_cache() {
    if ! bool_true "${PREPARE_DATASET_CACHE}"; then
        echo "[cache] preparation disabled: PREPARE_DATASET_CACHE=${PREPARE_DATASET_CACHE}"
        return 0
    fi

    mkdir -p "${LOG_DIR}"

    echo "[cache] validating/preparing processed train/val/test files"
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
        echo "[error] Dataset cache preparation failed." >&2
        echo "        Stop matching jobs and inspect ${CACHE_PREPARE_LOG}." >&2
        echo "        If a processed .pt file is incomplete, remove the exact" >&2
        echo "        train/val/test cache files and rerun this script." >&2
        exit 1
    fi

    echo "[cache] processed dataset cache is ready"
}

echo "============================================================"
echo "[start] MP bandgap new-data VB/Composition ablations"
echo "        seeds=${SEEDS}"
echo "        gpu_ids=${GPU_IDS}"
echo "        max_parallel=${MAX_PARALLEL}"
echo "        dataset_name=${DATASET_NAME}"
echo "        dataset_path=${DATASET_PATH}"
echo "        target=${TARGET}"
echo "        radius=${RADIUS}"
echo "        split_strategy=${SPLIT_STRATEGY}"
echo "        split_seed=${SPLIT_SEED}"
echo "        lr=${LR}"
echo "        epochs=${EPOCHS}"
echo "        batch_size=${BATCH_SIZE}"
echo "        property_head=${PROPERTY_HEAD}"
echo "        full_metrics_every=${FULL_METRICS_EVERY}"
echo "        virtual_dropout=${VIRTUAL_DROPOUT}"
echo "        context_dropout=${CONTEXT_DROPOUT}"
echo "        result_group=${RESULT_GROUP}"
echo "============================================================"

prepare_dataset_cache

submit_common_job() {
    local seed="$1"
    local tag="$2"
    shift 2

    run_lgcnet_job \
        "${RESULT_GROUP}" \
        "${tag}_seed${seed}" \
        "${seed}" \
        "${TARGET}" \
        "${WANDB_PROJECT}" \
        "${LOG_DIR}" \
        --split_strategy "${SPLIT_STRATEGY}" \
        --split_seed "${SPLIT_SEED}" \
        --property_head "${PROPERTY_HEAD}" \
        --num_layers "${NUM_LAYERS}" \
        --dim_in "${DIM_IN}" \
        --dim_rbf "${DIM_RBF}" \
        --radius "${RADIUS}" \
        --save_test_predictions \
        "$@"
}

for seed in ${SEEDS}; do
    echo
    echo "[submit] seed=${seed}: VB only / Composition only / Composition + VB"

    # 1) Virtual bridge only.
    submit_common_job \
        "${seed}" \
        "virtual_bridge_only" \
        --use_virtual_bridge \
        --virtual_num_nodes "${VIRTUAL_NUM_NODES}" \
        --virtual_hidden_dim "${VIRTUAL_HIDDEN_DIM}" \
        --virtual_num_heads "${VIRTUAL_NUM_HEADS}" \
        --virtual_basis_dim "${VIRTUAL_BASIS_DIM}" \
        --virtual_dropout "${VIRTUAL_DROPOUT}" \
        --virtual_position "${VIRTUAL_POSITION}" \
        --virtual_mix_slots

    # 2) Full Composition only: unreduced tokens, no element context.
    submit_common_job \
        "${seed}" \
        "full_composition_only" \
        --use_composition_fingerprint \
        --bertos_max_formula_tokens "${BERTOS_MAX_FORMULA_TOKENS}" \
        --bertos_num_layers "${BERTOS_NUM_LAYERS}" \
        --bertos_num_heads "${BERTOS_NUM_HEADS}" \
        --context_dropout "${CONTEXT_DROPOUT}"

    # 3) Full Composition + virtual bridge: still no RF+EC and no LES.
    submit_common_job \
        "${seed}" \
        "full_composition_virtual_bridge" \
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
        --context_dropout "${CONTEXT_DROPOUT}"

    # Keep each three-job seed group isolated so a later seed cannot be placed
    # on a GPU still occupied by the current group.
    drain_jobs
done

echo
echo "============================================================"
echo "[done] MP bandgap new-data VB/Composition ablations completed"
echo "       seeds=${SEEDS}"
echo "       gpu_ids=${GPU_IDS}"
echo "       result_group=${RESULT_GROUP}"
echo "============================================================"
