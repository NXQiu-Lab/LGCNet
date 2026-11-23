#!/usr/bin/env bash
# Train one MP formation-energy configuration on the new JSON dataset.
#
# Default run:
#   current RF+EC + composition-residual mainline on ${RELEASE_ROOT}/data/mp/megnet.json
#
# Run from the LGCNet root:
#   bash scripts/mp/train_mp_formation_new_dataset_single_config.sh
#
# Recommended first-pass challengers:
#   CONFIG=current      current mainline: RF+EC + composition_residual
#   CONFIG=ctx010      current mainline with context_dropout=0.10
#   CONFIG=lr6e4       current mainline with lr=6e-4
#   CONFIG=graph_mlp   RF+EC + graph_mean_mlp head
#   CONFIG=fourier     RF+EC + Fourier-KAN element projector K1/H96
#   CONFIG=sign_aux    current mainline + formation-sign auxiliary task
#
# Override example:
#   CONFIG=ctx010 SEEDS="0" GPU_IDS="1" \
#     DATASET_PATH="${RELEASE_ROOT}/data/mp/megnet.json" TARGET="e_form" \
#     bash scripts/mp/train_mp_formation_new_dataset_single_config.sh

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
# Seed and GPU configuration
# ============================================================

SEEDS="${SEEDS:-0}"
GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
PREPARE_DATASET_CACHE="${PREPARE_DATASET_CACHE:-true}"

# ============================================================
# Dataset and split configuration
# ============================================================

DATASET_NAME="${DATASET_NAME:-mp}"
DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/mp/megnet.json}"
TARGET="${TARGET:-e_form}"
SPLIT_STRATEGY="${SPLIT_STRATEGY:-random}"
SPLIT_SEED="${SPLIT_SEED:-123}"
RADIUS="${RADIUS:-5.0}"

# ============================================================
# Visible experiment knobs
# ============================================================

CONFIG="${CONFIG:-current}"
LR="${LR:-0.0005}"
EPOCHS="${EPOCHS:-600}"
CONTEXT_DROPOUT="${CONTEXT_DROPOUT:-0.15}"
VIRTUAL_DROPOUT="${VIRTUAL_DROPOUT:-0.10}"
PROPERTY_HEAD="${PROPERTY_HEAD:-composition_residual}"
FORMATION_POSITIVE_THRESHOLD="${FORMATION_POSITIVE_THRESHOLD:-0.0}"
FORMATION_SIGN_AUX_WEIGHT="${FORMATION_SIGN_AUX_WEIGHT:-0.05}"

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
# Shared architecture
# ============================================================

NUM_LAYERS="${NUM_LAYERS:-4}"
DIM_IN="${DIM_IN:-256}"
DIM_RBF="${DIM_RBF:-64}"
VIRTUAL_NUM_NODES="${VIRTUAL_NUM_NODES:-8}"
VIRTUAL_HIDDEN_DIM="${VIRTUAL_HIDDEN_DIM:-256}"
VIRTUAL_NUM_HEADS="${VIRTUAL_NUM_HEADS:-4}"
VIRTUAL_BASIS_DIM="${VIRTUAL_BASIS_DIM:-16}"
VIRTUAL_POSITION="${VIRTUAL_POSITION:-interleave}"
BERTOS_MAX_FORMULA_TOKENS="${BERTOS_MAX_FORMULA_TOKENS:-100}"
BERTOS_NUM_LAYERS="${BERTOS_NUM_LAYERS:-2}"
BERTOS_NUM_HEADS="${BERTOS_NUM_HEADS:-4}"

# ============================================================
# Output and logging configuration
# ============================================================

RESULT_GROUP="${RESULT_GROUP:-mp_formation_new_dataset_single_config}"
WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-mp-formation-new-dataset-single-config}"
LOG_DIR="${LOG_DIR:-logs/mp_formation_new_dataset_single_config}"
CACHE_PREPARE_NAME="${CACHE_PREPARE_NAME:-${RESULT_GROUP}/_cache_prepare_${TARGET}}"
CACHE_PREPARE_LOG="${CACHE_PREPARE_LOG:-${LOG_DIR}/prepare_dataset_cache_${TARGET}.log}"

case "${CONFIG}" in
    current)
        EXP_TAG="${EXP_TAG:-current_rf_ec_residual}"
        ;;
    ctx010)
        EXP_TAG="${EXP_TAG:-ctx010_rf_ec_residual}"
        CONTEXT_DROPOUT="${CONTEXT_DROPOUT_OVERRIDE:-0.10}"
        ;;
    lr6e4)
        EXP_TAG="${EXP_TAG:-lr6e4_rf_ec_residual}"
        LR="${LR_OVERRIDE:-0.0006}"
        ;;
    graph_mlp)
        EXP_TAG="${EXP_TAG:-rf_ec_graph_mlp}"
        PROPERTY_HEAD="${PROPERTY_HEAD_OVERRIDE:-graph_mean_mlp}"
        ;;
    fourier)
        EXP_TAG="${EXP_TAG:-rf_ec_residual_fourier_k1_h96}"
        USE_FOURIER_ELEMENT_PROJECTOR=true
        ;;
    sign_aux)
        EXP_TAG="${EXP_TAG:-current_rf_ec_sign_aux}"
        PROPERTY_HEAD="${PROPERTY_HEAD_OVERRIDE:-formation_sign_aux}"
        ;;
    *)
        echo "[error] Unknown CONFIG=${CONFIG}" >&2
        echo "        Choose: current, ctx010, lr6e4, graph_mlp, fourier, sign_aux" >&2
        exit 1
        ;;
esac

USE_FOURIER_ELEMENT_PROJECTOR="${USE_FOURIER_ELEMENT_PROJECTOR:-false}"

source "${COMMON_SCRIPT}"

require_dataset

prepare_dataset_cache() {
    if ! bool_true "${PREPARE_DATASET_CACHE}"; then
        echo "[cache] preparation disabled: PREPARE_DATASET_CACHE=${PREPARE_DATASET_CACHE}"
        return 0
    fi

    mkdir -p "${LOG_DIR}"

    echo "[cache] preparing processed train/val/test files with one process"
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
        echo "[error] Dataset cache preparation failed. See: ${CACHE_PREPARE_LOG}" >&2
        exit 1
    fi

    echo "[cache] processed dataset cache is ready"
}

submit_single_config() {
    local seed="$1"
    local extra_args=()

    if bool_true "${USE_FOURIER_ELEMENT_PROJECTOR}"; then
        extra_args+=(
            --bertos_fourier_element_projector
            --bertos_element_kan_harmonics 1
            --bertos_element_kan_hidden_dim 96
            --bertos_element_kan_dropout 0.0
        )
    fi

    run_lgcnet_job \
        "${RESULT_GROUP}" \
        "${EXP_TAG}_seed${seed}" \
        "${seed}" \
        "${TARGET}" \
        "${WANDB_PROJECT}" \
        "${LOG_DIR}" \
        --split_strategy "${SPLIT_STRATEGY}" \
        --split_seed "${SPLIT_SEED}" \
        --property_head "${PROPERTY_HEAD}" \
        --formation_positive_threshold "${FORMATION_POSITIVE_THRESHOLD}" \
        --formation_sign_aux_weight "${FORMATION_SIGN_AUX_WEIGHT}" \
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
        --save_test_predictions \
        "${extra_args[@]}"
}

echo "============================================================"
echo "[start] MP formation new-dataset single config"
echo "        config=${CONFIG}"
echo "        exp_tag=${EXP_TAG}"
echo "        seeds=${SEEDS}"
echo "        gpu_ids=${GPU_IDS}"
echo "        max_parallel=${MAX_PARALLEL}"
echo "        dataset_name=${DATASET_NAME}"
echo "        dataset_path=${DATASET_PATH}"
echo "        target=${TARGET}"
echo "        split_strategy=${SPLIT_STRATEGY}"
echo "        split_seed=${SPLIT_SEED}"
echo "        lr=${LR}"
echo "        epochs=${EPOCHS}"
echo "        property_head=${PROPERTY_HEAD}"
echo "        formation_positive_threshold=${FORMATION_POSITIVE_THRESHOLD}"
echo "        formation_sign_aux_weight=${FORMATION_SIGN_AUX_WEIGHT}"
echo "        virtual_dropout=${VIRTUAL_DROPOUT}"
echo "        context_dropout=${CONTEXT_DROPOUT}"
echo "        fourier_element_projector=${USE_FOURIER_ELEMENT_PROJECTOR}"
echo "        result_group=${RESULT_GROUP}"
echo "============================================================"

prepare_dataset_cache

for seed in ${SEEDS}; do
    echo
    echo "[submit] seed=${seed} config=${CONFIG}"
    submit_single_config "${seed}"
done

drain_jobs

echo
echo "============================================================"
echo "[done] MP formation new-dataset single config completed"
echo "       config=${CONFIG}"
echo "       result_group=${RESULT_GROUP}"
echo "============================================================"
