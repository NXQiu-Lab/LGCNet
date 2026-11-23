#!/usr/bin/env bash
# Train the validation-selected best ehull model with multiple model seeds.
#
# "RF" in the model configuration below means reduced-formula tokens.  It is
# independent of the dataset split: this script explicitly uses the historical
# random split, shared by every model seed through SPLIT_SEED.
#
# Examples:
#   ./scripts/jarvis/train_ehull_best_random_multiseed.sh
#   SEEDS="0 1 2 3 4" GPU_IDS="0 1" MAX_PARALLEL=2 \
#     ./scripts/jarvis/train_ehull_best_random_multiseed.sh
#   SPLIT_SEED=456 SKIP_EXISTING=false \
#     ./scripts/jarvis/train_ehull_best_random_multiseed.sh

set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Best validation LR for ehull; callers can still override it.
LR="${LR:-0.0005}"
source "${SCRIPT_DIR}/_common.sh"

SEEDS="${SEEDS:-0 1 2 3 4}"
SPLIT_SEED="${SPLIT_SEED:-123}"
RESULT_GROUP="${RESULT_GROUP:-ehull_best_random_multiseed}"
WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-ehull-best-random-multiseed}"
LOG_DIR="${LOG_DIR:-logs/ehull_best_random_multiseed}"

require_dataset

for seed in ${SEEDS}; do
    run_lgcnet_job \
        "${RESULT_GROUP}" \
        "seed${seed}" \
        "${seed}" \
        "ehull" \
        "${WANDB_PROJECT}" \
        "${LOG_DIR}" \
        --split_strategy random \
        --split_seed "${SPLIT_SEED}" \
        --use_virtual_bridge \
        --virtual_num_nodes 8 \
        --virtual_position interleave \
        --virtual_mix_slots \
        --use_composition_fingerprint \
        --bertos_reduce_formula_tokens \
        --bertos_element_context \
        --bertos_fourier_element_projector \
        --bertos_element_kan_harmonics 1 \
        --bertos_element_kan_hidden_dim 96 \
        --bertos_element_kan_dropout 0.0 \
        --save_test_predictions
done

drain_jobs
echo "[done] ehull best-model random-split multi-seed runs completed"
