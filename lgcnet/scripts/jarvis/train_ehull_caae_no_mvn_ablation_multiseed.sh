#!/usr/bin/env bash
# Four-seed Ehull ablations inside CAAE, with MVN/virtual bridge disabled.
#
# Experiments:
#   1. no_oxidation_stats: test latent-state summary statistics
#   2. no_reduced_formula: test reduced-formula tokenization
#   3. no_global_context: element-resolved context only
#   4. no_element_context: graph-level context only
#   5. no_position_embedding: test formula-token position encoding
#   6. one_formula_layer: reduce the Formula Transformer from 2 layers to 1
#
# The completed full CAAE/no-MVN/random-split runs for seeds 0-3 are reused
# from results/xiaoron/jarvis_ablation_ehull_composition_only_random.
#
# Default capacity:
#   GPU 1 -> two processes
#   GPU 4 -> two processes
#   GPU 5 -> two processes
# The slot order is interleaved so the first six jobs are balanced 2/2/2.
#
# Run from the LGCNet directory:
#   bash scripts/jarvis/train_ehull_caae_no_mvn_ablation_multiseed.sh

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

# ============================================================
# Visible runtime configuration
# ============================================================
export SEEDS="${SEEDS:-0 1 2 3}"
export TARGETS="ehull"
export CANDIDATES="${CANDIDATES:-no_oxidation_stats no_reduced_formula no_global_context no_element_context no_position_embedding one_formula_layer}"

# Repeated IDs are independent process slots.  Each physical GPU appears
# exactly twice, so no GPU receives more than two training processes.
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"

export USE_MVN=false
export SPLIT_STRATEGY="${SPLIT_STRATEGY:-random}"
export SPLIT_SEED="${SPLIT_SEED:-123}"
export LR_EHULL="${LR_EHULL:-0.0005}"
export EHULL_CONTEXT_DROPOUT="${EHULL_CONTEXT_DROPOUT:-0.10}"

export RESULT_GROUP="${RESULT_GROUP:-xiaoron/jarvis_caae_internal_ablation_ehull_no_mvn}"
export WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-jarvis-caae-internal-ablation-ehull-no-mvn}"
export LOG_DIR="${LOG_DIR:-logs/jarvis_caae_internal_ablation_ehull_no_mvn}"
export SKIP_EXISTING="${SKIP_EXISTING:-true}"

exec bash "${SCRIPT_DIR}/train_caae_internal_ablation.sh"
