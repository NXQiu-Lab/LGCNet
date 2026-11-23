#!/usr/bin/env bash
# Four-seed formation-energy ablations inside CAAE, with MVN disabled.
#
# The completed full CAAE/no-MVN control for seeds 0-3 is reused from:
#   results/xiaoron/jarvis_ablation_formation_composition_only
#
# New ablations:
#   - no_oxidation_stats
#   - no_reduced_formula
#   - no_global_context      (element context only)
#   - no_element_context     (global context only)
#   - one_formula_layer
#
# Default capacity: GPUs 1, 4 and 5, with two processes on each GPU.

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
export TARGETS="formation_energy_peratom"
export CANDIDATES="${CANDIDATES:-no_oxidation_stats no_reduced_formula no_global_context no_element_context one_formula_layer}"

# Repeated IDs are independent process slots.  Interleaving balances the
# first six jobs across the three physical GPUs.
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"

export USE_MVN=false
export SPLIT_STRATEGY="${SPLIT_STRATEGY:-random}"
export SPLIT_SEED="${SPLIT_SEED:-123}"
export LR_FORMATION="${LR_FORMATION:-0.0005}"
export FORMATION_CONTEXT_DROPOUT="${FORMATION_CONTEXT_DROPOUT:-0.15}"

export RESULT_GROUP="${RESULT_GROUP:-xiaoron/jarvis_caae_internal_ablation_formation_no_mvn}"
export WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-jarvis-caae-internal-ablation-formation-no-mvn}"
export LOG_DIR="${LOG_DIR:-logs/jarvis_caae_internal_ablation_formation_no_mvn}"
export SKIP_EXISTING="${SKIP_EXISTING:-true}"

exec bash "${SCRIPT_DIR}/train_caae_internal_ablation.sh"
