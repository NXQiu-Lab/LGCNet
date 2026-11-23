#!/usr/bin/env bash
# Optional property-dependence check for latent-state statistics on MBJ bandgap.
#
# This intentionally runs only the controlled pair:
#   - full CAAE
#   - CAAE without oxidation-state-inspired latent summaries
#
# Both configurations use reduced-formula tokens, element-resolved context,
# the legacy MBJ prediction head, no MVN, the same split, and seeds 0-3.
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
export TARGETS="mbj_bandgap"
export CANDIDATES="${CANDIDATES:-full no_oxidation_stats}"

export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"

export USE_MVN=false
export SPLIT_STRATEGY="${SPLIT_STRATEGY:-random}"
export SPLIT_SEED="${SPLIT_SEED:-123}"
export LR_MBJ="${LR_MBJ:-0.001}"
export MBJ_CONTEXT_DROPOUT="${MBJ_CONTEXT_DROPOUT:-0.10}"

export RESULT_GROUP="${RESULT_GROUP:-xiaoron/jarvis_caae_latent_stats_mbj_no_mvn}"
export WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-jarvis-caae-latent-stats-mbj-no-mvn}"
export LOG_DIR="${LOG_DIR:-logs/jarvis_caae_latent_stats_mbj_no_mvn}"
export SKIP_EXISTING="${SKIP_EXISTING:-true}"

exec bash "${SCRIPT_DIR}/train_caae_internal_ablation.sh"
