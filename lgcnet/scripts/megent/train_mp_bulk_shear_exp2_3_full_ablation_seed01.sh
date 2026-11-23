#!/usr/bin/env bash
# Experiments 2+3: matched-budget full model plus the two middle ablation arms.
# Combine these runs with Experiment 1 (original) for the complete four-way
# comparison: original / bridge_only / rfec_only / full.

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

SEEDS="${SEEDS:-0 1}"
GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

TARGET_KEYS="${TARGET_KEYS:-bulk shear}"
CANDIDATES="${CANDIDATES:-full bridge_only rfec_only}"
EPOCHS="${EPOCHS:-500}"
LR="${LR:-0.001}"
DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/mp}"
RESULT_GROUP="${RESULT_GROUP:-mp_bulk_shear_exp2_3_full_ablation_seed01}"
WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-mp-bulk-shear-exp2-3-full-ablation}"
LOG_DIR="${LOG_DIR:-logs/mp_bulk_shear_exp2_3_full_ablation_seed01}"
EXPERIMENT_LABEL="Experiments 2+3: full model and architecture ablations"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_mp_bulk_shear_experiment_common.sh"
run_mp_bulk_shear_experiment
