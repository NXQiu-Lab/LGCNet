#!/usr/bin/env bash
# Experiment 1: strict original CartNet reproduction for MP bulk and shear.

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
CANDIDATES="original"
EPOCHS="${EPOCHS:-500}"
LR="${LR:-0.001}"
DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/mp}"
RESULT_GROUP="${RESULT_GROUP:-mp_bulk_shear_exp1_original_seed01}"
WANDB_PROJECT="${WANDB_PROJECT:-lgcnet-mp-bulk-shear-exp1-original}"
LOG_DIR="${LOG_DIR:-logs/mp_bulk_shear_exp1_original_seed01}"
EXPERIMENT_LABEL="Experiment 1: strict original CartNet"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_mp_bulk_shear_experiment_common.sh"
run_mp_bulk_shear_experiment
