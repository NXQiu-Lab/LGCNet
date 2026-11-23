#!/usr/bin/env bash
set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


# ============================================================
# Visible runtime configuration: 3 GPUs, exactly 1 process/GPU.
# ============================================================
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"

export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FRAMEWORK=full
export PROPERTY_PROFILE=matched
export CGCNN_HEAD_ORDER="${CGCNN_HEAD_ORDER:-current}"
export EHULL_SPLIT_STRATEGY=random
export TARGET_SET=ehull
export RUN_GROUP="${RUN_GROUP:-jarvis_full_ehull_random_4seeds}"

exec bash "${SCRIPT_DIR}/train_jarvis_five_properties_4seeds.sh"
