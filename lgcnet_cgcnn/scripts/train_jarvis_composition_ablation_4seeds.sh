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
# Visible runtime configuration: GPU 1 and GPU 2, two processes on each.
# ============================================================
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"

export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FRAMEWORK=composition
export PROPERTY_PROFILE=matched
export CGCNN_HEAD_ORDER="${CGCNN_HEAD_ORDER:-current}"
export EHULL_SPLIT_STRATEGY=random
export TARGET_SET=five
export RUN_GROUP="${RUN_GROUP:-jarvis_composition_ablation_4seeds}"

exec bash "${SCRIPT_DIR}/train_jarvis_five_properties_4seeds.sh"
