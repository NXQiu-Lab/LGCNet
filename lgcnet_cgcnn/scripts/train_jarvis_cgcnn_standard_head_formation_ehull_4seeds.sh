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

# Matched CGCNN structural baseline:
# - FRAMEWORK=baseline disables both MVN/global and CAAE/composition branches.
# - PROPERTY_PROFILE=official makes every target use the ordinary legacy head;
#   it does not switch the backbone/training settings to official CGCNN here.
# - The common runner therefore keeps the current matched 256-d/4-layer CGCNN
#   backbone, optimizer, scheduler, batch size and training length.
export FRAMEWORK=baseline
export PROPERTY_PROFILE=official
export CGCNN_HEAD_ORDER="${CGCNN_HEAD_ORDER:-current}"
export TARGET_SET=formation_ehull
export EHULL_SPLIT_STRATEGY=random
export RUN_GROUP="${RUN_GROUP:-jarvis_cgcnn_standard_head_formation_ehull_4seeds}"

export LR="${LR:-0.0005}"

exec bash "${SCRIPT_DIR}/train_jarvis_five_properties_4seeds.sh"
