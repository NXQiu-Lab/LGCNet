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

# Fair framework baseline: same 256-d/4-layer backbone and training protocol
# as the completed full runs, with only the two framework branches disabled.
export FRAMEWORK=baseline
export PROPERTY_PROFILE=matched
export CGCNN_HEAD_ORDER="${CGCNN_HEAD_ORDER:-current}"
export EHULL_SPLIT_STRATEGY=random
export TARGET_SET=five
export RUN_GROUP="${RUN_GROUP:-jarvis_matched_cgcnn_baseline_4seeds}"

exec bash "${SCRIPT_DIR}/train_jarvis_five_properties_4seeds.sh"
