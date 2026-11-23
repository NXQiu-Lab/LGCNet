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

# Fair CGCNN baseline for the formation-energy/Ehull full-framework runs:
# preserve the widened CGCNN backbone, property-specific heads, split and
# training protocol, while disabling both added framework branches.
export FRAMEWORK=baseline
export PROPERTY_PROFILE=matched
export CGCNN_HEAD_ORDER="${CGCNN_HEAD_ORDER:-current}"
export TARGET_SET=formation_ehull
export EHULL_SPLIT_STRATEGY=random
export RUN_GROUP="${RUN_GROUP:-jarvis_matched_cgcnn_baseline_formation_ehull_4seeds}"

export LR="${LR:-0.0005}"
export FORMATION_COMPOSITION_DROPOUT="${FORMATION_COMPOSITION_DROPOUT:-0.15}"

exec bash "${SCRIPT_DIR}/train_jarvis_five_properties_4seeds.sh"
