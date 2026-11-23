#!/usr/bin/env bash
set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACTION="${1:-plan}"
MODEL="${2:-both}"
DATA_VERSION="${DATA_VERSION:-single_properties_v1}"
RUN_ID="${RUN_ID:-single_properties_v1}"
C2DB_ROOT="${C2DB_ROOT:-${RELEASE_ROOT}/data/c2db/raw}"
BASE_PREPARED="${BASE_PREPARED:-${RELEASE_ROOT}/data/c2db}"
PREPARED_DIR="${PREPARED_DIR:-${RELEASE_ROOT}/data/c2db/properties}"
GPU_IDS="${GPU_IDS:-0}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_SILENT=true
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ || ! "$DATA_VERSION" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'RUN_ID and DATA_VERSION must be simple names, not paths' >&2; exit 2
fi
case "$ACTION" in
    prepare)
        "$PYTHON_BIN" -B "$PROJECT_ROOT/properties/data.py" --source "$C2DB_ROOT" \
            --base-prepared "$BASE_PREPARED" --output "$PREPARED_DIR" \
            --min-total "${MIN_TOTAL:-500}" --min-per-split "${MIN_PER_SPLIT:-40}"
        ;;
    plan|check|smoke|train|report)
        if [[ "$GPU_IDS" == *,* || "${MAX_PARALLEL:-1}" != 1 ]]; then
            echo 'One GPU per invocation; MAX_PARALLEL must be 1. Use separate commands for the two models.' >&2; exit 2
        fi
        export CUDA_VISIBLE_DEVICES="$GPU_IDS"
        "$PYTHON_BIN" -B "$PROJECT_ROOT/properties/launch.py" "$ACTION" --model "$MODEL" \
            --prepared "$PREPARED_DIR" --run-id "$RUN_ID" --targets "${TARGETS:-all}" \
            --seeds "${MODEL_SEEDS:-0,1,2}" --workers "${WORKERS:-5}" \
            --lgcnet-rotation "${LGCNET_ROTATION:-off}" --prism-rotation "${PRISM_ROTATION:-on}" \
            --epochs "${EPOCHS:-500}" --lr "${LR:-0.001}"
        ;;
    summary)
        "$PYTHON_BIN" -B "$PROJECT_ROOT/properties/summarize.py" \
            --runs "$PROJECT_ROOT/properties/runs/$RUN_ID" --expected-seeds "${MODEL_SEEDS:-0,1,2}"
        ;;
    *) echo 'Usage: bash c2db_formation/scripts/properties/run.sh {prepare|plan|check|smoke|train|report|summary} [both|lgcnet|prism]' >&2; exit 2 ;;
esac
