#!/usr/bin/env bash
set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


# Independent entry point; do not replace run.sh while its seed queue is running.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_SILENT=true
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="${GPU_IDS}"
DATA_VERSION="${DATA_VERSION:-c2db_v1}"
PREPARED_DIR="${PREPARED_DIR:-${RELEASE_ROOT}/data/c2db}"
MODEL_SEEDS="${MODEL_SEEDS:-0 1 2}"
WORKERS="${WORKERS:-5}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PROFILE="${PROFILE:-controlled}"
ACTION="${1:-}"
MODEL="${2:-}"
ROTATION="${3:-}"
case "${ACTION}" in
    train|check|smoke|report) ;;
    *) echo 'Usage: bash c2db_formation/scripts/pretrain/run_rotation.sh {check|smoke|train|report} {lgcnet|prism} {on|off}' >&2; exit 2 ;;
esac
case "${MODEL}" in lgcnet|prism) ;; *) echo 'Choose lgcnet or prism' >&2; exit 2 ;; esac
case "${ROTATION}" in on|off) ;; *) echo 'Choose explicit rotation on or off' >&2; exit 2 ;; esac
case "${PROFILE}" in
    controlled) EPOCHS=500; LR=0.001 ;;
    historical)
        if [[ "${MODEL}" != lgcnet ]]; then echo 'Historical profile is only for LGCNet' >&2; exit 2; fi
        EPOCHS=600; LR=0.0005 ;;
    *) echo 'PROFILE must be controlled or historical' >&2; exit 2 ;;
esac
# Profiles deliberately set both values; external EPOCHS/LR cannot silently mix protocols.
RUN_ID="${RUN_ID:-c2db_rotation_${PROFILE}_${MODEL}_${ROTATION}}"
if [[ ! "${RUN_ID}" =~ ^c2db_rotation_[a-zA-Z0-9_-]+$ ]]; then
    echo 'Use a new RUN_ID beginning with c2db_rotation_ to keep existing jobs isolated' >&2; exit 2
fi
if [[ "${MAX_PARALLEL}" != 1 || "${GPU_IDS}" == *,* ]]; then
    echo 'Use one GPU per invocation and MAX_PARALLEL=1' >&2; exit 2
fi
case "${ACTION}" in
    check) seeds=(0); flags=(--check) ;;
    smoke) seeds=(0); flags=(--smoke) ;;
    train) read -r -a seeds <<< "${MODEL_SEEDS}"; flags=() ;;
    report) read -r -a seeds <<< "${MODEL_SEEDS}"; flags=(--report-only) ;;
esac
if [[ ${#seeds[@]} -eq 0 ]]; then echo 'Empty MODEL_SEEDS' >&2; exit 2; fi
for seed in "${seeds[@]}"; do
    echo "${ACTION}: ${MODEL}, rotation=${ROTATION}, profile=${PROFILE}, epochs=${EPOCHS}, lr=${LR}, seed=${seed}, GPU_IDS=${GPU_IDS}, MAX_PARALLEL=${MAX_PARALLEL}, RUN_ID=${RUN_ID}"
    "${PYTHON_BIN}" "${PROJECT_ROOT}/train_rotation.py" --model "${MODEL}" \
        --rotation "${ROTATION}" --profile "${PROFILE}" --run-id "${RUN_ID}" \
        --prepared "${PREPARED_DIR}" --seed "${seed}" --epochs "${EPOCHS}" \
        --lr "${LR}" --workers "${WORKERS}" "${flags[@]}"
done
