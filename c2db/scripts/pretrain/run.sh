#!/usr/bin/env bash
set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


# Shared server entry point. This folder includes both source implementations.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
MAX_ROOT="${MAX_ROOT:-$(dirname -- "${PROJECT_ROOT}")}"
C2DB_ROOT="${C2DB_ROOT:-${RELEASE_ROOT}/data/c2db/raw}"
EXTERNAL_ROOT="${EXTERNAL_ROOT:-}"
DATA_VERSION="${DATA_VERSION:-c2db_v1}"
PREPARED_DIR="${PREPARED_DIR:-${RELEASE_ROOT}/data/c2db}"
RUN_ID="${RUN_ID:-c2db_v1}"
SPLIT_STRATEGY="${SPLIT_STRATEGY:-random}"
MODEL_SEEDS="${MODEL_SEEDS:-0 1 2}"
GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
WORKERS="${WORKERS:-5}"
EPOCHS="${EPOCHS:-500}"
LR="${LR:-0.001}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_SILENT=true
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="${GPU_IDS}"

if [[ "${MAX_PARALLEL}" != 1 || "${GPU_IDS}" == *,* ]]; then
    echo 'Use one GPU per invocation: GPU_IDS=4 MAX_PARALLEL=1. Jobs run sequentially.' >&2
    exit 2
fi
if [[ ! "${DATA_VERSION}" =~ ^[a-zA-Z0-9_-]+$ || ! "${RUN_ID}" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'Invalid DATA_VERSION or RUN_ID' >&2; exit 2
fi
ACTION="${1:-}"
MODEL="${2:-both}"
case "${MODEL}" in
    both) models=(lgcnet prism) ;;
    lgcnet|prism) models=("${MODEL}") ;;
    *) echo 'Model must be lgcnet, prism or both' >&2; exit 2 ;;
esac
case "${ACTION}" in
    prepare)
        "${PYTHON_BIN}" "${PROJECT_ROOT}/prepare.py" --source "${C2DB_ROOT}" \
            --external "${EXTERNAL_ROOT}" --output "${PREPARED_DIR}" \
            --split-seed 123 --split-strategy "${SPLIT_STRATEGY}"
        ;;
    check|smoke|train|report)
        for model in "${models[@]}"; do
            case "${ACTION}" in
                check) seeds=(0); flags=(--check) ;;
                smoke) seeds=(0); flags=(--smoke) ;;
                train) read -r -a seeds <<< "${MODEL_SEEDS}"; flags=() ;;
                report) read -r -a seeds <<< "${MODEL_SEEDS}"; flags=(--report-only) ;;
            esac
            if [[ ${#seeds[@]} -eq 0 ]]; then echo 'Empty MODEL_SEEDS' >&2; exit 2; fi
            for seed in "${seeds[@]}"; do
                echo "C2DB ${ACTION}: ${model}, model_seed=${seed}, split_seed=123, RUN_ID=${RUN_ID}, GPU_IDS=${GPU_IDS}, MAX_PARALLEL=${MAX_PARALLEL}"
                "${PYTHON_BIN}" "${PROJECT_ROOT}/train_source.py" --model "${model}" \
                    --prepared "${PREPARED_DIR}" --run-id "${RUN_ID}" --seed "${seed}" \
                    --epochs "${EPOCHS}" --lr "${LR}" --workers "${WORKERS}" "${flags[@]}"
            done
        done
        ;;
    summary)
        "${PYTHON_BIN}" "${PROJECT_ROOT}/summarize.py" --run-id "${RUN_ID}"
        ;;
    *) echo 'Usage: bash c2db_formation/scripts/pretrain/run.sh {prepare|check|smoke|train|report|summary} [lgcnet|prism|both]' >&2; exit 2 ;;
esac
