#!/usr/bin/env bash
# LGCNet JARVIS 脚本公共函数。
#
# 优先在启动命令里改环境变量，不建议直接改这个文件：
#   SEEDS="123 456" TARGETS="ehull mbj_bandgap" GPU_IDS="0 1" ./train_v15_ablation_suite.sh

set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LGCNET_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${LGCNET_DIR}"

DATASET_NAME="${DATASET_NAME:-jarvis_local}"
DATASET_PATH="${DATASET_PATH:-${RELEASE_ROOT}/data/jarvis/jdft_3d-8-18-2021.json}"
GPU_IDS="${GPU_IDS:-${GPU_ID:-0}}"
# 按空格拆分，例如 GPU_IDS="0 1 2 3"。
read -r -a GPU_LIST <<< "${GPU_IDS}"
if (( ${#GPU_LIST[@]} == 0 )); then
    echo "[error] GPU_IDS is empty" >&2
    exit 1
fi
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"

EPOCHS="${EPOCHS:-600}"
BATCH_SIZE="${BATCH_SIZE:-64}"
BATCH_ACCUMULATION="${BATCH_ACCUMULATION:-1}"
LR="${LR:-0.001}"
WARMUP="${WARMUP:-0.01}"
WORKERS="${WORKERS:-4}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"
THREADS="${THREADS:-4}"
INTEROP_THREADS="${INTEROP_THREADS:-1}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
FULL_METRICS_EVERY="${FULL_METRICS_EVERY:-0}"

CPU_LIB_THREADS="${CPU_LIB_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${CPU_LIB_THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${CPU_LIB_THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${CPU_LIB_THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${CPU_LIB_THREADS}}"

WANDB_MODE="${WANDB_MODE:-disabled}"
WANDB_DISABLED="${WANDB_DISABLED:-true}"
export WANDB_MODE WANDB_DISABLED

RUNNING_JOBS=0
FAILED_STATUS=0
NEXT_GPU_INDEX=0

bool_true() {
    case "${1:-false}" in
        true|TRUE|True|1|yes|YES|Yes|on|ON|On) return 0 ;;
        *) return 1 ;;
    esac
}

require_dataset() {
    if [[ ! -f "${DATASET_PATH}" ]]; then
        echo "[error] DATASET_PATH does not exist: ${DATASET_PATH}" >&2
        exit 1
    fi
}

wait_for_slot() {
    while (( RUNNING_JOBS >= MAX_PARALLEL )); do
        if ! wait -n; then
            FAILED_STATUS=1
        fi
        RUNNING_JOBS=$((RUNNING_JOBS - 1))
    done
}

drain_jobs() {
    while (( RUNNING_JOBS > 0 )); do
        if ! wait -n; then
            FAILED_STATUS=1
        fi
        RUNNING_JOBS=$((RUNNING_JOBS - 1))
    done

    if (( FAILED_STATUS != 0 )); then
        echo "[error] At least one training job failed. Check logs/." >&2
        exit "${FAILED_STATUS}"
    fi
}

run_lgcnet_job() {
    local result_group="$1"
    local run_tag="$2"
    local seed="$3"
    local target="$4"
    local wandb_project="$5"
    local log_dir="$6"
    shift 6

    local run_name="${result_group}/${run_tag}_${target}"
    local result_file="results/${run_name}/${seed}/test/stats.json"
    local log_file="${log_dir}/${run_tag}_${target}_seed${seed}.log"

    if bool_true "${SKIP_EXISTING}" && [[ -f "${result_file}" ]]; then
        echo "[skip] ${run_name} seed=${seed} target=${target} already has ${result_file}"
        return 0
    fi

    wait_for_slot
    mkdir -p "${log_dir}"

    local gpu="${GPU_LIST[$((NEXT_GPU_INDEX % ${#GPU_LIST[@]}))]}"
    NEXT_GPU_INDEX=$((NEXT_GPU_INDEX + 1))

    echo "[run] group=${result_group} tag=${run_tag} seed=${seed} target=${target} gpu=${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
        --seed "${seed}" \
        --name "${run_name}" \
        --model LGCNet \
        --dataset "${DATASET_NAME}" \
        --dataset_path "${DATASET_PATH}" \
        --figshare_target "${target}" \
        --wandb_project "${wandb_project}" \
        --batch "${BATCH_SIZE}" \
        --batch_accumulation "${BATCH_ACCUMULATION}" \
        --epochs "${EPOCHS}" \
        --lr "${LR}" \
        --warmup "${WARMUP}" \
        --workers "${WORKERS}" \
        --eval_workers "${EVAL_WORKERS}" \
        --threads "${THREADS}" \
        --interop_threads "${INTEROP_THREADS}" \
        --prefetch_factor "${PREFETCH_FACTOR}" \
        --full_metrics_every "${FULL_METRICS_EVERY}" \
        --disable_tqdm \
        "$@" > "${log_file}" 2>&1 &

    RUNNING_JOBS=$((RUNNING_JOBS + 1))
}
