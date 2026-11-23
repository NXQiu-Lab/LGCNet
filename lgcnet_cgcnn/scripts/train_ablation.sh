#!/usr/bin/env bash
set -euo pipefail

# Portable release runtime defaults.
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true
export GPU_IDS="${GPU_IDS:-0}"
export MAX_PARALLEL="${MAX_PARALLEL:-1}"


GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true

DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the CGCNN CIF dataset directory}"
SEED="${SEED:-123}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-256}"
RESULTS_DIR="${RESULTS_DIR:-results}"
EXPERIMENT="${EXPERIMENT:-cgcnn_lgc_ablation}"

read -r -a GPU_ARRAY <<< "$GPU_IDS"
if (( MAX_PARALLEL < 1 || MAX_PARALLEL > ${#GPU_ARRAY[@]} )); then
  echo "MAX_PARALLEL must be between 1 and the number of GPU_IDS" >&2
  exit 2
fi

frameworks=(baseline global composition full)
active=0
slot=0
for framework in "${frameworks[@]}"; do
  gpu="${GPU_ARRAY[$slot]}"
  CUDA_VISIBLE_DEVICES="$gpu" python train.py "$DATA_ROOT" \
    --name "${EXPERIMENT}_${framework}" \
    --results-dir "$RESULTS_DIR" \
    --framework "$framework" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" &
  active=$((active + 1))
  slot=$(((slot + 1) % MAX_PARALLEL))
  if (( active == MAX_PARALLEL )); then
    wait
    active=0
  fi
done
wait

