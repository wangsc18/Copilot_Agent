#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
RUN_DIR="${TRAIN_OUTPUT:-runs/qwen3_8b_reasoning_v1}"

# Start a new adapter from the same unadapted base used in baseline validation.
torchrun --standalone --nproc_per_node=8 run.py train \
  --data data --config configs/3090_8gpu_reasoning_v1.json --output "$RUN_DIR"
