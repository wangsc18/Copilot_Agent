#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${VALIDATION_GPU:-0}"
RUN_DIR="${TRAIN_OUTPUT:-runs/qwen3_8b_reasoning_v1}"
MERGED_DIR="$RUN_DIR/merged_bf16"
OUTPUT="${FINETUNED_OUTPUT:-results/qwen3_8b_reasoning_v1_validation}"

if [ ! -f "$MERGED_DIR/deployment.json" ]; then
  python -u export_reasoning_model.py --run "$RUN_DIR" --output "$MERGED_DIR"
fi
python -u evaluate_reasoning_vllm.py --data data --model "$MERGED_DIR" \
  --split validation --max-model-len 9216 --max-new-tokens 768 --output "$OUTPUT"
