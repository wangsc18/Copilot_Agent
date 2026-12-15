#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Use the already activated qwen35 environment; no installation or torchrun.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-/data/wsc/data/Agent/models/Qwen3-8B}"
OUTPUT="${BASE_OUTPUT:-results/qwen3_8b_base_reasoning_v1}"

python -u run.py audit --data data --model "$MODEL" --max-length 8192 \
  --output results/reasoning_v1_token_audit.json
python -u evaluate_reasoning_vllm.py --data data --model "$MODEL" \
  --split validation --max-model-len 9216 --max-new-tokens 768 \
  --output "$OUTPUT"
