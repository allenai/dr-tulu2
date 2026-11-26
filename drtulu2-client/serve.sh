#!/usr/bin/env bash
# Usage: ./serve.sh [MODEL_OR_CHECKPOINT] [vllm serve options]
# One GPU by default. Pass --data-parallel-size 4 --api-server-count 4 for the four-GPU BCP eval.
set -euo pipefail
model=s42chen/DR-horizons-4B
if [[ $# -gt 0 && $1 != -* ]]; then model=$1; shift; fi
export VLLM_USE_TRITON_FLASH_ATTN=1
exec vllm serve "$model" --host 127.0.0.1 --port 8000 --seed 0 \
    --dtype bfloat16 --max-model-len 262144 --gpu-memory-utilization 0.85 \
    --tensor-parallel-size 1 --data-parallel-size 1 --api-server-count 1 \
    --enable-prefix-caching --language-model-only --mamba-ssm-cache-dtype float32 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --attention-backend FLASH_ATTN "$@"
