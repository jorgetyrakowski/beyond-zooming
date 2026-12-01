#!/bin/bash
# Serve the policy model with vLLM's OpenAI-compatible server.
# Usage: bash scripts/serve.sh [deepeyes|qwen] [port]     (env GPU_UTIL, default 0.86 on a 24 GB GPU)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
M=${1:-deepeyes}; PORT=${2:-18900}
if [ "$M" = deepeyes ]; then MODEL=ChenShawn/DeepEyes-7B; else MODEL=Qwen/Qwen2.5-VL-7B-Instruct; fi
# large multi-image prefills fragment the allocator (one OOM on MME-RealWorld at 0.88)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# images are passed as file:// URLs; only files under the repo (data/, tmp/) may be read
exec "$VLLM" serve $MODEL \
  --port $PORT --served-model-name $M \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization ${GPU_UTIL:-0.86} \
  --limit-mm-per-prompt '{"image": 12, "video": 0}' --max-num-batched-tokens 16384 \
  --mm-processor-kwargs '{"max_pixels": 12845056, "min_pixels": 3136}' \
  --allowed-local-media-path "$ROOT" \
  --max-num-seqs 16 --mm-processor-cache-gb 1 --enable-prefix-caching --seed 0
