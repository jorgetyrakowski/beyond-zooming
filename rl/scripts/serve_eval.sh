#!/bin/bash
# vLLM server for evaluating the RL pilot (base DeepEyes and trained checkpoints) with run.py of the main repo.
#   bash scripts/serve_eval.sh <model path or HF id> <served name> <gpu> <port>
# Same engine (vllm 0.34, stack A in the main requirements.txt) and flags as the main repo's scripts/serve.sh, except
# --max-model-len 65536: the whole-image restore tool sends a second full image (up to 16384 visual tokens each on
# MME-RealWorld), which overflows 32768. Every model in the RL comparison is served this way.
set -euo pipefail
MODEL=$1; NAME=$2; GPU=$3; PORT=$4
source "$(dirname "$0")/env.sh"
# optional: CUDA forward-compatibility libraries when the driver is older than the CUDA build of vllm
[ -n "${BZ_CUDA_COMPAT:-}" ] && export LD_LIBRARY_PATH=$BZ_CUDA_COMPAT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$VLLM" serve "$MODEL" \
  --port "$PORT" --served-model-name "$NAME" \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization ${GPU_UTIL:-0.5} \
  --limit-mm-per-prompt '{"image": 12, "video": 0}' --max-num-batched-tokens 16384 \
  --mm-processor-kwargs '{"max_pixels": 12845056, "min_pixels": 3136}' \
  --allowed-local-media-path "$BZ_UPSTREAM" \
  --max-num-seqs 16 --mm-processor-cache-gb 1 --enable-prefix-caching --seed 0
