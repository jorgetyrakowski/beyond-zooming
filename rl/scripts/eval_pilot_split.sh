#!/bin/bash
# Same as eval_pilot.sh, but clean and motion blur 2 each go to their own server (two GPUs serving the same model).
#   bash scripts/eval_pilot_split.sh <clean port> <blur port> zoom|restore
set -euo pipefail
PC=$1; PB=$2; PROMPT=$3
source "$(dirname "$0")/env.sh"
cd "$BZ_UPSTREAM"
case $PROMPT in
  zoom) POL=(--policy none) ;;
  restore) POL=(--policy prompt_global --restore_impl deblur_motion) ;;
  *) echo "zoom or restore"; exit 1 ;;
esac
CUDA_VISIBLE_DEVICES="" "$PY" run.py --bench mmerw_ocr --degradation clean "${POL[@]}" --tag rl_eval --concurrency 8 \
  --api_url "http://localhost:$PC/v1" &
CUDA_VISIBLE_DEVICES="" "$PY" run.py --bench mmerw_ocr --degradation motion_blur --severity 2 "${POL[@]}" --tag rl_eval \
  --concurrency 8 --api_url "http://localhost:$PB/v1" &
wait
