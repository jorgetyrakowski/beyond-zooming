#!/bin/bash
# Evaluate one served model (scripts/serve_eval.sh) on the 1000-question MME-RealWorld OCR set, clean and motion blur 2.
#   bash scripts/eval_pilot.sh <port> zoom      # DeepEyes prompt, zoom tool only      (base model, C1)
#   bash scripts/eval_pilot.sh <port> restore   # + whole-image image_restore_tool       (base model, A)
# Results: $BZ_UPSTREAM/results/rl_eval/mmerw_ocr__<deg>__<policy>__<served name>.jsonl (run.py resumes).
set -euo pipefail
PORT=$1; PROMPT=$2
source "$(dirname "$0")/env.sh"
cd "$BZ_UPSTREAM"
case $PROMPT in
  zoom) POL=(--policy none) ;;
  restore) POL=(--policy prompt_global --restore_impl deblur_motion) ;;
  *) echo "zoom or restore"; exit 1 ;;
esac
for DEG in "--degradation clean" "--degradation motion_blur --severity 2"; do
  CUDA_VISIBLE_DEVICES="" "$PY" run.py --bench mmerw_ocr $DEG "${POL[@]}" --tag rl_eval --concurrency 8 \
    --api_url "http://localhost:$PORT/v1" &
done
wait
