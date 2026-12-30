#!/bin/bash
# B3 at severity 1 (milder): does deciding matter for ACCURACY when the degradation is mild (restoring may not
# help, the defect is harder to see)? Same design and analysis as B3 (explore/b3_mixed.py --sev 1): every OCR
# question as clean, lowres x2 (severity 1) and motion blur severity 1; policies composed from full runs of
# every (version, restorer) cell. Reused: e1 clean none / lowres1 none, b3 clean bicubic, b1 clean deblur_motion,
# b1 clean yn decisions. SwinIR is not used here (x4 model).
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
shell bash scripts/gpu_window.sh scripts/precompute_global.py \
  --job mmerw_ocr:motion_blur:1:deblur_motion --job mmerw_ocr:lowres:1:deblur_motion \
  --job mmerw_ocr:lowres:1:bicubic --job mmerw_ocr:motion_blur:1:bicubic
C="--bench mmerw_ocr --tag b3s1 --concurrency 6"
# 1) stage-1 decisions (cheap, first signal)
run $C --degradation motion_blur --severity 1 --policy decide --decide_prompt yn
run $C --degradation lowres --severity 1 --policy decide --decide_prompt yn
# 2) the main cells: blur1 never / deblurred, lowres1 upscaled
run $C --degradation motion_blur --severity 1 --policy none
run $C --degradation motion_blur --severity 1 --policy global --tool deblur_motion
run $C --degradation lowres --severity 1 --policy global --tool bicubic
# 3) cross cells for the always-X baselines
run $C --degradation lowres --severity 1 --policy global --tool deblur_motion
run $C --degradation motion_blur --severity 1 --policy global --tool bicubic
