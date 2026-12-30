#!/bin/bash
# D1: mild defocus (gauss_blur severity 1, sigma 1.5 at 1024 px) on MME-RealWorld OCR. At severity 2 no restorer
# helped (O2 part 3: whole-image Restormer-defocus +1.0, DPIR with the true kernel +1.8, both n.s.). Question:
# is mild defocus recoverable? If yes, defocus is a second "visible and recoverable" blur for self-decision (D2);
# if not, it is "visible but not recoverable" (D3: what the model's yn decision wastes).
# Reused: e1 clean none, b1 clean yn decisions and clean + global deblur_motion.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
shell bash scripts/gpu_window.sh scripts/precompute_global.py \
  --job mmerw_ocr:gauss_blur:1:deblur_defocus --job mmerw_ocr:gauss_blur:1:deblur_motion \
  --job mmerw_ocr:gauss_blur:1:deblur_dpir
C="--bench mmerw_ocr --tag d1 --concurrency 6"
# 1) stage-1 decision (cheap, first signal): does the model call mild defocus blurry?
run $C --degradation gauss_blur --severity 1 --policy decide --decide_prompt yn
# 2) baseline and whole-image restorers: matched blind (Restormer-defocus), the tool the B1/B3 pipeline would
#    use (Restormer-motion), and the non-blind true-kernel upper bound (DPIR)
run $C --degradation gauss_blur --severity 1 --policy none
run $C --degradation gauss_blur --severity 1 --policy global --tool deblur_defocus
run $C --degradation gauss_blur --severity 1 --policy global --tool deblur_motion
run $C --degradation gauss_blur --severity 1 --policy global --tool deblur_dpir
