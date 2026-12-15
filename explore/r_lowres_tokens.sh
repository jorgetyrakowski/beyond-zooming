#!/bin/bash
# R (after the team's Experiment B and the "bicubic only works because lowres is bicubic" critique):
# on MME-RealWorld OCR, is the low-resolution gain of whole-image restoration real restoration or visual-token budget?
#   r1: token controls on the existing bicubic lowres x4
#       nearest     = as many pixels as bicubic, no interpolation (pixel replication)
#       bicubic_x2  = x2 only, NOT resized back to the original size (deployable: the original size is unknown);
#                     same token budget as native lowres x2 (80.2) but the information of x4
#   r2: camera-like low resolution (degrade.lowres_real: optical blur -> area downsample -> noise -> JPEG), x4,
#       which no restorer here was trained on exactly; SwinIR-classical (bicubic-trained) vs Real-ESRGAN / ESRNet
#       (trained on synthetic realistic degradations) vs bicubic
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
shell bash scripts/gpu_window.sh scripts/precompute_global.py \
  --job mmerw_ocr:lowres:2:nearest --job mmerw_ocr:lowres:2:bicubic_x2 \
  --job mmerw_ocr:lowres_real:2:bicubic --job mmerw_ocr:lowres_real:2:sr_swinir \
  --job mmerw_ocr:lowres_real:2:sr_esrgan --job mmerw_ocr:lowres_real:2:sr_esrnet
C="--bench mmerw_ocr --concurrency 6"
run $C --tag r1 --degradation lowres --severity 2 --policy global --tool nearest
run $C --tag r1 --degradation lowres --severity 2 --policy global --tool bicubic_x2
run $C --tag r2 --degradation lowres_real --severity 2 --policy none
for t in bicubic sr_swinir sr_esrgan sr_esrnet; do
  run $C --tag r2 --degradation lowres_real --severity 2 --policy global --tool $t
done
