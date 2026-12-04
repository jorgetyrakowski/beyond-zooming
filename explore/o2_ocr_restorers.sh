#!/bin/bash
# O2 (OCR phase): real restorers on the zoomed crop vs on the whole image, MME-RealWorld OCR, severity 2.
#   low resolution: SwinIR classical (faithful, trained on bicubic downsampling = our degradation)
#   blur: Restormer (blind, realistic) and DPIR (non-blind, given the true PSF = oracle-kernel upper bound)
# Bicubic / Real-ESRGAN (crop and global) are in E2.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
R=results/e1
# GPU window: whole-image restorations, then the first-zoom crops (boxes from the no-restoration runs)
shell bash scripts/gpu_window.sh scripts/precompute_global.py \
  --job mmerw_ocr:lowres:2:sr_swinir --job mmerw_ocr:lowres:3:sr_swinir_x8 \
  --job mmerw_ocr:motion_blur:2:deblur_motion --job mmerw_ocr:motion_blur:2:deblur_dpir \
  --job mmerw_ocr:gauss_blur:2:deblur_defocus --job mmerw_ocr:gauss_blur:2:deblur_dpir
shell bash scripts/gpu_window.sh scripts/precompute_crops.py --bench mmerw_ocr \
  --job lowres:2:sr_swinir:$R/mmerw_ocr__lowres2__none__deepeyes.jsonl \
  --job motion_blur:2:deblur_motion:$R/mmerw_ocr__motion_blur2__none__deepeyes.jsonl \
  --job motion_blur:2:deblur_dpir:$R/mmerw_ocr__motion_blur2__none__deepeyes.jsonl \
  --job gauss_blur:2:deblur_defocus:$R/mmerw_ocr__gauss_blur2__none__deepeyes.jsonl \
  --job gauss_blur:2:deblur_dpir:$R/mmerw_ocr__gauss_blur2__none__deepeyes.jsonl
C="--bench mmerw_ocr --tag o2 --concurrency 6"
run $C --degradation lowres --severity 2 --policy forced --tool sr_swinir
run $C --degradation lowres --severity 2 --policy global --tool sr_swinir
run $C --degradation lowres --severity 3 --policy global --tool sr_swinir_x8
for t in deblur_motion deblur_dpir; do
  run $C --degradation motion_blur --severity 2 --policy forced --tool $t
  run $C --degradation motion_blur --severity 2 --policy global --tool $t
done
for t in deblur_defocus deblur_dpir; do
  run $C --degradation gauss_blur --severity 2 --policy forced --tool $t
  run $C --degradation gauss_blur --severity 2 --policy global --tool $t
done
