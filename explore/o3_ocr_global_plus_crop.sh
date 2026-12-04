#!/bin/bash
# O3 (OCR phase): does restoring the zoomed crop help ON TOP of a restored whole image?
# The model navigates the globally restored image; each zoom crop is re-made from the DEGRADED image's region
# with a crop restorer (--crop_tool), or taken from the clean image (--crop_tool clean, the ceiling).
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
shell bash scripts/gpu_window.sh scripts/precompute_crops.py --bench mmerw_ocr \
  --job lowres:2:sr_swinir:results/e2/mmerw_ocr__lowres2__global-bicubic__deepeyes.jsonl \
  --job motion_blur:2:deblur_dpir:results/o2/mmerw_ocr__motion_blur2__global-deblur_motion__deepeyes.jsonl
C="--bench mmerw_ocr --tag o3 --concurrency 6"
for ct in clean sr_swinir; do
  run $C --degradation lowres --severity 2 --policy global --tool bicubic --crop_tool $ct
done
for ct in clean deblur_dpir; do
  run $C --degradation motion_blur --severity 2 --policy global --tool deblur_motion --crop_tool $ct
done
