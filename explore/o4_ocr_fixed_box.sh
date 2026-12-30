#!/bin/bash
# O4 (OCR phase): fixed localization. The model's FIRST zoom box is replaced by the box it chose on the clean image
# (--box_from), on the degraded image; with the degraded crop (none) or the clean crop (clean_crop).
# Separates "zoomed into the wrong place" from "cannot read the right place".
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
B=results/e1/mmerw_ocr__clean__none__deepeyes.jsonl
# lowres 3 added later (B2 follow-up): does x8 lose more to localization or to unreadable text?
for d in "lowres 2" "motion_blur 2" "gauss_blur 2" "lowres 3"; do
  set -- $d
  for p in none clean_crop; do
    run --bench mmerw_ocr --degradation $1 --severity $2 --policy $p --box_from $B --tag o4 --concurrency 6
  done
done
