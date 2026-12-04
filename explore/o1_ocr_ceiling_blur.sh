#!/bin/bash
# O1 (OCR phase): ceiling of crop restoration under blur on MME-RealWorld OCR. Every zoom crop is replaced by the
# same region of the clean image (a perfect deblurrer). Low resolution was done in E2b.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
for d in motion_blur gauss_blur; do
  run --bench mmerw_ocr --degradation $d --severity 2 --policy clean_crop --tag o1 --concurrency 6
done
