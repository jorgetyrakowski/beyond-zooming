#!/usr/bin/env bash
# E2b: upper bound of crop-level restoration. Every zoom crop is replaced by the same region of the clean
# image at its original resolution (a perfect restorer). If this does not help, no crop restorer can.
source "$(dirname "$0")/../scripts/experiment.sh"
run --bench vstar --degradation lowres --severity 2 --policy clean_crop --tag e2b --concurrency 6
for d in $DEGS; do
  run --bench vstar --degradation "$d" --severity 2 --policy clean_crop --tag e2b --concurrency 6
done
run --bench vstar --degradation lowres --severity 3 --policy clean_crop --tag e2b --concurrency 6
run --bench vstar --degradation mixed --policy clean_crop --tag e2b --concurrency 6
# OCR is the most detail-dependent task: the best case for region-level restoration
run --bench mmerw_ocr --degradation lowres --severity 2 --policy clean_crop --tag e2b --concurrency 6
run --bench mmerw_ocr --degradation lowres --severity 3 --policy clean_crop --tag e2b --concurrency 6
