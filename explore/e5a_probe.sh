#!/bin/bash
# E5a (point 5): can DeepEyes name the degradation? 6-way multiple choice (options shuffled per
# sample) on the whole image and on the GT target region. Results: results/e5a
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
for r in full target; do
  run --bench vstar --policy probe --probe_region $r --tag e5a --concurrency 8
  for d in lowres $DEGS; do run --bench vstar --degradation $d --severity 2 --policy probe --probe_region $r --tag e5a --concurrency 8; done
done
