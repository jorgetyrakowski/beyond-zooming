#!/bin/bash
# E1 (point 1): DeepEyes (zoom only) under whole-image synthetic degradation, severities 1-3.
# Results: results/e1/<bench>__<deg><sev>__none__deepeyes.jsonl
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
for d in lowres $DEGS; do for s in 1 2 3; do
  run --bench vstar --degradation $d --severity $s --policy none --tag e1 --concurrency 6
done; done
# MME-RealWorld OCR (1000 stratified questions): clean, lowres 1-3, others at sev 2
run --bench mmerw_ocr --policy none --tag e1 --concurrency 6
for s in 1 2 3; do run --bench mmerw_ocr --degradation lowres --severity $s --policy none --tag e1 --concurrency 6; done
for d in $DEGS; do run --bench mmerw_ocr --degradation $d --severity 2 --policy none --tag e1 --concurrency 6; done
# HR-Bench 4K low resolution
for s in 1 2 3; do run --bench hr4k --degradation lowres --severity $s --policy none --tag e1 --concurrency 3; done
