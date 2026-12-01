#!/bin/bash
# E5c (point 5): mixed set - every sample gets its own random degradation type (clean + 6) and
# severity 1-3 (src/degrade.py:resolve). Three independent draws over V*: mixed, mixedB, mixedC.
# Compares who decides the restoration: nobody / generalist / rules / the model (typed tool) / oracle,
# applied to the crop or to the whole image. Analysis: python explore/e5c_analyze_mixed.py results/e5c [draws]
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
shell bash scripts/gpu_window.sh scripts/precompute_global.py --mixed mixed,mixedB,mixedC
for m in mixed mixedB mixedC; do
  run --bench vstar --degradation $m --policy none --tag e5c --concurrency 6
  run --bench vstar --degradation $m --policy global --tool oracle --tag e5c --concurrency 6
  run --bench vstar --degradation $m --policy rule_global --rules_path data/rules_image.json --tag e5c --concurrency 6
  run --bench vstar --degradation $m --policy global --tool sr_esrgan --tag e5c --concurrency 6
  run --bench vstar --degradation $m --policy prompt_typed --restore_impl sr_esrgan --tag e5c --concurrency 6
  run --bench vstar --degradation $m --policy oracle --tag e5c --concurrency 6
done
# first draw only: further crop-level policies and controls
run --bench vstar --degradation mixed --policy placebo --tag e5c --concurrency 6
run --bench vstar --degradation mixed --policy rule --rules_path data/rules_crop.json --tag e5c --concurrency 6
run --bench vstar --degradation mixed --policy forced --tool sr_esrgan --tag e5c --concurrency 6
run --bench vstar --degradation mixed --policy prompt_generic --restore_impl oracle --tag e5c --concurrency 6
