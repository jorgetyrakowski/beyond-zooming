#!/bin/bash
# B3: who should decide on a mixed text set? MME-RealWorld OCR, every question as clean, lowres x4
# (severity 2) and motion blur (severity 2): 3000 (id, version) pairs. Policies (never / always-X / size
# rule / full image rules / model yn / hybrid = size rule for low resolution + model for blur / oracle)
# are composed offline by explore/b3_mixed.py from full runs; part 2 runs the hybrid live.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
# Part 1: fill the (version x restorer) matrix so that every policy over {none, bicubic, deblur_motion}
# composes exactly. Existing: e1 none x3, e2 lowres2 bicubic, o2 lowres2 sr_swinir, b1 clean deblur_motion,
# o2 motion_blur2 deblur_motion. Missing: clean bicubic, lowres2 deblur_motion, motion_blur2 bicubic.
shell bash scripts/gpu_window.sh scripts/precompute_global.py \
  --job mmerw_ocr:lowres:2:deblur_motion --job mmerw_ocr:motion_blur:2:bicubic --job mmerw_ocr:clean:0:bicubic
C="--bench mmerw_ocr --tag b3 --concurrency 6"
run $C --degradation clean --policy global --tool bicubic
run $C --degradation lowres --severity 2 --policy global --tool deblur_motion
run $C --degradation motion_blur --severity 2 --policy global --tool bicubic
# Part 2: the hybrid policy live (stage 1: short side < short_side_max -> sr_tool, else the yn query ->
# deblur_motion; stage 2 unchanged). Threshold 800 px from data/rules_size_ocr.json: the composed pooled
# accuracy is flat for 600-1000 px and 2-fold CV picked 550 / 950 (results/b3/summary.md), so the middle
# of the plateau. bicubic as sr_tool: every cache exists, no GPU restoration during the episodes.
for d in "clean" "lowres --severity 2" "motion_blur --severity 2"; do
  run $C --degradation $d --policy hybrid_global --rules_path data/rules_size_ocr.json --decide_prompt yn \
    --sr_tool bicubic --tool deblur_motion
done
