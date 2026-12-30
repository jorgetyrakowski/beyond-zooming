#!/bin/bash
# B2: the B1 two-stage design on low resolution. Can DeepEyes decide (stage 1, separate query) whether
# the whole image should be super-resolved before the unchanged DeepEyes episode (stage 2)?
# MME-RealWorld OCR, clean + lowres severity 2 (x4). Restorers: sr_swinir (faithful SR, best on x4 in O2)
# and bicubic (near-free control). E5a predicts the model cannot see low resolution, so the decision
# prompts are worded for it (yn_lr, qyn_lr) and the E5a probe is reused with target "lowres" (probe6_lr);
# the blur-worded yn is run as a control.
# Part 2 (clean0 sr_swinir cache + clean global sr_swinir + live self_global with the best variant) is
# decided after part 1: see the bottom of this file.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
# GPU window: whole-image caches (lowres2 inputs are ~0.2 MP, fast) + per-image restoration cost
shell bash scripts/gpu_window.sh scripts/precompute_global.py \
  --job mmerw_ocr:lowres:2:sr_swinir --job mmerw_ocr:lowres:2:bicubic --job mmerw_ocr:clean:0:bicubic
shell bash scripts/gpu_window.sh explore/b2_restore_cost.py --n 50
C="--bench mmerw_ocr --tag b2 --concurrency 6"
# 1) decision only, both halves
for v in yn_lr qyn_lr probe6_lr yn; do
  run $C --degradation clean --policy decide --decide_prompt $v
  run $C --degradation lowres --severity 2 --policy decide --decide_prompt $v
done
# 2) cheap always-restore baseline on clean (bicubic up to the model cap, then back to the original size)
run $C --degradation clean --policy global --tool bicubic
# 3) stage-1 latency at concurrency 1 (the concurrent runs above do not give per-question latency)
run --bench mmerw_ocr --tag b2_cost --concurrency 1 --n 100 --degradation lowres --severity 2 --policy decide --decide_prompt yn_lr
# 4) canonical-size decision: the image is resized (bicubic) to long side 2048 for the stage-1 query only,
#    so a x4 low-res image is enlarged and looks blurry; asked with the blur-worded yn / qyn questions
for v in yn_c2048 qyn_c2048; do
  run $C --degradation clean --policy decide --decide_prompt $v
  run $C --degradation lowres --severity 2 --policy decide --decide_prompt $v
done
# 5) does a stronger degradation get noticed? decision only on lowres x8 (severity 3); the clean half is
#    shared with 1) and 4). Reused: e1 lowres3 none, o2 lowres3 global sr_swinir_x8, e2 lowres3 global bicubic
for v in yn yn_c2048; do
  run $C --degradation lowres --severity 3 --policy decide --decide_prompt $v
done

# Part 2 (after reviewing part 1; uncomment):
# shell bash scripts/gpu_window.sh scripts/precompute_global.py --job mmerw_ocr:clean:0:sr_swinir
# run $C --degradation clean --policy global --tool sr_swinir
# for v in <best variant>; do
#   run $C --degradation clean --policy self_global --decide_prompt $v --tool sr_swinir
#   run $C --degradation lowres --severity 2 --policy self_global --decide_prompt $v --tool sr_swinir
# done
