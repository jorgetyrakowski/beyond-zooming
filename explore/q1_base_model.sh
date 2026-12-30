#!/bin/bash
# Q1: the base model without zooming. Qwen2.5-VL-7B-Instruct (DeepEyes' base model) answers in one greedy
# single turn, with no system prompt and no tools (--agent plain), on MME-RealWorld OCR. Same images and the
# same whole-image restorations as the DeepEyes runs (all read from data/cache/global, no GPU window needed).
# Question: is whole-image restoration specific to the zooming agent, or does the plain VLM gain as much?
# DeepEyes counterparts: e1 clean / lowres2 / motion_blur2 none, o2 lowres2 global sr_swinir, e2 lowres2 global
# bicubic, o2 motion_blur2 global deblur_motion, b1 clean global deblur_motion.
# Launch with the Qwen server: bash scripts/launch.sh mai-queue 7G SERVE_MODEL=qwen bash scripts/queue.sh queues/q1.txt
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
C="--bench mmerw_ocr --tag q1 --concurrency 8 --agent plain"
run $C --degradation clean --policy none
run $C --degradation lowres --severity 2 --policy none
run $C --degradation lowres --severity 2 --policy global --tool sr_swinir
run $C --degradation motion_blur --severity 2 --policy none
run $C --degradation motion_blur --severity 2 --policy global --tool deblur_motion
run $C --degradation clean --policy global --tool deblur_motion        # false-alarm cost
run $C --degradation lowres --severity 2 --policy global --tool bicubic  # visual-token control (cheap)
# free the GPU; the next DeepEyes queue relaunches its own server
shell systemctl --user stop mai-vllm
