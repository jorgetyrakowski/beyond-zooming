#!/bin/bash
# R3 / D2: follow-ups after R and D (MME-RealWorld OCR, n=1000).
#   r3: camera-like low resolution, the realistic version of what worked in R:
#       x4 + bicubic x2 (original size unknown), and severity 1 (x2) with and without whole-image bicubic.
#   d2: severity 3 of overexposure and haze, since severity 2 barely hurt (82.9 / 87.3 vs clean 88.7).
# Bicubic needs no GPU: the whole-image cache is filled on the CPU first, so vLLM keeps serving.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
shell 'source scripts/common.sh && RESTORE_DEVICE=cpu "$PY" scripts/precompute_global.py --job mmerw_ocr:lowres_real:2:bicubic_x2 --job mmerw_ocr:lowres_real:1:bicubic'
C="--bench mmerw_ocr --concurrency 6"
run $C --tag r3 --degradation lowres_real --severity 2 --policy global --tool bicubic_x2
run $C --tag r3 --degradation lowres_real --severity 1 --policy none
run $C --tag r3 --degradation lowres_real --severity 1 --policy global --tool bicubic
run $C --tag d2 --degradation overexposure --severity 3 --policy none
run $C --tag d2 --degradation haze --severity 3 --policy none
