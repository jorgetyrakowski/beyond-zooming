#!/bin/bash
# D: which new synthesizable degradations hurt text (MME-RealWorld OCR), and does a classical whole-image
# restorer bring it back? Noise, JPEG and low light barely hurt OCR in E1, so the harm is measured first.
#   overexposure (exposure gain + clipping) -> expogamma (two-sided gamma to mean 0.45)
#   haze (atmospheric scattering, transmission gradient) -> dehaze_dcp (dark channel prior + guided filter)
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
shell bash scripts/gpu_window.sh scripts/precompute_global.py \
  --job mmerw_ocr:overexposure:2:expogamma --job mmerw_ocr:haze:2:dehaze_dcp
C="--bench mmerw_ocr --tag d1 --concurrency 6"
run $C --degradation overexposure --severity 2 --policy none
run $C --degradation haze --severity 2 --policy none
run $C --degradation overexposure --severity 2 --policy global --tool expogamma
run $C --degradation haze --severity 2 --policy global --tool dehaze_dcp
