#!/bin/bash
# E2: does restoring the ZOOMED CROP help? Forced crop restoration vs token-count control (bicubic)
# vs restoring the WHOLE image before the episode ("global", resized back to the original size).
# Results: results/e2/*.jsonl ; grounding analysis: python explore/e2_grounding_iou.py results/e1 results/e2
# Global restorations are precomputed on GPU (vLLM stopped) by scripts/precompute_global.py.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
shell bash scripts/gpu_window.sh scripts/precompute_global.py
# low resolution x2/x4/x8: bicubic control, Real-ESRGAN, Real-ESRNet on the crop; global bicubic / ESRGAN
for s in 1 2 3; do
  for t in bicubic sr_esrgan sr_esrnet; do run --bench vstar --degradation lowres --severity $s --policy forced --tool $t --tag e2 --concurrency 6; done
  for t in sr_esrgan bicubic; do run --bench vstar --degradation lowres --severity $s --policy global --tool $t --tag e2 --concurrency 6; done
done
# other degradations at sev 2: matched restorer (oracle) / generalist / bicubic on the crop; global matched
for d in $DEGS; do
  run --bench vstar --degradation $d --severity 2 --policy oracle --tag e2 --concurrency 6
  run --bench vstar --degradation $d --severity 2 --policy forced --tool sr_esrgan --tag e2 --concurrency 6
  run --bench vstar --degradation $d --severity 2 --policy forced --tool bicubic --tag e2 --concurrency 6
  run --bench vstar --degradation $d --severity 2 --policy global --tool oracle --tag e2 --concurrency 6
done
# exact-match deblurring for Gaussian blur (the family tool is the motion-deblur model)
run --bench vstar --degradation gauss_blur --severity 2 --policy global --tool deblur_defocus --tag e2 --concurrency 6
# MME-RealWorld OCR low resolution (crop SR only at x4: CPU restoration of 1000 crops takes ~3 h per run,
# and E2b already shows crop restoration has no headroom)
for t in bicubic sr_esrgan; do run --bench mmerw_ocr --degradation lowres --severity 2 --policy forced --tool $t --tag e2 --concurrency 6; done
for s in 2 3; do run --bench mmerw_ocr --degradation lowres --severity $s --policy global --tool sr_esrgan --tag e2 --concurrency 6; done
# control: GAN super-resolution may hallucinate text strokes; bicubic adds the same visual tokens without inventing detail
for s in 2 3; do run --bench mmerw_ocr --degradation lowres --severity $s --policy global --tool bicubic --tag e2 --concurrency 6; done
