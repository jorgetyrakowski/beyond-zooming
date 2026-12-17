#!/bin/bash
# E6: detection probes (F1 + F2) and harm runs for the new degradation types.
#   STEP=probe MODEL_TAG=deepeyes bash explore/e6_run.sh   (needs `bash scripts/serve.sh deepeyes`)
#   STEP=probe MODEL_TAG=qwen     bash explore/e6_run.sh   (needs `bash scripts/serve.sh qwen`)
#   STEP=harm  bash explore/e6_run.sh                       (DeepEyes episodes, severity 2, both benchmarks)
#   STEP=harm13 bash explore/e6_run.sh                      (DeepEyes episodes, severity 1 and 3, V* only)
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
NEW="overexposure_ev defocus_blur haze_veil rain snow underwater lowlight"
CONDS="clean"
for d in $NEW; do for s in 1 2 3; do CONDS="$CONDS $d$s"; done; done
CONDS="$CONDS gauss_blur2 motion_blur2 lowres2 noise2 jpeg2"
case "$STEP" in
  probe)
    "$PY" explore/e6_probe.py --bench vstar --conds $CONDS --tag e6 --concurrency ${CONC:-12}
    "$PY" explore/e6_probe.py --bench mmerw_ocr --n 300 --conds $CONDS --tag e6 --concurrency ${CONC:-12} ;;
  harm)
    for b in vstar mmerw_ocr; do
      run --bench $b --policy none --tag e6h --concurrency 16
      for d in $NEW; do run --bench $b --degradation $d --severity 2 --policy none --tag e6h --concurrency 16; done
    done ;;
  harm13)
    for d in $NEW; do for s in 1 3; do
      run --bench vstar --degradation $d --severity $s --policy none --tag e6h --concurrency 16
    done; done ;;
esac
