#!/bin/bash
# E7, severity $SEV (default 2): a restorer per E6 type, triggered by the E6 yes/no probes (design A) or by DeepEyes's own
# typed tool call (B1: restores the boxed region, B2: swaps in the restored whole image). Baseline `none`: results/e6h.
#   1. RESTORE_DEVICE=cuda python explore/e7_precompute.py --oracle vstar mmerw_ocr --ids results/e7/mmerw_ocr300_ids.txt \
#        --decisions results/e7/decisions_vstar.json results/e7/decisions_mmerw_ocr.json --bench vstar mmerw_ocr
#   2. STEP=runs BENCH=vstar bash explore/e7_run.sh            (needs `bash scripts/serve.sh deepeyes`)
#      STEP=runs BENCH=mmerw_ocr IDS=results/e7/mmerw_ocr300_ids.txt bash explore/e7_run.sh
#      STEP=oracle_a SEV=3 BENCH=vstar bash explore/e7_run.sh     (oracle and design A only)
#   3. B2 episodes that need an uncached restoration are queued in results/e7/defer_queue.jsonl and not recorded:
#      precompute them (e7_precompute.py --queue ...), then STEP=b2 reruns only the missing ones. Repeat until none.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
TYPES="overexposure_ev defocus_blur haze_veil rain snow underwater lowlight"
declare -A TOOL=([overexposure_ev]=expo_cidnet_sice [defocus_blur]=deblur_defocus [haze_veil]=dehaze_deanet
                 [rain]=derain_restormer [snow]=desnow_onerestore [underwater]=underwater_cc [lowlight]=lowlight_cidnet_lol)
C="--bench $BENCH --tag e7 --concurrency 16 ${IDS:+--ids $IDS}"
cond() { [ "$1" = clean ] || echo "--degradation $1 --severity ${SEV:-2}"; }
case "$STEP" in
  runs)
    for d in $TYPES; do run $C $(cond $d) --policy global --tool ${TOOL[$d]}; done
    for d in clean $TYPES; do run $C $(cond $d) --policy probe_global --decisions results/e7/decisions_$BENCH.json; done
    for p in prompt_typed7 placebo7 prompt_typed7_global; do
      for d in clean $TYPES; do run $C $(cond $d) --policy $p; done
    done ;;
  oracle_a)
    for d in $TYPES; do run $C $(cond $d) --policy global --tool ${TOOL[$d]}; done
    for d in $TYPES; do run $C $(cond $d) --policy probe_global --decisions results/e7/decisions_$BENCH.json; done ;;
  b2)
    for d in clean $TYPES; do run $C $(cond $d) --policy prompt_typed7_global; done ;;
esac
