#!/bin/bash
# E6R: the model decides (5 yes/no queries: lowlight, blur, haze, rain + one generic; p(yes) from logprobs)
# whether to restore the whole image with the all-in-one FoundIR generalist, then the unchanged DeepEyes episode.
# Images: the teammate's E6 degraded sets (Drive zips, one per type); MME-RealWorld OCR severity 2 and V*
# severities 2 and 3. Policies (any4 / gen / never / always / oracle) are composed from full runs in
# explore/e6r_analyze.py. One block per type, so each zip is downloaded, used and deleted in turn:
#   PRINT=1 TYPE=defocus_blur bash explore/e6r.sh > queues/e6r_defocus_blur.txt
#   PRINT=1 TYPE=clean bash explore/e6r.sh > queues/e6r_clean.txt   (clean false alarms; needs no download)
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
SETS=${SETS:-"mmerw_ocr:2 vstar:2 vstar:3"}   # e.g. SETS="vstar:3" for a single set
# DATA=regen: regenerate the images locally with the teammate's degrade.py (scripts/e6r_regen.py) instead of
# downloading the zip (Drive quota); the stage-1 p(yes) is then checked against the teammate's E6 probe.
DATA=${DATA:-zip}
# IDS=<file>: restrict the runs and FoundIR to these sample ids (e.g. results/e6r/ocr300.txt, the teammate's E6
# 300-question OCR subset); file names get +ids-<name>
I=${IDS:+--ids_file $IDS}
# concurrency: the 5 decision queries of an image share its prefix-cached tokens, but the KV cache holds only
# ~48k tokens (~3 large OCR images): at 6 images in flight the cached image is evicted (45% hit rate, 14 s/image);
# at 2 it is reused (81%, 2.5 s/image). Episodes: 3 and 6 are equally fast (10 s/episode on OCR), 2 is slower.
C="--tag e6r --concurrency 4"
CD="--tag e6r --concurrency 2"
T=${TYPE:?set TYPE=defocus_blur|lowlight|rain|haze_veil|clean}
if [ "$T" = clean ]; then
  # stage-1 decisions on clean images; FoundIR only on the ones either rule flags (false alarms); clean
  # never-restore answers are reused (results/e1 mmerw_ocr clean none, results/e0 vstar clean none)
  for b in mmerw_ocr vstar; do run $CD --bench $b --policy decide --decide_prompt e6any4; done
  shell "$PY" explore/e6r_flagged.py
  shell bash scripts/gpu_window.sh --foundir scripts/foundir_restore.py --src_dir data/e6_degraded/clean0 \
    --dst_dir data/cache/global/foundir/clean0
  for b in mmerw_ocr vstar; do
    run $C --bench $b --policy global --tool foundir --ids_file results/e6r/flagged_clean_$b.txt
  done
  exit 0
fi
R="--image_root data/e6_degraded --degradation $T"
# if the images cannot be had, stop the queue: the runs below would only log missing-image errors
if [ "$DATA" = regen ]; then
  shell "$PY" scripts/e6r_regen.py --type $T --sets $SETS "&&" "$PY" explore/e6r_check_data.py --type $T --sets $SETS \
    "||" systemctl --user stop mai-queue
else
  shell bash scripts/e6r_data.sh get $T "||" systemctl --user stop mai-queue
fi
# 1) stage-1 decisions (one record has both rules)   2) never restore
for bs in $SETS; do run $CD $R --bench ${bs%:*} --severity ${bs#*:} --policy decide --decide_prompt e6any4 $I; done
[ "$DATA" = regen ] && shell "$PY" explore/e6r_check_probe.py --type $T --sets $SETS "||" systemctl --user stop mai-queue
for bs in $SETS; do run $C $R --bench ${bs%:*} --severity ${bs#*:} --policy none $I; done
# 3) GPU window: FoundIR on every degraded image   4) always restore
for bs in $SETS; do
  shell bash scripts/gpu_window.sh --foundir scripts/foundir_restore.py --src_dir data/e6_degraded/${bs%:*}/$T${bs#*:} \
    --dst_dir data/cache/global/foundir/$T${bs#*:} $I
done
for bs in $SETS; do run $C $R --bench ${bs%:*} --severity ${bs#*:} --policy global --tool foundir $I; done
# 5) delete the images and the FoundIR outputs once every run above is complete
shell "$PY" explore/e6r_check_runs.py --type $T --sets $SETS $I "&&" bash scripts/e6r_data.sh rm $T
