#!/bin/bash
# E6R: download the next types' zips while the queue works on the current one, keeping at most one zip on disk
# (a zip is deleted by `e6r_data.sh get` once extracted).   bash scripts/e6r_prefetch.sh lowlight rain haze_veil
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
declare -A ID=([defocus_blur]=1UYyNLqDOGVDRsvhh3XGmGDcaaMVOdJlV [haze_veil]=1Ccz5f9KlGNXkCJZYGtBguiByiKJqeA_A
               [lowlight]=1mOc9LqnwVnDv1sFB5PPcOv3I8LQyhawa [rain]=1kVT9jKcUzkGj47aCy1ewW9HZ7dGP_nFW)
Z=data/e6_zips; mkdir -p $Z
for t in "$@"; do
  while compgen -G "$Z/e6_*.zip" > /dev/null; do sleep 60; done   # wait until the previous zip is consumed
  # already extracted, or the queue is downloading it itself: nothing to prefetch
  { [ -d "data/e6_degraded/mmerw_ocr/${t}2" ] || compgen -G "$Z/e6_$t.zip*.part" > /dev/null; } && continue
  touch "$Z/.fetching_$t"   # e6r_data.sh get waits while this flag exists
  # Drive refuses big shared files for hours after many downloads ("Too many users ..."): retry every 20 min
  for attempt in $(seq 1 ${RETRIES:-72}); do
    echo "[prefetch] $(date +%T) $t attempt $attempt"
    "$(dirname "$FOUNDIR_PY")/gdown" -q -c "${ID[$t]}" -O "$Z/e6_$t.zip" && [ -f "$Z/e6_$t.zip" ] && break
    sleep 1200
  done
  rm -f "$Z/.fetching_$t"
  echo "[prefetch] $(date +%T) $t $([ -f "$Z/e6_$t.zip" ] && echo done || echo FAILED)"
done
