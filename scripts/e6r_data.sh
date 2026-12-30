#!/bin/bash
# E6R data: the teammate's E6 degraded images (explore/e6_export.py on the e6 branch), shared as one zip per
# type on Google Drive. Download one type, extract only what E6R uses, delete the zip; remove it all afterwards.
#   bash scripts/e6r_data.sh get defocus_blur     # -> data/e6_degraded/{mmerw_ocr/<t>2, vstar/<t>2, vstar/<t>3}
#   bash scripts/e6r_data.sh rm  defocus_blur     # deletes those images and their FoundIR outputs
# Needs gdown (FOUNDIR_PY env). Disk: the zip (12-25 GB) exists only until extraction ends.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set -euo pipefail
declare -A ID=([defocus_blur]=1UYyNLqDOGVDRsvhh3XGmGDcaaMVOdJlV [haze_veil]=1Ccz5f9KlGNXkCJZYGtBguiByiKJqeA_A
               [lowlight]=1mOc9LqnwVnDv1sFB5PPcOv3I8LQyhawa [rain]=1kVT9jKcUzkGj47aCy1ewW9HZ7dGP_nFW)
SETS="mmerw_ocr:2 vstar:2 vstar:3"
cmd=$1; t=$2
[ -n "${ID[$t]:-}" ] || { echo "unknown type $t"; exit 2; }
ZIPDIR=data/e6_zips; OUT=data/e6_degraded
case "$cmd" in
  get)
    mkdir -p "$ZIPDIR" "$OUT"
    zip="$ZIPDIR/e6_$t.zip"
    if [ ! -f "$zip" ] && "$PY" explore/e6r_check_data.py --type "$t" > /dev/null 2>&1; then
      echo "[e6r_data] $t already extracted and complete"; exit 0
    fi
    # a prefetch (scripts/e6r_prefetch.sh) may still be downloading this zip: wait for it instead of racing it
    while compgen -G "$zip*.part" > /dev/null || [ -f "$ZIPDIR/.fetching_$t" ]; do sleep 30; done
    [ -f "$zip" ] || "$(dirname "$FOUNDIR_PY")/gdown" -c "${ID[$t]}" -O "$zip"
    # the archive's top folder is not known in advance: find the <bench>/<t><sev>/ prefix from the listing
    unzip -Z1 "$zip" > "$ZIPDIR/$t.list"
    tmpx="$ZIPDIR/x_$t"; rm -rf "$tmpx"; mkdir -p "$tmpx"
    for bs in $SETS; do
      b=${bs%:*}; s=${bs#*:}
      pre=$(grep -m1 -E "(^|/)$b/$t$s/[^/]+\.png$" "$ZIPDIR/$t.list" | sed -E "s#($b/$t$s/)[^/]+\$#\1#")
      [ -n "$pre" ] || { echo "no $b/$t$s in the zip"; exit 3; }
      unzip -q -o "$zip" "$pre*" -d "$tmpx"
      mkdir -p "$OUT/$b"; rm -rf "$OUT/$b/$t$s"; mv "$tmpx/$pre" "$OUT/$b/$t$s"
      man=$(grep -m1 -E "(^|/)$b/manifest\.jsonl$" "$ZIPDIR/$t.list" || true)
      [ -z "$man" ] || [ -f "$OUT/$b/manifest.jsonl" ] || { unzip -q -o "$zip" "$man" -d "$tmpx"; mv "$tmpx/$man" "$OUT/$b/manifest.jsonl"; }
    done
    rm -rf "$tmpx" "$zip" "$ZIPDIR/$t.list"
    "$PY" explore/e6r_check_data.py --type "$t" ;;
  rm)
    for bs in $SETS; do b=${bs%:*}; s=${bs#*:}; rm -rf "$OUT/$b/$t$s" "data/cache/global/foundir/$t$s"; done
    du -sh data/e6_degraded data/cache/global/foundir 2>/dev/null || true; df -h . | tail -1 ;;
  *) echo "usage: $0 get|rm <type>"; exit 2 ;;
esac
