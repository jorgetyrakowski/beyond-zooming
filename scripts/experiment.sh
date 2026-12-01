#!/bin/bash
# Helpers for explore/*.sh. Each experiment script is a list of `run <run.py args>` lines.
#   bash explore/e1_degradation_baseline.sh            -> runs them one after another (needs a server)
#   PRINT=1 bash explore/e1_degradation_baseline.sh > queues/e1.txt
#   bash scripts/launch.sh mai-queue 7G bash scripts/queue.sh queues/e1.txt   -> robust unattended run
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run()   { if [ -n "$PRINT" ]; then echo "$*"; else "$PY" run.py "$@"; fi; }
shell() { if [ -n "$PRINT" ]; then echo "!$*"; else bash -c "$*"; fi; }
DEGS="gauss_blur motion_blur noise lowlight jpeg"   # all but lowres
