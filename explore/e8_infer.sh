#!/bin/bash
# E8 inference on the real images that design A flags (after explore/e8_scan.sh): none and design A, same questions.
#   bash scripts/launch.sh mai-e8i 24G bash explore/e8_infer.sh
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
[ -x .venv/bin/python ] && [ -z "${PYTHON:-}" ] && PY=$PWD/.venv/bin/python
[ -x .venv/bin/vllm ] && [ "$VLLM" = vllm ] && VLLM=$PWD/.venv/bin/vllm
export PYTHON="$PY" VLLM
log() { echo "[e8i $(date +%F_%T)] $*"; }
up() { curl -sf localhost:18900/v1/models > /dev/null; }
start_vllm() {
  bash scripts/serve.sh deepeyes >> logs/vllm_e8i.log 2>&1 &
  VPID=$!
  for i in $(seq 1 120); do up && { log "vllm up"; return 0; }; sleep 10; done
  log "vllm did not start"; exit 1
}
served() {  # resumes; restarts vLLM if it died
  for i in 1 2 3 4; do "$@" && up && return 0; up || { wait $VPID 2> /dev/null; sleep 20; start_vllm; }; done
}
while systemctl --user is-active -q mai-e8; do sleep 60; done
"$PY" explore/e8_count.py --write
RESTORE_DEVICE=cuda "$PY" explore/e7_precompute.py --decisions results/e8/decisions_mmerw_all.json --bench mmerw_all
start_vllm
C="--bench mmerw_all --ids results/e8/ids.txt --tag e8 --concurrency 8"
served "$PY" run.py $C --policy none
served "$PY" run.py $C --policy probe_global --decisions results/e8/decisions_mmerw_all.json
kill $VPID; wait $VPID 2> /dev/null
log "done"
