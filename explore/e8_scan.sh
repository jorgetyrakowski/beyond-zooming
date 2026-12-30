#!/bin/bash
# E8: scan MME-RealWorld OCR, monitoring and driving images with the E6 yes/no probes.
#   bash scripts/launch.sh mai-e8 24G bash explore/e8_scan.sh
# Needs the monitoring and driving images in data/mmerw: download monitoring_images.tar.gz.part_aa and
# AutonomousDriving.tar.gz from the yifanzhang114/MME-RealWorld dataset and extract them there.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
[ -x .venv/bin/python ] && [ -z "${PYTHON:-}" ] && PY=$PWD/.venv/bin/python
[ -x .venv/bin/vllm ] && [ "$VLLM" = vllm ] && VLLM=$PWD/.venv/bin/vllm
export PYTHON="$PY" VLLM
log() { echo "[e8 $(date +%F_%T)] $*"; }
up() { curl -sf localhost:18900/v1/models > /dev/null; }
start_vllm() {
  bash scripts/serve.sh deepeyes >> logs/vllm_e8.log 2>&1 &
  VPID=$!
  for i in $(seq 1 120); do up && { log "vllm up"; return 0; }; sleep 10; done
  log "vllm did not start"; exit 1
}
scan() {  # resumes; restarts vLLM if it died
  for i in 1 2 3 4; do
    "$PY" explore/e8_scan.py --subtasks "$@" && up && return 0
    up || { log "vllm died (restart $i)"; wait $VPID 2> /dev/null; sleep 20; start_vllm; }
  done
}
start_vllm
scan "OCR with Complex Context" Monitoring Autonomous_Driving
kill $VPID; wait $VPID 2> /dev/null
log "done"
