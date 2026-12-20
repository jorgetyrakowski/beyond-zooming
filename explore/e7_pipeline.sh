#!/bin/bash
# E7 severity 2, unattended, after the first e7_precompute.py run (oracle + design A for V* and OCR 300).
# Alternates vLLM phases with GPU restoration phases. Every run resumes, so a rerun of this script fills gaps.
#   bash scripts/launch.sh mai-e7 24G bash explore/e7_pipeline.sh
# ONLY=sev3: skip severity 2, run V* severity 3 with the oracle and design A only.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
# a systemd unit does not inherit the caller's environment: fall back to the repo's venv
[ -x .venv/bin/python ] && [ -z "${PYTHON:-}" ] && PY=$PWD/.venv/bin/python
[ -x .venv/bin/vllm ] && [ "$VLLM" = vllm ] && VLLM=$PWD/.venv/bin/vllm
export PYTHON="$PY" VLLM
Q=results/e7/defer_queue.jsonl
CONDS="clean overexposure_ev2 defocus_blur2 haze_veil2 rain2 snow2 underwater2 lowlight2"
log() { echo "[pipeline $(date +%F_%T)] $*"; }
start_vllm() {
  bash scripts/serve.sh deepeyes >> logs/vllm_e7.log 2>&1 &
  VPID=$!
  for i in $(seq 1 120); do
    curl -sf localhost:18900/v1/models > /dev/null && { log "vllm up (pid $VPID)"; return 0; }
    sleep 10
  done
  log "vllm did not start"; exit 1
}
stop_vllm() {
  kill $VPID; wait $VPID 2> /dev/null
  for i in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 3000 ] && break; sleep 5
  done
  log "vllm stopped (GPU ${used} MiB)"
}
served() {  # run a vLLM step; if the server died during it, restart and resume (every step resumes)
  for i in 1 2 3 4; do
    "$@"
    curl -sf localhost:18900/v1/models > /dev/null && return 0
    log "vllm died during: $* (restart $i)"; wait $VPID 2> /dev/null; sleep 20; start_vllm
  done
}
pre() { RESTORE_DEVICE=cuda "$PY" explore/e7_precompute.py "$@"; }
qlen() { [ -f $Q ] && wc -l < $Q || echo 0; }
runs() {
  STEP=runs BENCH=vstar bash explore/e7_run.sh
  STEP=runs BENCH=mmerw_ocr IDS=results/e7/mmerw_ocr300_ids.txt bash explore/e7_run.sh
  [ -f results/e7/decisions_mmerw_ocr.full ] && STEP=runs BENCH=mmerw_ocr bash explore/e7_run.sh
}

if [ "${ONLY:-}" != sev3 ]; then
log "phase 1: V* and OCR 300, then yes/no probes for all 1000 OCR questions"
start_vllm
served runs
served "$PY" explore/e6_probe.py --bench mmerw_ocr --n 1000 --ids results/e7/mmerw_ocr700_ids.txt --conds $CONDS \
  --formats yn --tag e7 --concurrency 8
stop_vllm

log "phase 2: design A decisions for the other 700 (thresholds from the E6 clean images), restorations"
"$PY" explore/e7_decide.py --probes results/e7/mmerw_ocr__probe__deepeyes.jsonl \
  --calib results/e6/mmerw_ocr__probe__deepeyes.jsonl --merge results/e7/decisions_mmerw_ocr.json \
  && touch results/e7/decisions_mmerw_ocr.full
pre --oracle mmerw_ocr --decisions results/e7/decisions_mmerw_ocr.json --bench mmerw_ocr --queue $Q

log "phase 3: OCR 700 and B2 reruns"
start_vllm
served runs
stop_vllm

for round in 1 2 3; do
  n=$(qlen)
  pre --queue $Q
  log "B2 round $round: queue $n lines"
  start_vllm
  served runs
  stop_vllm
  [ "$(qlen)" -eq "$n" ] && break
done
fi

log "severity 3: V* oracle and design A"
pre --oracle vstar --decisions results/e7/decisions_vstar.json --bench vstar --severity 3
start_vllm
served env STEP=oracle_a SEV=3 BENCH=vstar bash explore/e7_run.sh
stop_vllm
log "done"
