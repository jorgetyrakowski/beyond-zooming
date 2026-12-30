#!/bin/bash
# Run a queue file: every non-comment line is `python run.py <line>`; lines starting with `!` are
# shell commands (e.g. a GPU window). Robust to the vLLM server dying (relaunches unit mai-vllm).
# run.py resumes from its jsonl, so re-running a queue only does the missing samples.
# Usage (through launch.sh so it has its own cgroup):
#   bash scripts/launch.sh mai-queue 7G bash scripts/queue.sh queues/<file>.txt
# SERVE_MODEL=qwen serves Qwen2.5-VL-7B-Instruct instead of DeepEyes (scripts/serve.sh names):
#   bash scripts/launch.sh mai-queue 7G SERVE_MODEL=qwen bash scripts/queue.sh queues/<file>.txt
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
Q=$1
PORT=${PORT:-18900}
SERVE_MODEL=${SERVE_MODEL:-deepeyes}
server_ok() { curl -s -m 10 localhost:$PORT/v1/models | grep -q "\"id\":\"$SERVE_MODEL\""; }
ensure_server() {
  server_ok && return 0
  echo "[queue] $(date +%T) server down -> relaunching"
  systemctl --user stop mai-vllm 2>/dev/null; sleep 5
  bash scripts/launch.sh mai-vllm 11G bash scripts/serve.sh $SERVE_MODEL $PORT
  for i in $(seq 1 120); do server_ok && { echo "[queue] $(date +%T) server up"; return 0; }; sleep 5; done
  echo "[queue] server failed to come up"; return 1
}
grep -vE '^\s*(#|$)' "$Q" | while read -r line; do
  if [[ "$line" == !* ]]; then
    echo "[queue] $(date +%T) SHELL ${line:1}"
    bash -c "${line:1}" < /dev/null; echo "[queue] $(date +%T) END rc=$? SHELL"
    continue
  fi
  for attempt in 1 2 3; do
    ensure_server || exit 1
    echo "[queue] $(date +%T) START $line (attempt $attempt)"
    "$PY" run.py $line < /dev/null 2>&1 | grep --line-buffered -v -i warn
    rc=${PIPESTATUS[0]}
    echo "[queue] $(date +%T) END rc=$rc $line"
    [ $rc -eq 0 ] && break
    sleep 30
  done
done
echo "[queue] QUEUE_DONE $(date)"
