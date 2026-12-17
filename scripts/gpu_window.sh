#!/bin/bash
# Stop our vLLM unit (mai-vllm only), run a GPU job with the restorers on CUDA, and leave the
# restart to queue.sh's ensure_server. Usage (as a queue line):
#   !bash scripts/gpu_window.sh scripts/precompute_global.py --mixed
#   !bash scripts/gpu_window.sh --foundir scripts/foundir_restore.py --src_dir ... --dst_dir ...  (FOUNDIR_PY env)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
systemctl --user stop mai-vllm
for i in $(seq 1 60); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 3000 ] && break; sleep 5
done
echo "[gpu_window] GPU used=${used}MiB, running $*"
if [ "$1" = "--foundir" ]; then shift; exec "$FOUNDIR_PY" "$@"; fi
RESTORE_DEVICE=cuda "$PY" "$@"
