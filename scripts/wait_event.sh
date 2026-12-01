#!/bin/bash
# Block until: the queue has finished >= N more runs, or something needs attention.
# Usage: bash scripts/wait_event.sh <n_more_runs>
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
LOG=logs/mai-queue.log
N=${1:-5}
start_end=$(grep -c "END rc=" $LOG)
start_err=$(grep -cE "rc=[1-9]|server down|infra error|Traceback" $LOG)
last_size=$(stat -c %s $LOG); last_change=$(date +%s)
while true; do
  sleep 30
  ends=$(grep -c "END rc=" $LOG); errs=$(grep -cE "rc=[1-9]|server down|infra error|Traceback" $LOG)
  size=$(stat -c %s $LOG); now=$(date +%s)
  [ "$size" != "$last_size" ] && { last_size=$size; last_change=$now; }
  if grep -q QUEUE_DONE $LOG; then echo "EVENT: queue done"; break; fi
  if [ $errs -gt $start_err ]; then echo "EVENT: error/attention"; break; fi
  if [ $((ends - start_end)) -ge $N ]; then echo "EVENT: $((ends - start_end)) runs finished"; break; fi
  if [ $((now - last_change)) -gt ${STALL_SEC:-5400} ]; then echo "EVENT: stalled $((${STALL_SEC:-5400} / 60)) min"; break; fi
  if ! systemctl --user is-active -q mai-queue; then echo "EVENT: queue unit not active"; break; fi
done
grep -E "\[result\]|rc=[1-9]|server|infra|Traceback" $LOG | tail -12
tail -1 logs/mai-memwatch.log
