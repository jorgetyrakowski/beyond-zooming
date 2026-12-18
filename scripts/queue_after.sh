#!/bin/bash
# Start a queue file once the running queue (unit mai-queue) has finished CLEANLY (its log ends with
# QUEUE_DONE); if it stopped for any other reason (a failed check stops it on purpose), do nothing.
#   bash scripts/launch.sh mai-chain 1G bash scripts/queue_after.sh queues/<next>.txt
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
while systemctl --user is-active -q mai-queue; do sleep 60; done
if tail -1 logs/mai-queue.log | grep -q QUEUE_DONE; then
  cp logs/mai-queue.log "logs/mai-queue.$(date +%m%d-%H%M).log"
  echo "[chain] $(date +%T) previous queue done -> starting $1"
  bash scripts/launch.sh mai-queue 7G bash scripts/queue.sh "$1"
else
  echo "[chain] $(date +%T) previous queue did not finish cleanly; not starting $1"; exit 1
fi
