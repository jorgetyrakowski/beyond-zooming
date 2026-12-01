#!/bin/bash
# Launch a long job in its OWN systemd user unit (own cgroup), so systemd-oomd never kills the
# terminal/tmux session together with it. Usage: bash scripts/launch.sh <unit-name> <MemoryMax> <cmd...>
# Output goes to logs/<unit-name>.log. Commands run from the repo root.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
UNIT=$1; MEM=$2; shift 2
mkdir -p "$ROOT/logs"
systemctl --user reset-failed $UNIT 2>/dev/null
exec systemd-run --user --unit=$UNIT --collect -p MemoryMax=$MEM -p OOMPolicy=continue -p MemorySwapMax=1G \
  -E MALLOC_ARENA_MAX=2 -E PYTHONUNBUFFERED=1 --working-directory="$ROOT" \
  bash -c "$* > '$ROOT/logs/$UNIT.log' 2>&1"
