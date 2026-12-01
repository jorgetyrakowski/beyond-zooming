#!/bin/bash
# Log RAM / memory pressure every 30 s (diagnostics for systemd-oomd).
while true; do
  echo "$(date +%T) $(free -m | awk '/Mem/{print "used="$3"M avail="$7"M"}') $(free -m | awk '/Swap/{print "swap="$3"M"}') psi_some=$(awk '/some/{print $2}' /proc/pressure/memory) vllm=$(systemctl --user show mai-vllm -p MemoryCurrent --value 2>/dev/null) queue=$(systemctl --user show mai-queue -p MemoryCurrent --value 2>/dev/null)"
  sleep 30
done
