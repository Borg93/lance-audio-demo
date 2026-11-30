#!/usr/bin/env bash
# Kills the Nemotron test if the machine gets close to swapping (shared machine). Logs memory every 5 s.
LIMIT_KB=${LIMIT_KB:-10000000}
while sleep 5; do
  pid=$(pgrep -f "python scripts/asr_compare/nemotron_tes[t].py" | tail -1)
  [ -z "$pid" ] && { echo "$(date +%T) test gone, watchdog exits"; exit 0; }
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null)
  echo "$(date +%T) avail_GB=$((avail/1048576)) rss_GB=$((rss/1048576))"
  if [ "$avail" -lt "$LIMIT_KB" ]; then echo "$(date +%T) LOW MEMORY, killing $pid"; kill "$pid"; exit 1; fi
done
