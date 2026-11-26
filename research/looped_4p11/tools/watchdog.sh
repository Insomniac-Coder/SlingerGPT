#!/bin/bash
# Safety watchdog for laptop GPU runs: kills every python.exe at 95 C, under 4 GB free memory, or under 10 GB free on C:.
# Run it in the background for the whole of a run; it never exits on its own. Log: work/scratch/watchdog.log
log=/d/Code_secondary/llm-demo/work/scratch/watchdog.log
echo "watchdog started $(date '+%F %T')" >> "$log"
while true; do
  raw=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r'); t=${raw%%.*}
  free_mb=$(( $(awk '/MemFree/ {print $2}' /proc/meminfo) / 1024 ))
  cfree_gb=$(df -BG /c | awk 'NR==2 {gsub("G","",$4); print $4}')
  if { [ -n "$t" ] && [ "$t" -ge 95 ]; } || [ "$free_mb" -lt 4096 ] || [ "$cfree_gb" -lt 10 ]; then
    echo "EMERGENCY $(date '+%F %T'): GPU ${raw} C, system free ${free_mb} MB, C: free ${cfree_gb} GB - killed python" >> "$log"
    taskkill //F //IM python.exe >/dev/null 2>&1; sleep 30
  fi
  sleep 5
done
