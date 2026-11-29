#!/bin/bash
# 26 Nov, night (owner: "try the other variants yourself"): after the Engram-rate run, tweaks 2 and 3 on 512 + sink +
# Engram every loop, one at a time: a CPU check of both, then for each: wait for mains, train, score.
cd /d/Code_secondary/llm-demo
T=research/492m/test50m
mains() { powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n'; }
until grep -qE "ALL DONE|STOPPING" work/scratch/sink512_lr1.log; do sleep 10; done
echo "Engram-rate run ended: $(grep -E 'ALL DONE|STOPPING' work/scratch/sink512_lr1.log | tail -1)"
until ! tasklist | grep -qi python; do sleep 5; done
if [ -e research/nls/STOP ]; then echo "STOP file found, not starting"; exit 3; fi
echo "CPU check start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 timeout 900 python -P work/scratch/tools/check_tweaks_cpu.py 2>&1 | grep -v -i "warn\|Redirects"
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "STOPPING: CPU check failed"; exit 5; fi
for r in sink512_engram_reads2 sink512_engram_share98; do
  until ! tasklist | grep -qi python; do sleep 5; done
  if [ -e research/nls/STOP ]; then echo "STOP file found, not starting $r"; exit 3; fi
  if [ "$(mains)" != "Online" ]; then echo "On battery: waiting for mains ($(date +%H:%M:%S))"; until [ "$(mains)" = "Online" ]; do sleep 30; done; fi
  echo "run_$r training start $(date +%H:%M:%S)"
  PYTHONIOENCODING=utf-8 python -P research/nls/nls_lab.py queue $T/run_$r.json > $T/run_${r}_queue.log 2>&1
  rc=$?
  echo "run_$r training exit $rc at $(date +%H:%M:%S)"
  if [ $rc -ne 0 ]; then echo "STOPPING: training failed ($r)"; tail -5 $T/run_${r}_queue.log; exit 1; fi
  until ! tasklist | grep -qi python; do sleep 5; done
  PYTHONIOENCODING=utf-8 timeout 900 python -P work/scratch/evals_capped.py t50_$r > $T/evals_t50_$r.log 2>&1
  rc=$?
  echo "t50_$r scoring exit $rc at $(date +%H:%M:%S)"
  if [ $rc -ne 0 ]; then echo "STOPPING: scoring failed ($r)"; tail -5 $T/evals_t50_$r.log; exit 2; fi
done
echo "ALL DONE $(date +%H:%M:%S)"
