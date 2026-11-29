#!/bin/bash
# 27 Nov (owner): Engram 9.8%, loop-matched: a reader per loop, and the whole Engram learning like the loops
# (rate 0.022, decay 0.075; loops 2-4 on their own schedules); "allow the size to go up a bit". Seed 1.
# CPU check, wait for mains, train, old scores (evals.py), new tests (evals2.py), refresh the results site.
cd /d/Code_secondary/llm-demo
T=research/492m/test50m
r=sink512_engram_share98_loopmatched
mains() { powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n'; }
gate() {
  until ! tasklist | grep -qi python; do sleep 5; done
  if [ -e research/nls/STOP ]; then echo "STOP file found, not starting $1"; exit 3; fi
  if [ "$(mains)" != "Online" ]; then echo "On battery: waiting for mains before $1 ($(date +%H:%M:%S))"; until [ "$(mains)" = "Online" ]; do sleep 30; done; fi
}
gate "CPU check $r"
echo "CPU check $r start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 timeout 1200 python -P work/scratch/tools/check_loopmatched_cpu.py 2>&1 | grep -v -i "warn\|Redirects\|node.target\|layer_norm.cpp"
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "STOPPING: CPU check failed ($r)"; exit 5; fi
gate "training $r"
echo "run_$r training start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 python -P research/nls/nls_lab.py queue $T/run_$r.json > $T/run_${r}_queue.log 2>&1
rc=$?
echo "run_$r training exit $rc at $(date +%H:%M:%S)"
if [ $rc -ne 0 ]; then echo "STOPPING: training failed ($r)"; tail -5 $T/run_${r}_queue.log; exit 1; fi
gate "old scores $r"
PYTHONIOENCODING=utf-8 timeout 900 python -P work/scratch/evals_capped.py t50_$r > $T/evals_t50_$r.log 2>&1
rc=$?
echo "t50_$r old scores exit $rc at $(date +%H:%M:%S)"
if [ $rc -ne 0 ]; then echo "STOPPING: old scores failed ($r)"; tail -5 $T/evals_t50_$r.log; exit 2; fi
gate "new tests $r"
PYTHONIOENCODING=utf-8 timeout 3600 python -P work/scratch/evals2_capped.py t50_$r > $T/evals2_t50_$r.log 2>&1
rc=$?
echo "new tests t50_$r exit $rc at $(date +%H:%M:%S)"
if [ $rc -ne 0 ]; then echo "STOPPING: new tests failed ($r)"; tail -5 $T/evals2_t50_$r.log; exit 2; fi
node dashboard/update.js
echo "LOOPMATCHED DONE $(date +%H:%M:%S)"
