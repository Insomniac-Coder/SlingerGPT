#!/bin/bash
# 27 Nov (owner: "before you start the workflow I need you to do one with engram 9.8%, rate 0.11 + weight decay"):
# after the two rate 0.011 + weight decay runs (train_lr1wd.sh, ends with TRAINING DONE): a CPU check of the new plan,
# then wait for mains, train (seed 1), old scores (evals.py), new tests (evals2.py), refresh the results site.
cd /d/Code_secondary/llm-demo
T=research/492m/test50m
r=sink512_engram_share98_lr10wd
mains() { powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n'; }
gate() {
  until ! tasklist | grep -qi python; do sleep 5; done
  if [ -e research/nls/STOP ]; then echo "STOP file found, not starting $1"; exit 3; fi
  if [ "$(mains)" != "Online" ]; then echo "On battery: waiting for mains before $1 ($(date +%H:%M:%S))"; until [ "$(mains)" = "Online" ]; do sleep 30; done; fi
}
until grep -q "^TRAINING DONE\|^STOPPING" work/scratch/newtests.log; do sleep 20; done
if grep -q "^STOPPING" work/scratch/newtests.log; then echo "STOPPING: an earlier step stopped, not training $r"; exit 4; fi
gate "CPU check $r"
echo "CPU check $r start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 timeout 900 python -P work/scratch/tools/check_share98_lr10wd_cpu.py 2>&1 | grep -v -i "warn\|Redirects"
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
echo "LR10WD DONE $(date +%H:%M:%S)"
