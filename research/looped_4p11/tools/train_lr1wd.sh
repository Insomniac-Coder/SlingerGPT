#!/bin/bash
# 27 Nov (owner: "Yes, train both"): after the new tests on the saved models (newtests_top.sh, which ends with the CPU
# check of these two plans), train 512 + sink + Engram every loop, Engram 9.8%, rate 0.011 + weight decay, seeds 1 and 2,
# one at a time: wait for mains, train, old scores (evals.py), new tests (evals2.py), refresh the results site.
cd /d/Code_secondary/llm-demo
T=research/492m/test50m
mains() { powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n'; }
gate() {
  until ! tasklist | grep -qi python; do sleep 5; done
  if [ -e research/nls/STOP ]; then echo "STOP file found, not starting $1"; exit 3; fi
  if [ "$(mains)" != "Online" ]; then echo "On battery: waiting for mains before $1 ($(date +%H:%M:%S))"; until [ "$(mains)" = "Online" ]; do sleep 30; done; fi
}
until grep -q "^ALL DONE\|^STOPPING" work/scratch/newtests.log; do sleep 20; done
if grep -q "^STOPPING" work/scratch/newtests.log; then echo "STOPPING: the scoring of the saved models stopped, not training"; exit 4; fi
if ! grep -q "sink512_engram_share98_lr1wd_s2: differs from number 2 only in .*OK" work/scratch/newtests.log; then echo "STOPPING: the CPU check of the new plans did not pass"; exit 5; fi
for r in sink512_engram_share98_lr1wd sink512_engram_share98_lr1wd_s2; do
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
done
echo "TRAINING DONE $(date +%H:%M:%S)"
