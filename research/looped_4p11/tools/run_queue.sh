#!/bin/bash
# Overnight runner (27 Nov, owner: "run all the tasks ... on your own"): for each plan given (research/492m/test50m/
# run_<PLAN>.json), one at a time: a CPU check, wait for mains, train, old scores (evals.py), new tests (evals2.py),
# refresh the results site. Writes "QUEUE DONE <tag>" at the end, "QUEUE STOPPING <tag>" if something fails.
#   bash work/scratch/run_queue.sh TAG PLAN [PLAN ...]
cd /d/Code_secondary/llm-demo
T=research/492m/test50m
tag=$1; shift
mains() { powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n'; }
gate() {
  until ! tasklist | grep -qi python; do sleep 5; done
  if [ -e research/nls/STOP ]; then echo "QUEUE STOPPING $tag: STOP file found, not starting $1"; exit 3; fi
  if [ "$(mains)" != "Online" ]; then echo "On battery: waiting for mains before $1 ($(date +%H:%M:%S))"; until [ "$(mains)" = "Online" ]; do sleep 30; done; fi
}
gate "CPU check"
echo "CPU check $tag start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 timeout 1800 python -P work/scratch/tools/check_plan_cpu.py "$@" 2>&1 | grep -v -i "warn\|Redirects\|node.target\|layer_norm.cpp"
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "QUEUE STOPPING $tag: CPU check failed"; exit 5; fi
# 28 Nov (workflow 4): plans on the new fact text get the leak check on the very text each would train on
new=""; for r in "$@"; do grep -q '"facts2"' $T/run_$r.json && new="$new $r"; done
if [ -n "$new" ]; then
  EVAL_CPU=1 PYTHONIOENCODING=utf-8 timeout 3600 python -P $T/evals3.py --check $new > $T/evals3_check_$tag.log 2>&1
  if [ $? -ne 0 ]; then echo "QUEUE STOPPING $tag: leak check failed"; tail -8 $T/evals3_check_$tag.log; exit 6; fi
fi
for r in "$@"; do
  gate "training $r"
  echo "run_$r training start $(date +%H:%M:%S)"
  PYTHONIOENCODING=utf-8 python -P research/nls/nls_lab.py queue $T/run_$r.json > $T/run_${r}_queue.log 2>&1
  rc=$?
  echo "run_$r training exit $rc at $(date +%H:%M:%S)"
  if [ $rc -ne 0 ]; then echo "QUEUE STOPPING $tag: training failed ($r)"; tail -5 $T/run_${r}_queue.log; exit 1; fi
  # 28 Nov (owner): the old scores (evals.py: the old far-back quiz, near/far loss) are no longer run; they are not shown
  if grep -q '"facts2"' $T/run_$r.json; then tests=evals3; else tests=evals2; fi   # 28 Nov: new fact text -> evals3
  gate "$tests $r"
  PYTHONIOENCODING=utf-8 timeout 3600 python -P work/scratch/${tests}_capped.py t50_$r > $T/${tests}_t50_$r.log 2>&1
  rc=$?
  echo "new tests t50_$r exit $rc at $(date +%H:%M:%S) ($tests)"
  if [ $rc -ne 0 ]; then echo "QUEUE STOPPING $tag: $tests failed ($r)"; tail -5 $T/${tests}_t50_$r.log; exit 2; fi
  node dashboard/update.js
done
echo "QUEUE DONE $tag $(date +%H:%M:%S)"
