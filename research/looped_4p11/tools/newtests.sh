#!/bin/bash
# 27 Nov (owner: "build new tests and rate all variants using this new test and also for the new learning rate test
# ... make the change to 512 + engram every loops and 9.8% share"). One Python program at a time, watchdog running:
#  1) the new tests (evals2.py) on every valid 50M model, Engram on and (where there is one) off;
#  2) a CPU check of the two new plans (no training: the owner has not asked for it).
cd /d/Code_secondary/llm-demo
T=research/492m/test50m
mains() { powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n'; }
gate() {   # $1: what is about to start
  until ! tasklist | grep -qi python; do sleep 5; done
  if [ -e research/nls/STOP ]; then echo "STOP file found, not starting $1"; exit 3; fi
  if [ "$(mains)" != "Online" ]; then echo "On battery: waiting for mains before $1 ($(date +%H:%M:%S))"; until [ "$(mains)" = "Online" ]; do sleep 30; done; fi
}
OLD="t50_A_dense t50_B_experts t50_G_exact t50_B2_new t50_C_local t50_C2_local512 t50_B2_s2 t50_C_s2 t50_C2_s2 t50_D_local_sink
t50_whole_engram_once t50_whole_engram_loops t50_sink_engram_once t50_sink_engram_loops t50_pico50 t50_sink512_engram_loops
t50_sink512_engram_lr1 t50_sink512_engram_reads2 t50_sink512_engram_share98 t50_sink512_engram_share98_lr10 t50_sink512_engram_kv2
t50_sink512_engram_share98_lr08 t50_sink512_engram_lr08 t50_sink512_engram_share118_lr10 t50_sink512_engram_share98_lr095
t50_sink512_engram_share118_lr095 t50_sink512_engram_share137_lr10 t50_sink512_engram_share118_lr10_s2 t50_sink512_engram_share98_lr10_s2"
for n in $OLD; do
  if grep -q "\"name\": \"${n}\"" $T/evals2.jsonl 2>/dev/null && [ -e $T/evals2_q/${n}.npz ]; then echo "$n: new tests already done"; continue; fi
  gate "new tests $n"
  echo "new tests $n start $(date +%H:%M:%S)"
  PYTHONIOENCODING=utf-8 timeout 3600 python -P work/scratch/evals2_capped.py $n > $T/evals2_$n.log 2>&1
  rc=$?
  echo "new tests $n exit $rc at $(date +%H:%M:%S)"
  if [ $rc -ne 0 ]; then echo "STOPPING: new tests failed ($n)"; tail -5 $T/evals2_$n.log; exit 2; fi
done
gate "CPU check"
echo "CPU check start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 timeout 900 python -P work/scratch/tools/check_share98_lr1wd_cpu.py 2>&1 | grep -v -i "warn\|Redirects"
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "STOPPING: CPU check failed"; exit 5; fi
echo "ALL DONE $(date +%H:%M:%S)"
