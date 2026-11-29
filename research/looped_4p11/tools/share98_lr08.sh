#!/bin/bash
# 27 Nov (owner: "run the engram rate 0.08 one"): Engram share 9.8% with the Engram tables at 0.08; CPU check, training, scoring.
cd /d/Code_secondary/llm-demo
T=research/492m/test50m
until ! tasklist | grep -qi python; do sleep 5; done
if [ -e research/nls/STOP ]; then echo "STOP file found, not starting"; exit 3; fi
echo "CPU check start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 timeout 600 python -P work/scratch/tools/check_share98_lr08_cpu.py 2>&1 | grep -v -i warn
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "STOPPING: CPU check failed"; exit 5; fi
until ! tasklist | grep -qi python; do sleep 5; done
power=$(powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n')
if [ "$power" != "Online" ]; then echo "On battery: waiting for mains ($(date +%H:%M:%S))"; until [ "$(powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n')" = "Online" ]; do sleep 30; done; fi
echo "run_sink512_engram_share98_lr08 training start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 python -P research/nls/nls_lab.py queue $T/run_sink512_engram_share98_lr08.json > $T/run_sink512_engram_share98_lr08_queue.log 2>&1
rc=$?
echo "run_sink512_engram_share98_lr08 training exit $rc at $(date +%H:%M:%S)"
if [ $rc -ne 0 ]; then echo "STOPPING: training failed"; tail -5 $T/run_sink512_engram_share98_lr08_queue.log; exit 1; fi
until ! tasklist | grep -qi python; do sleep 5; done
PYTHONIOENCODING=utf-8 timeout 900 python -P work/scratch/evals_capped.py t50_sink512_engram_share98_lr08 > $T/evals_t50_sink512_engram_share98_lr08.log 2>&1
rc=$?
echo "t50_sink512_engram_share98_lr08 scoring exit $rc at $(date +%H:%M:%S)"
if [ $rc -ne 0 ]; then echo "STOPPING: scoring failed"; tail -5 $T/evals_t50_sink512_engram_share98_lr08.log; exit 2; fi
echo "ALL DONE $(date +%H:%M:%S)"
