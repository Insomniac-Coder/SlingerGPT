#!/bin/bash
# 26 Nov: test 4 only, 256 + sink + Engram every loop (equal size), trained then scored.
cd /d/Code_secondary/llm-demo
T=research/492m/test50m
plan=run_sink_engram_loops; model=t50_sink_engram_loops
until ! tasklist | grep -qi python; do sleep 5; done
echo "$plan training start $(date +%H:%M:%S)"
PYTHONIOENCODING=utf-8 python -P research/nls/nls_lab.py queue $T/$plan.json > $T/${plan}_queue.log 2>&1
rc=$?
echo "$plan training exit $rc at $(date +%H:%M:%S)"
if [ $rc -ne 0 ]; then echo "STOPPING: training failed"; tail -5 $T/${plan}_queue.log; exit 1; fi
until ! tasklist | grep -qi python; do sleep 5; done
PYTHONIOENCODING=utf-8 timeout 900 python -P work/scratch/evals_capped.py $model > $T/evals_${model}.log 2>&1
rc=$?
echo "$model scoring exit $rc at $(date +%H:%M:%S)"
if [ $rc -ne 0 ]; then echo "STOPPING: scoring failed"; tail -5 $T/evals_${model}.log; exit 2; fi
echo "ALL DONE $(date +%H:%M:%S)"
