#!/bin/bash
# SlingerGPT nano: THE 30B RUN on 8x RTX 5090 (Vast.ai, 3 Dec), after vast_prep_trials.sh wrote
# research/nano/plan_nano_vast.json (32 rows of 2,048 per card per step, 8 rows per pass, the picked rate).
# Build first (the cache is warm from the trials: same shapes), then train; a score check every 250 steps (~3.6 min),
# saves every 30 min (3 kept), model copies every 1B pieces (3 kept), no rests or heat pauses on the server.
#   bash /data/llm-demo/research/nano/vast_run.sh          (run it in tmux; rerun to carry on after a stop)
set -uo pipefail
source /data/env.sh
cd /data/llm-demo
T="torchrun --standalone --nproc_per_node 8 research/nano/train_nano.py"
A="--plan research/nano/plan_nano_vast.json --data /data/nano --out /data/runs --log-folder /data/runs/logs --name slingergpt_nano"
mkdir -p /data/runs/logs
for try in 1 2 3; do
  $T build $A > /data/runs/build_$try.out 2>&1 && grep -q "build done" /data/runs/logs/slingergpt_nano.build.log && { echo "RUN BUILD OK (try $try) $(date +%H:%M:%S)"; break; }
  echo "run build try $try failed $(date +%H:%M:%S)"
done
grep -q "build done" /data/runs/logs/slingergpt_nano.build.log || { echo "RUN STOPPED: build failed"; exit 1; }
echo "RUN STARTS $(date +%H:%M:%S)"
$T train $A --every 250 > /data/runs/train.out 2>&1
echo "RUN ENDED exit $? $(date +%H:%M:%S): $(tail -1 /data/runs/logs/slingergpt_nano.log)"
