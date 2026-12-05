#!/bin/bash
# (3 Dec, owner: "yeah try 8 and 16 rows after the check") Speed of nano on the 8 RTX 5090s with bigger chunks per pass:
# 32 rows of 2,048 per card per step as before (524,288 pieces per step), fed 8 rows per pass (accum 4) and 16 rows
# per pass (accum 2). Each: build (retried), then 30 steps with a speed reading every 10. Waits for vast_check8.sh.
#   bash /data/llm-demo/research/nano/vast_speed.sh
set -uo pipefail
source /data/env.sh
cd /data/llm-demo
C=/data/check8
until grep -q "CHECK8 DONE\|CHECK8 STOPPED" /data/check8.log 2>/dev/null; do sleep 15; done
T="torchrun --standalone --nproc_per_node 8 research/nano/train_nano.py"
for acc in 4 2; do
  python -P - "$acc" <<'EOF'
import json, sys
from pathlib import Path
p = json.loads(Path("/data/check8/plan.json").read_text())
p["config"]["accum"] = int(sys.argv[1])
Path(f"/data/check8/plan_acc{sys.argv[1]}.json").write_text(json.dumps(p))
EOF
  A="--plan $C/plan_acc$acc.json --data $C/data --out $C/runs --log-folder $C/logs"
  rows=$((32 / acc))
  for try in 1 2 3; do
    $T build $A --name sp$acc > $C/sp${acc}_build_$try.out 2>&1 && grep -q "build done" $C/logs/sp$acc.build.log 2>/dev/null && { echo "$rows rows per pass: BUILD OK (try $try) $(date +%H:%M:%S)"; break; }
    echo "$rows rows per pass: build try $try failed $(date +%H:%M:%S): $(grep -iE 'out of memory|Error' $C/sp${acc}_build_$try.out | tail -1 | cut -c1-200)"
  done
  grep -q "build done" $C/logs/sp$acc.build.log 2>/dev/null || continue
  $T train $A --name sp$acc --stop-after 30 --every 10 > $C/sp${acc}_train.out 2>&1
  echo "$rows rows per pass: train exit $? $(date +%H:%M:%S): $(grep -o '"pieces_per_s": [0-9]*\|"peak_GB": [0-9.]*' $C/logs/sp$acc.log | tr '\n' ' ') $(grep -iE 'out of memory' $C/sp${acc}_train.out | tail -1 | cut -c1-150)"
  rm -f $C/runs/sp$acc.ckpt* $C/runs/sp$acc.*.pt $C/runs/sp$acc.pt
done
echo "SPEED DONE $(date +%H:%M:%S)"
