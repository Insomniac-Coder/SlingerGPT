#!/bin/bash
# SlingerGPT nano on 8x RTX 5090 (Vast.ai, 3 Dec): prepare the 30B text on the server, then the learning-rate trials at
# the 8-card step size (8 cards x 32 rows of 2,048 = 524,288 pieces per step, 8 rows per pass = accum 4: the fastest
# setting measured). Trials: 1,000 steps each, own warm-up and cosine; 0.0055 / 0.0078 / 0.011, plus one rate beyond
# the edge if an edge wins. Pick: the owner's rule (lowest error; within 0.5% the lower rate). Writes the run's plan
# research/nano/plan_nano_vast.json. Log lines "STAGE ..." in /data/prep_trials.log.
set -uo pipefail
source /data/env.sh
cd /data/llm-demo
export NANO_RAW=/data/raw NANO_OUT=/data/nano NANO_TRAINED=30e9
stop() { echo "STOPPED: $* $(date +%H:%M:%S)"; exit 1; }
echo "STAGE prepare $(date +%H:%M:%S)"
python -P research/nano/prepare_nano.py check > /data/prep_check.log 2>&1 || stop "check failed"
python -P research/nano/prepare_nano.py tests > /data/prep_tests.log 2>&1 || stop "tests failed"
python -P research/nano/prepare_nano.py cut --workers 96 > /data/prep_cut.log 2>&1 || stop "cut failed"
echo "STAGE prepared $(date +%H:%M:%S): $(du -sh /data/nano | cut -f1)"
T=/data/trials; mkdir -p $T
mk() { python -P - "$1" <<'EOF'
import json, sys
from pathlib import Path
p = json.loads(Path("research/nano/plan_nano.json").read_text())
p["rows"], p["pieces"] = 32, 1000 * 8 * 32 * 2048
p["config"]["accum"], p["config"]["lr"] = 4, float(sys.argv[1])
p["note"] = f"learning-rate trial on 8x RTX 5090: lr {sys.argv[1]}, 1,000 steps of 524,288 pieces, 8 rows per pass"
Path(f"/data/trials/plan_lr_{sys.argv[1]}.json").write_text(json.dumps(p))
EOF
}
TR="torchrun --standalone --nproc_per_node 8 research/nano/train_nano.py"
mk 0.0055
for try in 1 2 3; do
  $TR build --plan $T/plan_lr_0.0055.json --data /data/nano --out $T --log-folder $T --name tb > $T/build_$try.out 2>&1
  grep -q "build done" $T/tb.build.log 2>/dev/null && { echo "trial build OK (try $try) $(date +%H:%M:%S)"; break; }
  echo "trial build try $try failed $(date +%H:%M:%S)"
done
grep -q "build done" $T/tb.build.log 2>/dev/null || stop "trial build failed 3 times"
trial() {
  mk "$1"
  $TR train --plan $T/plan_lr_$1.json --data /data/nano --out $T --log-folder $T --name lr_$1 --every 250 > $T/lr_$1.out 2>&1
  echo "trial lr $1 exit $? $(date +%H:%M:%S): $(grep -o '"update": 1000, "of": 1000, [^}]*"loss_per_letter": [0-9.]*' $T/lr_$1.log | grep -o '"loss_per_letter": [0-9.]*')"
  rm -f $T/lr_$1.ckpt* $T/lr_$1.*.pt $T/lr_$1.pt
}
best() { python -P - <<'EOF'
import json
from pathlib import Path
res = {}
for f in Path("/data/trials").glob("lr_*.log"):
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.startswith("{")]
    done = [r for r in rows if r.get("update") == 1000 and r.get("of") == 1000]
    if done:
        res[float(f.stem[3:])] = done[-1]["loss_per_letter"]
b = min(res.values())
close = [lr for lr, v in res.items() if v <= b * 1.005]
print(min(close), min(res, key=res.get), json.dumps({str(k): v for k, v in sorted(res.items())}))
EOF
}
echo "STAGE trials $(date +%H:%M:%S)"
for lr in 0.0055 0.0078 0.011; do trial $lr; done
read PICK BEST ALL <<< "$(best)"
if [ "$BEST" = "0.011" ]; then echo "best at the top edge: also 0.0155"; trial 0.0155; read PICK BEST ALL <<< "$(best)"; fi
if [ "$BEST" = "0.0055" ]; then echo "best at the bottom edge: also 0.0039"; trial 0.0039; read PICK BEST ALL <<< "$(best)"; fi
echo "STAGE picked lr $PICK (lowest error at $BEST) from $ALL $(date +%H:%M:%S)"
python -P - "$PICK" <<'EOF'
import json, sys
from pathlib import Path
p = json.loads(Path("research/nano/plan_nano.json").read_text())
p["rows"], p["pieces"] = 32, 30_000_000_000
p["config"]["accum"], p["config"]["lr"] = 4, float(sys.argv[1])
p["note"] = (f"SlingerGPT nano on 8x RTX 5090 (Vast.ai, 3 Dec): 30B pieces, 32 rows of 2,048 per card per step, "
             f"8 rows per pass, lr {sys.argv[1]} from the trials (/data/trials) by the owner's rule")
Path("research/nano/plan_nano_vast.json").write_text(json.dumps(p, indent=1))
EOF
echo "STAGE DONE $(date +%H:%M:%S)"
