#!/bin/bash
# SlingerGPT nano: the 8-card checks on the Vast.ai machine (3 Dec), before the real run, on small test text cut from
# the 97M's held-out files (/data/raw/slinger/*/val.bin; 4,096-piece list, fine for a code check). Logs in /data/check8.
#   bash /data/llm-demo/research/nano/vast_check8.sh
set -uo pipefail
source /data/env.sh
cd /data/llm-demo
C=/data/check8; rm -rf $C; mkdir -p $C/data
python -P - <<'EOF'
import json, numpy as np
from pathlib import Path
C = Path("/data/check8"); srcs = {}
for i, name in enumerate(("fineweb_best", "cosmopedia")):
    v = np.fromfile(f"/data/raw/slinger/{name}/val.bin", dtype=np.uint16)
    (C / "data" / name).mkdir(parents=True, exist_ok=True)
    cut = int(len(v) * 0.9)
    v[:cut].tofile(C / "data" / name / "train.bin"); v[cut:].tofile(C / "data" / name / "val.bin")
    srcs[name] = {"train": {"pieces": cut}, "val": {"pieces": len(v) - cut, "letters per piece": 3.5}}
(C / "data" / "manifest.json").write_text(json.dumps({"main": {k: 1.0 for k in srcs}, "anneal": {k: 1.0 for k in srcs},
    "anneal share": 0.1, "pieces in the list": 4096, "sources": srcs}))
p = json.loads(Path("research/nano/plan_nano_laptop.json").read_text())
p["rows"], p["pieces"] = 32, 200 * 8 * 32 * 2048          # 32 rows per card, 8 cards: 524,288 pieces per step
p["config"]["accum"] = 16
(C / "plan.json").write_text(json.dumps(p))
print({k: v["train"]["pieces"] for k, v in srcs.items()})
EOF
T="torchrun --standalone --nproc_per_node 8 research/nano/train_nano.py"
A="--plan $C/plan.json --data $C/data --out $C/runs --log-folder $C/logs"
nvidia-smi --query-gpu=index,temperature.gpu,power.draw --format=csv,noheader
for try in 1 2 3; do
  $T build $A --name b > $C/build_$try.out 2>&1 && grep -q "build done" $C/logs/b.build.log 2>/dev/null && { echo "BUILD OK (try $try) $(date +%H:%M:%S)"; break; }
  echo "BUILD try $try failed $(date +%H:%M:%S): $(grep -E 'Error|error' $C/build_$try.out | tail -1)"
done
grep -q "build done" $C/logs/b.build.log 2>/dev/null || { echo "CHECK8 STOPPED: build failed"; exit 1; }
$T train $A --name ref --stop-after 40 --every 10 > $C/ref.out 2>&1; echo "REF exit $? $(date +%H:%M:%S)"
$T train $A --name pr --stop-after 20 --every 10 > $C/pr1.out 2>&1; echo "PAUSED-AT-20 exit $? $(date +%H:%M:%S)"
$T train $A --name pr --stop-after 40 --every 10 > $C/pr2.out 2>&1; echo "RESUMED-TO-40 exit $? $(date +%H:%M:%S)"
python -P - <<'EOF'
import json
from pathlib import Path
def rows(n): return {r["update"]: r for r in (json.loads(l) for l in Path(f"/data/check8/logs/{n}.log").read_text().splitlines() if l.startswith("{"))}
a, b = rows("ref"), rows("pr")
for u in (10, 20, 30, 40):
    print(u, "ref", a.get(u, {}).get("loss_per_letter"), "paused+resumed", b.get(u, {}).get("loss_per_letter"),
          "pieces/s", a.get(u, {}).get("pieces_per_s"))
same = all(a.get(u, {}).get("loss_per_letter") == b.get(u, {}).get("loss_per_letter") for u in (10, 20, 30, 40))
print("RESUME EXACT" if same else "RESUME DIFFERS")
EOF
grep -h "differ\|STOPPED" $C/logs/*.log | head -3
echo "CHECK8 DONE $(date +%H:%M:%S)"
