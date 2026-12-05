#!/bin/bash
# (4 Dec ~10:00, owner: "yeah add the big chat test at the end") After the 2,000-step run (and the 4,000-step one if the
# rule allowed it): the summary of every snapshot, the best pick by the rule (forgetting under 1%, then the most facts
# answered in a chat, then the fewest steps; changed at ~15:00, see the pick below), and the 97M's big chat test on
# that pick and on the 97M (3 tries each).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "V8 $* $(date +%H:%M:%S)"; }
while ps -ef | grep -qE "[n]ano_v7.sh|[n]ano_v6b.sh"; do sleep 30; done
pick=$(/c/Python314/python.exe - <<'EOF'
import json, re
facts = json.load(open("research/nano/eval/facts.json", encoding="utf-8"))
scores = {}
for l in open("research/nano/eval/scores.jsonl", encoding="utf-8"):
    r = json.loads(l); scores[r["model"]] = r["overall"]
base = scores["slingergpt_nano_FP32.pt"]
rows = []
for m in facts:
    g = re.match(r"slingergpt_nano_chat_v([567])(?:_(\d+))?\.pt$", m)   # v5: the 500-step run that passed everything
    if not g or m not in scores:
        continue
    steps = int(g.group(2) or {"5": 500, "6": 2000, "7": 4000}[g.group(1)])
    forget = scores[m] / base - 1
    rows.append((forget < 0.01, sum(x["say"] for x in facts[m]), -steps, forget, sum(x["know"] for x in facts[m]), m))
for ok, say_, nsteps, forget, know, m in sorted(rows, key=lambda r: -r[2]):
    print(f"#  {m:40s} steps {-nsteps:>5}  forgetting {100 * forget:+.2f}%  know {know}  say {say_}", flush=True)
# 4 Dec ~15:00, owner: "if it outperforms despite the error percentage it is a fair win": the most facts answered
# in a chat wins, forgetting or not; ties: the most facts known, then the least forgetting
best = max(rows, key=lambda r: (r[1], r[4], -r[3])) if rows else None
print(best[-1] if best else "")
EOF
)
echo "$pick" | grep "^#" | sed 's/^#/V8 /'
best=$(echo "$pick" | grep -v "^#" | tail -1)
[ -n "$best" ] || { say "STOPPED: nothing to pick"; exit 1; }
say "pick: $best"
say "big chat test: the pick"
$PY -P research/nano/chat_suite_nano.py run models/candidates/$best 2>&1 | tail -3
say "big chat test: the 97M"
$PY -P research/nano/chat_suite_nano.py run models/slingergpt1_pico_chat2.pt 2>&1 | tail -3
say "compare"
$PY -P research/nano/chat_suite_nano.py compare "${best%.pt}" slingergpt1_pico_chat2
say "DONE"
