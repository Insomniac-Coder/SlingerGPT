#!/bin/bash
# (4 Dec ~09:45, owner: "if the 2000 step run shows it gets better with time then might as well attempt a 4000 step
# run with snapshots every 500 steps after 2000 to compare the answers"). Rule fixed before the results: the 2,000
# snapshot answers more facts in a chat (fact_test "say") than the 1,000 one AND forgets under 1%. Then a 20-minute
# laptop rest, a 4,000-step run (same practice and rate) with snapshots at 2,500 / 3,000 / 3,500, and the full report
# on each (and on 4,000).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "V7 $* $(date +%H:%M:%S)"; }
while ps -ef | grep -q "[n]ano_v6b.sh"; do sleep 30; done
verdict=$(/c/Python314/python.exe - <<'EOF'
import json
facts = json.load(open("research/nano/eval/facts.json", encoding="utf-8"))
scores = {}
for l in open("research/nano/eval/scores.jsonl", encoding="utf-8"):
    r = json.loads(l); scores[r["model"]] = r["overall"]
s1000 = sum(x["say"] for x in facts.get("slingergpt_nano_chat_v6_1000.pt", []))
s2000 = sum(x["say"] for x in facts.get("slingergpt_nano_chat_v6.pt", []))
forget = scores.get("slingergpt_nano_chat_v6.pt", 9) / scores["slingergpt_nano_FP32.pt"] - 1
ok = "slingergpt_nano_chat_v6.pt" in facts and s2000 > s1000 and forget < 0.01
print(("GO" if ok else "NO"), f"say 1,000 {s1000} -> 2,000 {s2000}, forgetting at 2,000 {100 * forget:+.2f}%")
EOF
)
say "rule: $verdict"
case "$verdict" in GO*) ;; *) say "DONE (no 4,000-step run)"; exit 0;; esac
say "20-minute laptop rest"
sleep 1200
M=candidates/slingergpt_nano_chat_v7
say "chat training: 4,000 steps, snapshots at 2,500 / 3,000 / 3,500"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name $M --micro 2 --accum 16 --lr 0.0000488 \
    --steps 4000 --save-at 2500,3000,3500 \
    --mix chat=0.21,mixed=0.20,who=0.06,reada=0.08,maths=0.10,facts=0.01,general=0.26,plain=0.08 \
    || { say "STOPPED: chat training failed"; exit 1; }
for s in _2500 _3000 _3500 ""; do
  say "checks: snapshot v7$s"
  $PY -P research/nano/eval_nano.py score models/$M$s.pt 2>&1 | grep "held-out error per letter"
  $PY -P research/nano/fact_test.py models/$M$s.pt 2>&1 | grep "know"
  $PY -P research/nano/eval_nano.py ask models/$M$s.pt --out research/nano/eval/replies_v7$s.md 2>&1 | grep "wrote"
  /c/Python314/python.exe research/nano/chat_report.py models/slingergpt_nano_FP32.pt models/$M$s.pt --replies research/nano/eval/replies_v7$s.md
done
say "DONE"
