#!/bin/bash
# (4 Dec ~21:40, owner: "go ahead with the short sentence tweak") The 3K champion's chat training again with two
# practice sets changed, nothing else:
#   reada -> readn  reading answers as a short sentence naming the subject ("The capital of Italy is Rome."), a bare
#                   word only when the question asks for one word (finetune_nano.reading_named)
#   facts -> factsn the facts practice's short replies with their subject (finetune_nano.facts_named)
# Same rate, mix, seeds and 4,000-step schedule as v7; stops at the 3,000-step copy (the champion's point). Then the
# same checks as v7's snapshots and the big chat test, compared with the champion (v7_3000).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "V12 $* $(date +%H:%M:%S)"; }
cool() { until t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1); [ "${t%.*}" -lt 60 ]; do sleep 15; done; }
M=candidates/slingergpt_nano_chat_v8
say "chat training: the 4,000-step schedule, stopping at 3,000"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name $M --micro 2 --accum 16 --lr 0.0000488 \
    --steps 4000 --save-at 3000 --stop-at 3000 \
    --mix chat=0.21,mixed=0.20,who=0.06,readn=0.08,maths=0.10,factsn=0.01,general=0.26,plain=0.08 \
    || { say "STOPPED: chat training failed"; exit 1; }
[ -f models/${M}_3000.pt ] || { say "STOPPED: no 3,000-step copy"; exit 1; }
say "checks: v8_3000"
$PY -P research/nano/eval_nano.py score models/${M}_3000.pt 2>&1 | grep "held-out error per letter"
$PY -P research/nano/fact_test.py models/${M}_3000.pt 2>&1 | grep "know"
$PY -P research/nano/eval_nano.py ask models/${M}_3000.pt --out research/nano/eval/replies_v8_3000.md 2>&1 | grep "wrote"
/c/Python314/python.exe research/nano/chat_report.py models/slingergpt_nano_FP32.pt models/${M}_3000.pt --replies research/nano/eval/replies_v8_3000.md
cool; say "big chat test: v8_3000"
$PY -P research/nano/chat_suite_nano.py run models/${M}_3000.pt 2>&1 | tail -3
say "compare: v8_3000 vs the champion (v7_3000)"
$PY -P research/nano/chat_suite_nano.py compare slingergpt_nano_chat_v8_3000 slingergpt_nano_chat_v7_3000
say "DONE"
