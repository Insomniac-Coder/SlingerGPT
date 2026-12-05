#!/bin/bash
# (4 Dec ~10:50) facts share 2% (1% in the 4,000-step run): after the judges about 4,800 well-known facts remain; a
# bigger share would show each 5x or more (the Gagarin lesson).
# (4 Dec ~10:30, v6b: the facts practice built separately with the stricter cut (owner "option 2"); was ~09:40 "yeah go ahead with both") After the v5 run and its report:
#  1. the facts practice rebuilt: only facts whose answer nano finds clearly likelier after its own question than after
#     the same question about another subject (finetune_nano.facts, swap test), places from a template left out;
#     24,000 chats, so each is seen ~2x in 2,000 steps at 6% (the Gagarin lesson: heavy repeats get pasted).
#  2. one chat training of 2,000 steps at 0.0039/80, a snapshot every 500 steps;
#  3. the full report on every snapshot (forgetting, 117 facts know / say, identity), and the same tests on the 97M.
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "V6 $* $(date +%H:%M:%S)"; }
M=candidates/slingergpt_nano_chat_v6
say "chat training: 2,000 steps, snapshots at 500 / 1,000 / 1,500"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name $M --micro 2 --accum 16 --lr 0.0000488 \
    --steps 2000 --save-at 500,1000,1500 \
    --mix chat=0.21,mixed=0.20,who=0.06,reada=0.08,maths=0.10,facts=0.02,general=0.25,plain=0.08 \
    || { say "STOPPED: chat training failed"; exit 1; }
for s in _500 _1000 _1500 ""; do
  say "checks: snapshot v6$s"
  $PY -P research/nano/eval_nano.py score models/$M$s.pt 2>&1 | grep "held-out error per letter"
  $PY -P research/nano/fact_test.py models/$M$s.pt 2>&1 | grep "know"
  $PY -P research/nano/eval_nano.py ask models/$M$s.pt --out research/nano/eval/replies_v6$s.md 2>&1 | grep "wrote"
  /c/Python314/python.exe research/nano/chat_report.py models/slingergpt_nano_FP32.pt models/$M$s.pt --replies research/nano/eval/replies_v6$s.md
done
say "the 97M on the same tests"
$PY -P research/nano/fact_test.py models/slingergpt1_pico_chat2.pt 2>&1 | grep "know"
$PY -P research/nano/eval_nano.py ask models/slingergpt1_pico_chat2.pt --out research/nano/eval/replies_97m.md 2>&1 | grep "wrote"
say "DONE"
