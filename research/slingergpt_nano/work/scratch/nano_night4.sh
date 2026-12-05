#!/bin/bash
# (4 Dec ~05:40) B3 = B2's recipe (peak rate 0.0002, 3% nobody-can-know) on fixed practice: the mixed chats rebuilt with
# the "trained from scratch" answers (no laptop: owner "Leave hardware out"; the 15:41 build still had the laptop line),
# and the nobody set without "first person to swim across the Sun" (it spread to the Moon landing) plus real look-alike
# questions with real answers. After the 34-source scoring of the night's copies frees the card.
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "NIGHT $* $(date +%H:%M:%S)"; }
stop() { say "STOPPED: $*"; exit 1; }
while ps -ef | grep -q "[e]val_nano.py score"; do sleep 15; done
say "B3 (B2's recipe on the fixed practice)"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name candidates/slingergpt_nano_chat_B3 \
    --micro 2 --accum 16 --lr 0.0002 \
    --mix chat=0.23,mixed=0.22,who=0.02,reada=0.12,maths=0.10,general=0.20,plain=0.08,nobody=0.03 || stop "B3 failed"
say "score B3's copies"
for m in models/candidates/slingergpt_nano_chat_B3_1000 models/candidates/slingergpt_nano_chat_B3_1500 models/candidates/slingergpt_nano_chat_B3; do
  $PY -P research/nano/eval_nano.py score $m.pt 2>&1 | grep "held-out error per letter" | tee -a work/scratch/nano_scores.txt
done
say "ask the base, B2 and B3"
$PY -P research/nano/eval_nano.py ask models/slingergpt_nano_FP32.pt models/candidates/slingergpt_nano_chat_B2.pt \
    models/candidates/slingergpt_nano_chat_B3.pt --out research/nano/eval/replies_B3.md
say "DONE"
