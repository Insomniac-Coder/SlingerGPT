#!/bin/bash
# (4 Dec ~08:55, owner: "go with option 1": who-are-you practice 6% instead of 2%, from the chats; was ~08:35 "go with /80 also add a few sentence for its size") The final chat training: rate 0.0039/80,
# 500 steps (as the test that forgot 0.5%), the normal practice with more size answers. Then the forgetting check, the
# 34 questions, and if it is good (checked by hand) the copy to the final name and the NVFP4 export (separate step).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "FINAL $* $(date +%H:%M:%S)"; }
say "chat training: rate 0.0039/80, 500 steps, who-are-you 6%"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name candidates/slingergpt_nano_chat_div80c \
    --micro 2 --accum 16 --lr 0.0000488 --steps 500 --save-at "" --mix chat=0.22,mixed=0.22,who=0.06,reada=0.12,maths=0.10,general=0.20,plain=0.08 || { say "STOPPED: chat training failed"; exit 1; }
$PY -P research/nano/eval_nano.py score models/candidates/slingergpt_nano_chat_div80c.pt 2>&1 | grep "held-out error per letter" | tee -a work/scratch/nano_scores.txt
$PY -P research/nano/eval_nano.py ask models/candidates/slingergpt_nano_chat_div80c.pt --out research/nano/eval/replies_final2.md 2>&1 | grep -E "wrote|Error"
say "DONE"
