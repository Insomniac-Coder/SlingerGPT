#!/bin/bash
# (4 Dec ~01:50) Fine-tune A at pico's rate ratio (0.2 x 0.0039 = 0.00078) knocks nano about 4x harder than it did pico
# (at step 300 the chat held-out is 12% worse, ordinary text 10%, Wikipedia-type 14%; pico +2.6-2.9%): nano was
# annealed to a rate of zero, and a fresh Muon at a fifth of the peak moves it off its finished state. So:
#  - A finishes as started (no running job is stopped); its scores show whether it comes back as pico's did.
#  - B at the same strong rate is skipped: the base file is renamed meanwhile so nano_night2.sh's B step stops at once (A had already read it).
#  - A2 and B2: the same two recipes at a 4x gentler peak rate (0.0002), then a score of everything and the questions.
# Laptop rules: the fine-tune waits for under 60 C itself; a 20-minute rest at the 4-hour mark (before B2).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "NIGHT $* $(date +%H:%M:%S)"; }
stop() { say "STOPPED: $*"; exit 1; }
while kill -0 323789 2>/dev/null; do sleep 20; done   # nano_night2.sh (A, then B stopping at once)
[ -f models/slingergpt_nano_FP32.pt.hold ] && mv models/slingergpt_nano_FP32.pt.hold models/slingergpt_nano_FP32.pt
ls models/slingergpt_nano_FP32.pt >/dev/null || stop "base model file missing"
say "A2 (pico's recipe, peak rate 0.0002)"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name candidates/slingergpt_nano_chat_A2 \
    --micro 2 --accum 16 --lr 0.0002 || stop "A2 failed"
say "20-minute laptop rest (4-hour rule)"
sleep 1200
say "B2 (A2 + 3% nobody-can-know, peak rate 0.0002)"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name candidates/slingergpt_nano_chat_B2 \
    --micro 2 --accum 16 --lr 0.0002 \
    --mix chat=0.23,mixed=0.22,who=0.02,reada=0.12,maths=0.10,general=0.20,plain=0.08,nobody=0.03 || stop "B2 failed"
C=models/candidates
A="$C/slingergpt_nano_chat_A"; A2="$C/slingergpt_nano_chat_A2"; B2="$C/slingergpt_nano_chat_B2"
ALL="models/slingergpt_nano_FP32.pt"
for m in $A $A2 $B2; do [ -f ${m}.pt ] && ALL="$ALL ${m}_1000.pt ${m}_1500.pt ${m}.pt"; done
say "score all"
$PY -P research/nano/eval_nano.py score $ALL
say "ask the base and the three finished fine-tunes"
ASK="models/slingergpt_nano_FP32.pt"
for m in $A $A2 $B2; do [ -f ${m}.pt ] && ASK="$ASK ${m}.pt"; done
$PY -P research/nano/eval_nano.py ask $ASK --out research/nano/eval/replies_night.md
say "DONE"
