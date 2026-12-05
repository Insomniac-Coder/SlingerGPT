#!/bin/bash
# (4 Dec ~09:35) Chat training with answering practice (owner: "include long answers too"; "the model should be generally
# okay with giving one word or long answers"; "I'd rather have a model that is good than something that looks half
# baked"): + facts 10% (known facts, full 60% / short 40%), "general" now all pretraining kinds in their shares,
# who-are-you 6%. Rate 0.0039/80, 500 steps (the tested setting). Then the full report against nano before chat training.
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "V5 $* $(date +%H:%M:%S)"; }
while ps -ef | grep -q "[f]inetune_nano.py facts"; do sleep 15; done
[ -f data/nano_chat/facts.bin ] || { say "STOPPED: facts practice missing"; exit 1; }
grep -q '"slingergpt_nano_FP32.pt"' research/nano/eval/scores.jsonl || $PY -P research/nano/eval_nano.py score models/slingergpt_nano_FP32.pt 2>&1 | grep "held-out error per letter"
M=candidates/slingergpt_nano_chat_v5
say "chat training"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name $M --micro 2 --accum 16 --lr 0.0000488 \
    --steps 500 --save-at "" --mix chat=0.20,mixed=0.20,who=0.06,reada=0.08,maths=0.10,facts=0.10,general=0.18,plain=0.08 \
    || { say "STOPPED: chat training failed"; exit 1; }
say "checks"
$PY -P research/nano/eval_nano.py score models/$M.pt 2>&1 | grep "held-out error per letter"
$PY -P research/nano/fact_test.py models/$M.pt 2>&1 | grep --line-buffered "know"
$PY -P research/nano/eval_nano.py ask models/$M.pt --out research/nano/eval/replies_v5.md 2>&1 | grep "wrote"
/c/Python314/python.exe research/nano/chat_report.py models/slingergpt_nano_FP32.pt models/$M.pt --replies research/nano/eval/replies_v5.md
say "DONE"
