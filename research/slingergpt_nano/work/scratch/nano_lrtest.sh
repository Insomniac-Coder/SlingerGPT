#!/bin/bash
# (4 Dec ~07:15, owner: "change the tests I do not want them to affect our decision making") Learning-rate test for the
# final chat training: short chat trainings, 500 steps each, at three learning rates (nano's main-training rate 0.0039
# divided by 20, 40 and 80), with the NORMAL practice only (finetune_nano MIX: no "can't know" set; owner: "you cannot
# stop a small model from making up answers ... just correct the laptop issue and try other learning rates"), on the
# fixed practice (no laptop line). Each is checked for forgetting (34-source error per letter against the main nano's
# 0.5212 on the laptop's exam paper) and its chat measures in its own log at step 500. One job at a time; the
# fine-tune keeps the laptop heat rules; a 20-minute rest before the third test (4-hour rule, last rest 03:36-03:56).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "LRTEST $* $(date +%H:%M:%S)"; }
for d in 20 40 80; do
  [ "$d" = 80 ] && { say "20-minute laptop rest"; sleep 1200; }
  lr=$(/c/Python314/python.exe -c "print(round(0.0039 / $d, 7))")
  say "rate 0.0039/$d = $lr, 500 steps, normal practice"
  $PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name candidates/lrtest_div$d \
      --micro 2 --accum 16 --lr $lr --steps 500 --save-at "" || { say "rate /$d failed"; continue; }
  $PY -P research/nano/eval_nano.py score models/candidates/lrtest_div$d.pt 2>&1 | grep "held-out error per letter" | tee -a work/scratch/nano_scores.txt
done
say "DONE"
