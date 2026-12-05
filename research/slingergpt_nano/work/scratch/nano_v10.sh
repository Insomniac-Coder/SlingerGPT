#!/bin/bash
# (4 Dec ~15:25, owner: "add the 2000 step model, the 3000 step checkpoint and the 4000 step end one") The 97M's big
# chat test (research/nano/chat_suite_nano.py: 3 tries per item, the same draws for every model) on the 97M (the
# yardstick) and three nano chat copies: 3,000 steps (v7_3000), 2,000 steps (v6), 4,000 steps (v7). Each nano copy is
# compared with the 97M as soon as it finishes; at the end the 3,000 and 4,000 copies with the 2,000 one. The GPU
# cools under 60 C before each model.
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "V10 $* $(date +%H:%M:%S)"; }
cool() { until t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1); [ "${t%.*}" -lt 60 ]; do sleep 15; done; }
B=slingergpt1_pico_chat2
cool; say "big chat test: the 97M"
$PY -P research/nano/chat_suite_nano.py run models/$B.pt 2>&1 | tail -3
for m in slingergpt_nano_chat_v7_3000 slingergpt_nano_chat_v6 slingergpt_nano_chat_v7; do
  cool; say "big chat test: $m"
  $PY -P research/nano/chat_suite_nano.py run models/candidates/$m.pt 2>&1 | tail -3
  say "compare: $m vs the 97M"
  $PY -P research/nano/chat_suite_nano.py compare $m $B
done
for m in slingergpt_nano_chat_v7_3000 slingergpt_nano_chat_v7; do
  say "compare: $m vs the 2,000-step copy"
  $PY -P research/nano/chat_suite_nano.py compare $m slingergpt_nano_chat_v6
done
say "DONE"
