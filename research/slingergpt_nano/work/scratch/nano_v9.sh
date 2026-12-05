#!/bin/bash
# (4 Dec ~14:15, owner: "Yes, after the tests") Nano's reply engine on the card, after the chat-training chain
# (nano_v7.sh, nano_v8.sh): a 20-minute laptop rest, the GPU under 60 C, then the chain's pick (the big chat test's
# model; v6 if none) made into the 4-bit file (a test copy in work/scratch/engine, not the final file) and the
# engine checked against the training code: speed, held-out error per letter, the 34 questions' greedy replies.
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "V9 $* $(date +%H:%M:%S)"; }
while ps -ef | grep -qE "[n]ano_v7.sh|[n]ano_v8.sh|[n]ano_v10.sh"; do sleep 30; done   # 15:25: after nano_v10.sh
pick=$(grep "^V8 pick: " work/scratch/nano_v8.log 2>/dev/null | tail -1 | awk '{print $3}')
[ -n "$pick" ] || pick=slingergpt_nano_chat_v6.pt
say "chat tests done; the engine check uses $pick"
say "20-minute laptop rest"
sleep 1200
until t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1); [ "${t%.*}" -lt 60 ]; do sleep 15; done
F=work/scratch/engine/pick_NVFP4.pt
say "4-bit test copy"
$PY -P research/nano/export_nvfp4.py export models/candidates/$pick $F 2>&1 | grep -v -i warn | tail -2 \
    || { say "STOPPED: 4-bit copy failed"; exit 1; }
[ -f $F ] || { say "STOPPED: no 4-bit copy"; exit 1; }
say "engine: cache, speed, held-out error, 34 replies"
$PY -P research/nano/nano_engine.py check $F 2>&1 | grep -v -i warn | tail -6
[ -f $F.engine.json ] || { say "STOPPED: engine check failed"; exit 1; }
say "training code: held-out error, 34 replies, compared"
$PY -P research/nano/nano_engine.py check $F --ref 2>&1 | grep -v -i warn | tail -60
say "DONE"
