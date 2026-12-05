#!/bin/bash
# (4 Dec ~17:35, owner: "3K is the champion for now, also don't have to wait for the GPU cooldown now just do the
# other thing") The reply engine's card check on the 3,000-step copy, no rest: its 4-bit test copy (work/scratch, not
# the final file), then nano_engine.py check (engine) and check --ref (the training code, compared).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
say() { echo "V11 $* $(date +%H:%M:%S)"; }
F=work/scratch/engine/pick_NVFP4.pt
say "4-bit test copy of the 3,000-step copy"
$PY -P research/nano/export_nvfp4.py export models/candidates/slingergpt_nano_chat_v7_3000.pt $F 2>&1 | grep -v -i warn | tail -2
[ -f $F ] || { say "STOPPED: no 4-bit copy"; exit 1; }
say "engine: cache, speed, held-out error, 34 replies"
$PY -P research/nano/nano_engine.py check $F 2>&1 | grep -v -i warn | tail -8
[ -f $F.engine.json ] || { say "STOPPED: engine check failed"; exit 1; }
say "training code: held-out error, 34 replies, compared"
$PY -P research/nano/nano_engine.py check $F --ref 2>&1 | grep -v -i warn | tail -80
say "DONE"
