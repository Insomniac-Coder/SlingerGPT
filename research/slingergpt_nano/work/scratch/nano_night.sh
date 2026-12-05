#!/bin/bash
# (4 Dec, owner: "Yes, run both") The night after the 30B run, one step after another (one GPU job at a time):
# wait for RUN ENDED -> download + check (nano_fetch.sh) -> delete the Vast server only if both files match ->
# score the base -> fine-tune A (pico's chat2 recipe) -> fine-tune B (A + 3% "nobody can know" practice, from the
# chats' share) -> score base + all six copies -> ask them the same 34 questions. Lines "NIGHT ..." in the log.
# The pick and the NVFP4 export are done by hand after reading the results (research/nano/RESUME.md).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe
K="ssh -i $HOME/.ssh/vast_nano -o LogLevel=ERROR -o ConnectTimeout=20 -p 58571 root@38.49.42.46"
say() { echo "NIGHT $* $(date +%H:%M:%S)"; }
stop() { say "STOPPED: $*"; exit 1; }
until $K 'grep -q "RUN ENDED\|RUN STOPPED" /data/run.log' 2>/dev/null; do sleep 60; done
say "server: $($K 'tail -1 /data/run.log')"
$K 'grep -q "RUN ENDED exit 0" /data/run.log' || stop "the run did not end cleanly; server kept"
bash work/scratch/nano_fetch.sh
ok=$(ls models/slingergpt_nano_FP32.pt models/slingergpt_nano_server.ckpt 2>/dev/null | wc -l)
[ "$ok" = 2 ] || stop "download not complete (see above); server kept"
say "downloaded and checked; deleting the Vast server"
( set -a; . ./secrets.txt; set +a; bash research/nano/vast_ctl.sh delete 63779968; sleep 20; bash research/nano/vast_ctl.sh status; bash research/nano/vast_ctl.sh credit ) 2>&1 | grep -v -i "key\|token"
say "score the base"
$PY -P research/nano/eval_nano.py score models/slingergpt_nano_FP32.pt || stop "base score failed"
mkdir -p models/candidates
say "fine-tune A (pico's chat2 recipe)"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name candidates/slingergpt_nano_chat_A \
    --micro 2 --accum 16 || stop "fine-tune A failed"
say "fine-tune B (A + 3% nobody-can-know)"
$PY -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name candidates/slingergpt_nano_chat_B \
    --micro 2 --accum 16 --mix chat=0.23,mixed=0.22,who=0.02,reada=0.12,maths=0.10,general=0.20,plain=0.08,nobody=0.03 \
    || stop "fine-tune B failed"
C=models/candidates
ALL="models/slingergpt_nano_FP32.pt $C/slingergpt_nano_chat_A_1000.pt $C/slingergpt_nano_chat_A_1500.pt $C/slingergpt_nano_chat_A.pt $C/slingergpt_nano_chat_B_1000.pt $C/slingergpt_nano_chat_B_1500.pt $C/slingergpt_nano_chat_B.pt"
say "score all"
$PY -P research/nano/eval_nano.py score $ALL
say "ask all"
$PY -P research/nano/eval_nano.py ask $ALL --out research/nano/eval/replies_A_B.md
say "DONE"
