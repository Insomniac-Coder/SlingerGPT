#!/bin/bash
# (4 Dec) After RUN ENDED: download the finished nano and the last save from the Vast server, both at once, each
# checked by size and sha256 against the server's copy before it gets its final name. Then the logs.
cd /d/Code_secondary/llm-demo
K="ssh -i $HOME/.ssh/vast_nano -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=15 -p 58571 root@38.49.42.46"
get() {   # server path -> laptop path
  $K "cat $1" > "$2.part"
  want=$($K "stat -c %s $1; sha256sum $1 | cut -c1-64" | xargs)
  got="$(stat -c %s "$2.part") $(sha256sum "$2.part" | cut -c1-64)"
  if [ "$want" = "$got" ]; then mv "$2.part" "$2"; echo "OK $2 ($got) $(date +%H:%M:%S)"
  else echo "MISMATCH $2: server $want, laptop $got $(date +%H:%M:%S)"; fi
}
get /data/runs/slingergpt_nano.pt models/slingergpt_nano_FP32.pt &
get /data/runs/slingergpt_nano.ckpt models/slingergpt_nano_server.ckpt &
wait
mkdir -p research/logs/nano_server
$K "cd /data && tar czf - run.log runs/logs runs/train.out trials/*.log prep_trials.log 2>/dev/null" | tar xzf - -C research/logs/nano_server
echo "FETCH DONE $(date +%H:%M:%S): $(ls research/logs/nano_server | tr '\n' ' ')"
