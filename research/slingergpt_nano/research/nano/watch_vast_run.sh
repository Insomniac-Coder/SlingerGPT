#!/bin/bash
# (3 Dec, SlingerGPT nano) Watch the 30B run on the Vast server: run.log events, every 2,000th step, trouble lines, tmux gone.
# State in work/scratch/nano_watch.state (offsets, last reported step) so a re-armed monitor carries on where the last one stopped.
D=$(cd "$(dirname "$0")/../../work/scratch" && pwd); S=$D/nano_watch.state
K="ssh -i $HOME/.ssh/vast_nano -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -p 58571 root@38.49.42.46"
a=0; b=0; c=0; lastu=0; fails=0
[ -f "$S" ] && . "$S"
new() {   # file offset -> prints the lines after the offset
  $K "tail -n +$(($2 + 1)) $1 2>/dev/null | head -c 2000000" 2>/dev/null
}
lines() { printf '%s\n' "$1" | wc -l; }
# one watcher at a time: on Windows an expired or stopped monitor leaves this loop running; the newest one owns
# nano_watch.pid and every older loop exits at its next pass
echo $$ > "$D/nano_watch.pid"
while [ "$(cat "$D/nano_watch.pid" 2>/dev/null)" = "$$" ]; do
  if ! $K true 2>/dev/null; then
    fails=$((fails + 1)); [ $fails = 5 ] && echo "MON: server unreachable for 5 polls"; sleep 60; continue
  fi
  fails=0
  r=$(new /data/run.log $a)
  if [ -n "$r" ]; then printf '%s\n' "$r" | sed 's/^/RUN: /'; a=$((a + $(lines "$r"))); fi
  # statuses: re-read the last 20 check lines each poll and report every 2,000th step above lastu (a monitor cut off
  # at its 30-minute limit loses nothing: the next one prints what was missed; a repeat is harmless)
  r=$($K "grep '\"update\"' /data/runs/logs/slingergpt_nano.log | tail -n 20" 2>/dev/null)
  if [ -n "$r" ]; then
    out=$(printf '%s\n' "$r" | awk -v last="$lastu" 'match($0, /"update": [0-9]+/) { u = substr($0, RSTART + 10, RLENGTH - 10) + 0;
        if (u % 2000 == 0 && u > last + 0) { print "STATUS: " $0; last = u } } END { print "LAST " last + 0 }')
    printf '%s\n' "$out" | grep -v '^LAST '
    lastu=$(printf '%s\n' "$out" | sed -n 's/^LAST //p')
  fi
  r=$(new /data/runs/logs/slingergpt_nano.log $b)
  if [ -n "$r" ]; then
    printf '%s\n' "$r" | grep -v '^{' | grep -E "STOPPED|start: |done: |kept a copy|differ|NaN| nan|loss is nan|Traceback|Error" | sed 's/^/LOG: /'
    printf '%s\n' "$r" | grep '^{' | grep -E '"loss_per_letter": (nan|inf)' | head -1 | sed 's/^/LOG: /'
    b=$((b + $(lines "$r")))
  fi
  r=$(new /data/runs/train.out $c)
  if [ -n "$r" ]; then
    printf '%s\n' "$r" | grep -E "Traceback|Error|NCCL WARN|Killed|out of memory|SIGTERM|SIGKILL|exitcode" | head -5 | sed 's/^/OUT: /'
    c=$((c + $(lines "$r")))
  fi
  echo "a=$a; b=$b; c=$c; lastu=$lastu" > "$S.tmp" && mv -f "$S.tmp" "$S"
  st=$($K "grep -c 'RUN ENDED\|RUN STOPPED' /data/run.log; tmux has-session -t run 2>/dev/null && echo up || echo gone" 2>/dev/null)
  case "$st" in *gone*) echo "MON: tmux session 'run' is gone"; break;; esac
  [ -n "$st" ] && [ "${st%%$'\n'*}" != "0" ] && break
  sleep 60
done
r=$(new /data/run.log $a); [ -n "$r" ] && printf '%s\n' "$r" | sed 's/^/RUN: /'
r=$($K "tail -3 /data/runs/logs/slingergpt_nano.log" 2>/dev/null); printf '%s\n' "$r" | sed 's/^/LAST: /'
