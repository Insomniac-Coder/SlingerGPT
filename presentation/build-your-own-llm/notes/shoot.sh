#!/bin/bash
# Screenshots of every slide at presentation size (1600 x 920 window) into notes/shots/, for the presenter notes.
cd "$(dirname "$0")/.."
C="/c/Program Files/Google/Chrome/Application/chrome.exe"
U="file:///$(cygpath -m "$PWD")/index.html"
mkdir -p notes/shots
i=0
for id in top what learn recipe data clean tokens stack attention middle engram bits fourbit tests hardware rate pretrain curve ptproblems chat chatdata versions hard blend toolbox bench serve rules end; do
  i=$((i+1))
  "$C" --headless=new --disable-gpu --hide-scrollbars --window-size=1600,920 --virtual-time-budget=6000 \
    --screenshot="$(cygpath -w "$PWD/notes/shots")\s$(printf %02d $i)_$id.png" "$U#$id" 2>/dev/null
done
ls notes/shots | wc -l
