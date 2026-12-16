#!/bin/bash
# Screenshots of every slide at presentation size (1600 x 920 window) into notes/shots/, for the presenter notes.
# The slide ids are read from index.html, in order.
cd "$(dirname "$0")/.."
C="$(python notes/browser.py)" || exit 1   # Chrome or Edge, wherever it is installed
U="file:///$(cygpath -m "$PWD")/index.html"
mkdir -p notes/shots && rm -f notes/shots/*.png
i=0
for id in $(grep -o '<section class="slide[^"]*" id="[^"]*"' index.html | sed 's/.*id="//; s/"$//'); do
  i=$((i+1))
  "$C" --headless=new --disable-gpu --hide-scrollbars --window-size=1600,920 --virtual-time-budget=6000 \
    --screenshot="$(cygpath -w "$PWD/notes/shots")\s$(printf %02d $i)_$id.png" "$U#$id" 2>/dev/null
done
ls notes/shots | wc -l
