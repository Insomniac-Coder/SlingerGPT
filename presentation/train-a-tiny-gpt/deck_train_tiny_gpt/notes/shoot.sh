#!/bin/bash
# Screenshots of every slide at presentation size into notes/shots/, for the presenter notes. Headless Chrome's page is
# 98 px shorter than its window, so a 1600 x 1014 window gives the deck its real 1600 x 916 page; each shot is then
# cropped to the 1600 x 860 slide.
# The slide ids are read from index.html, in order.
cd "$(dirname "$0")/.."
C="$(python notes/browser.py)" || exit 1   # Chrome or Edge, wherever it is installed
U="file:///$(cygpath -m "$PWD")/index.html"
mkdir -p notes/shots && rm -f notes/shots/*.png
i=0
for id in $(grep -o '<section class="slide[^"]*" id="[^"]*"' index.html | sed 's/.*id="//; s/"$//'); do
  i=$((i+1))
  "$C" --headless=new --disable-gpu --hide-scrollbars --window-size=1600,1014 --virtual-time-budget=6000 \
    --screenshot="$(cygpath -w "$PWD/notes/shots")\s$(printf %02d $i)_$id.png" "$U?still#$id" 2>/dev/null
done
python -c "import glob; from PIL import Image; [Image.open(f).crop((0, 0, 1600, 860)).save(f) for f in glob.glob('notes/shots/*.png')]"
ls notes/shots | wc -l
