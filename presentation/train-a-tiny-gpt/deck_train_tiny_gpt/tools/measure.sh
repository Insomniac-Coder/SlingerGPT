#!/bin/bash
# Fit check: opens the deck (or one part's preview) headless at presentation size and lists every slide whose content
# is taller than the 860 px canvas or wider than 1600 px.   bash tools/measure.sh            -> index.html
#                                                             bash tools/measure.sh p2         -> preview_p2.html
cd "$(dirname "$0")/.."
C="$(python notes/browser.py)" || exit 1
F=index.html; [ -n "$1" ] && F="preview_$1.html"
U="file:///$(cygpath -m "$PWD")/$F?measure&still"
"$C" --headless=new --disable-gpu --hide-scrollbars --window-size=1600,916 --virtual-time-budget=5000 --dump-dom "$U" 2>/dev/null \
  | grep -o '<pre id="measure">[^<]*' | sed 's/<pre id="measure">//' \
  | python -c "import json,sys; rows=json.loads(sys.stdin.read()); bad=[r for r in rows if r[2]>860 or r[3]>1600]; [print(f'slide {r[0]:2} {r[1]:12} height {r[2]} width {r[3]}', '  TOO BIG' if r in bad else '') for r in rows]; print('all fit' if not bad else f'{len(bad)} slide(s) do not fit')"
