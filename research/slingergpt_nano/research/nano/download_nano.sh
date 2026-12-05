#!/bin/bash
# SlingerGPT nano: download the text listed in research/nano/download_nano.tsv (URL, path under NANO_RAW, bytes) on
# the server. Resumable (a file is fetched into NAME.part, continued after a break, and renamed only when its size
# is exactly the listed one; files already complete are skipped), JOBS files at a time, each retried.
#     NANO_RAW=/data/raw bash research/nano/download_nano.sh [LIST]        (JOBS=8 by default)
# HF_TOKEN: used if set (more generous rate limits; none of these datasets needs one). It goes to curl through a
# file descriptor, never on a command line, and curl does not send it on to the download hosts it is redirected to.
set -uo pipefail
LIST=${1:-$(dirname "$0")/download_nano.tsv}
export RAW=${NANO_RAW:?set NANO_RAW to the folder for the raw text}
JOBS=${JOBS:-8}

one() {   # url path bytes
  local url=$1 out="$RAW/$2" size=$3 have
  [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ] && return 0
  mkdir -p "$(dirname "$out")"
  have=$(stat -c %s "$out.part" 2>/dev/null || echo 0)
  [ "$have" -gt "$size" ] && rm -f "$out.part"   # longer than the file: start again
  get() {   # curl with the token (Hugging Face only) and any extra options
    # (3 Dec, Vast.ai server) HTTP/1.1: Hugging Face's HTTP/2 streams were cancelled mid-file (curl 92); and no curl
    # --retry: its retries started files again from zero. The loop below retries instead, from the part file's size.
    if [ -n "${HF_TOKEN:-}" ] && [[ "$url" == https://huggingface.co/* ]]; then
      curl -sSLf --http1.1 --connect-timeout 30 "$@" -o "$out.part" \
        -H @<(printf 'Authorization: Bearer %s\n' "$HF_TOKEN") "$url"
    else
      curl -sSLf --http1.1 --connect-timeout 30 "$@" -o "$out.part" "$url"
    fi
  }
  if [ "$have" != "$size" ]; then
    if [[ "$url" == https://codeload.github.com/* ]]; then   # generated archives cannot be continued: start fresh
      for try in 1 2 3 4 5; do rm -f "$out.part"; get && break; sleep 15; done
    else   # continue the part file from its size, up to 30 tries; a host unable to continue (curl 33): start fresh
      for try in $(seq 30); do
        have=$(stat -c %s "$out.part" 2>/dev/null || echo 0)
        [ "$have" = "$size" ] && break
        [ "$have" -gt "$size" ] && { rm -f "$out.part"; have=0; }   # (3 Dec) longer than the file (an error page saved first): start again
        get -C - ; rc=$?
        [ "$rc" = 33 ] && rm -f "$out.part"
        [ "$rc" = 0 ] || sleep 10
      done
    fi
  fi
  have=$(stat -c %s "$out.part" 2>/dev/null || echo 0)
  if [ "$have" = "$size" ]; then mv "$out.part" "$out"; echo "ok $2 ($((size / 1000000)) MB) $(date +%H:%M:%S)"
  else echo "FAILED $2: $have of $size bytes (run again to continue) $(date +%H:%M:%S)"; fi
}
export -f one

t0=$(date +%s)
tr '\t' ' ' < "$LIST" | xargs -P "$JOBS" -n 3 bash -c 'one "$0" "$1" "$2"'
ok=0; bad=0; bytes=0
while IFS=$'\t' read -r url path size; do
  if [ -f "$RAW/$path" ] && [ "$(stat -c %s "$RAW/$path")" = "$size" ]; then ok=$((ok + 1)); bytes=$((bytes + size))
  else bad=$((bad + 1)); echo "MISSING $path"; fi
done < "$LIST"
echo "DOWNLOAD DONE: $ok files complete ($((bytes / 1000000000)) GB), $bad missing, $(( ($(date +%s) - t0) / 60 )) min"
[ "$bad" = 0 ]
