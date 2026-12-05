#!/bin/bash
# Vast.ai control for SlingerGPT runs (3 Dec 2026, made from the commands used for nano; FINDINGS_FOR_500M.md).
# The API key comes from secrets.txt (VAST_API_KEY) into this process only and is never printed.
#   bash research/nano/vast_ctl.sh offers [GPU] [N]        verified offers with N GPUs (default "RTX 5090" 8), cheapest first
#   bash research/nano/vast_ctl.sh credit                  the account's credit
#   bash research/nano/vast_ctl.sh rent OFFER [DISK_GB]    rent (CUDA 13 image, ssh) - costs money: owner's yes first
#   bash research/nano/vast_ctl.sh status                  instances: id, state, GPUs, ssh (direct and relay)
#   bash research/nano/vast_ctl.sh test HOST PORT          login, GPUs, country, download speed (PyTorch, Hugging Face)
#   bash research/nano/vast_ctl.sh delete ID               delete an instance and its disk (irreversible)
cd "$(dirname "$0")/../.."
set -a; . ./secrets.txt; set +a
API=https://console.vast.ai/api; AUTH="Authorization: Bearer $VAST_API_KEY"
IMAGE=${IMAGE:-nvidia/cuda:13.0.3-devel-ubuntu24.04}
case "${1:-}" in
offers)
  GPU=${2:-RTX 5090}; N=${3:-8}
  Q="{\"num_gpus\":{\"eq\":$N},\"gpu_name\":{\"eq\":\"$GPU\"},\"rentable\":{\"eq\":true},\"rented\":{\"eq\":false},\"cuda_max_good\":{\"gte\":13.0},\"order\":[[\"dph_total\",\"asc\"]],\"type\":\"on-demand\",\"limit\":200}"
  curl -s -m 60 -G "$API/v0/bundles/" --data-urlencode "q=$Q" | python -c "
import json, sys
for o in json.load(sys.stdin)['offers']:
    if o.get('verification') != 'verified': continue   # FINDINGS: unverified/deverified hosts failed
    print(o['id'], o['machine_id'], o['num_gpus'], f\"\${o['dph_total']:.2f}/h\", o.get('geolocation'), 'pcie', o.get('pci_gen'),
          'rel', round(o.get('reliability2', 0), 3), 'down', round(o.get('inet_down', 0)), 'Mb/s', 'disk', round(o.get('disk_space', 0)),
          'GB', 'storage', round(o.get('storage_cost', 0), 3), '\$/GB-mo', 'dl', round(o.get('inet_down_cost', 0), 4), '\$/GB')";;
credit)
  curl -s -m 30 -H "$AUTH" "$API/v0/users/current/" | python -c "import json,sys; u=json.load(sys.stdin); print('credit', u.get('credit'))";;
rent)
  [ -n "${2:-}" ] || { echo "rent OFFER [DISK_GB]"; exit 1; }
  curl -s -m 60 -X PUT -H "$AUTH" -H "Content-Type: application/json" \
    -d "{\"image\": \"$IMAGE\", \"disk\": ${3:-500}, \"runtype\": \"ssh_direct\", \"label\": \"slingergpt\", \"target_state\": \"running\"}" \
    "$API/v0/asks/$2/" | python -c "import json,sys; d=json.load(sys.stdin); print('rented:', d.get('success'), 'instance', d.get('new_contract'), d.get('error', ''), d.get('msg', ''))";;
status)
  curl -s -m 30 -H "$AUTH" "$API/v1/instances/" | python -c "
import json, sys
for x in json.load(sys.stdin).get('instances', []):
    p = (x.get('ports') or {}).get('22/tcp')
    print(x.get('id'), x.get('actual_status'), x.get('num_gpus'), 'GPUs', x.get('geolocation'), f\"\${x.get('dph_total', 0):.2f}/h\",
          '| direct: root@%s -p %s' % (x.get('public_ipaddr'), p[0]['HostPort'] if p else '?'),
          '| relay: root@%s -p %s' % (x.get('ssh_host'), x.get('ssh_port')), '|', (x.get('status_msg') or '')[:80].replace(chr(10), ' '))";;
test)
  ssh -i ~/.ssh/vast_nano -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=20 -p "$3" "root@$2" '
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort | uniq -c; nproc; free -g | sed -n 2p
    df -h / | tail -1; echo "country: $(curl -s -m 8 ipinfo.io/country)"
    for u in "https://download.pytorch.org/whl/cu130/torch-2.14.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl" \
             "https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/fineweb-edu-dedup/train-00001-of-00234.parquet"; do
      rm -f /tmp/t; timeout 15 curl -sSL --http1.1 -o /tmp/t "$u"; echo "$(( $(stat -c %s /tmp/t 2>/dev/null || echo 0) / 15000000 )) MB/s <- ${u:8:30}"
    done; rm -f /tmp/t';;
delete)
  [ -n "${2:-}" ] || { echo "delete ID"; exit 1; }
  curl -s -m 60 -X DELETE -H "$AUTH" "$API/v0/instances/$2/" -w "  HTTP %{http_code}\n";;
*) sed -n 2,10p "$0";;
esac
