# (2 Dec ~21:15, owner: "Yes, keep retrying") start the stopped 8x B200 spot server in me-west1 again and again for
# up to an hour; each failed try is free (Nebius searches ~5.5 min, then "no free machine"). Stops at RUNNING.
cd /d/Code_secondary/llm-demo
end=$(( $(date +%s) + 3600 ))
set -a; . ./secrets.txt; set +a
export PYTHONIOENCODING=utf-8
ctl() { timeout 900 python -P research/nano/nebius_ctl.py "$@" --gpu b200a --region me-west1 2>&1 | grep -v "FutureWarning\|return SDK\|deprecated\|^using project"; }
n=0
while [ "$(date +%s)" -lt "$end" ]; do
  n=$((n + 1))
  echo "try $n start $(date +%H:%M:%S)"
  ctl start --yes | tail -1
  st=$(ctl status | grep "slingergpt-nano:")
  echo "try $n $(date +%H:%M:%S): $st"
  case "$st" in *RUNNING*) echo "GOT A MACHINE at $(date '+%Y-%m-%d %H:%M')"; rm -f ~/.nebius/slingergpt_sa_key.pem; exit 0;; esac
  sleep 120
done
echo "GAVE UP after $n tries at $(date +%H:%M:%S)"
rm -f ~/.nebius/slingergpt_sa_key.pem
