# (2 Dec ~21:37, owner: "try RTX 6000 then") 8x RTX PRO 6000 Blackwell spot: alternate uk-south2 ($1.05/GPU-h) and
# eu-south1 ($1.49) for up to an hour; failed tries are free. Each region has its own price limit and disks.
cd /d/Code_secondary/llm-demo
end=$(( $(date +%s) + 3600 ))
set -a; . ./secrets.txt; set +a
export PYTHONIOENCODING=utf-8
c() { local r=$1; shift; timeout 900 python -P research/nano/nebius_ctl.py "$@" --gpu rtx6000a --region "$r" 2>&1 | grep -v "FutureWarning\|return SDK\|deprecated\|^using project"; }
echo "eu-south1 setup $(date +%H:%M:%S)"; c eu-south1 price --yes | tail -1; c eu-south1 create-disk --yes | tail -1
n=0
while [ "$(date +%s)" -lt "$end" ]; do
  for r in uk-south2 eu-south1; do
    n=$((n + 1))
    if c "$r" status | grep -q "slingergpt-nano:"; then
      echo "try $n $r start $(date +%H:%M:%S)"; c "$r" start --yes | tail -1
    else
      echo "try $n $r create $(date +%H:%M:%S)"; c "$r" create-server --yes | tail -1
    fi
    st=$(c "$r" status | grep "slingergpt-nano:")
    echo "try $n $r $(date +%H:%M:%S): ${st:-no server}"
    case "$st" in *RUNNING*) echo "GOT A MACHINE in $r at $(date '+%Y-%m-%d %H:%M')"; rm -f ~/.nebius/slingergpt_sa_key.pem; exit 0;; esac
  done
  sleep 60
done
echo "GAVE UP after $n tries at $(date +%H:%M:%S)"
rm -f ~/.nebius/slingergpt_sa_key.pem
