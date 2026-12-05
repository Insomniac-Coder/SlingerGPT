# SlingerGPT nano on the laptop, 30B pieces (owner 2 Dec ~23:00: "I agree with your rule"; start the run after the
# download, preparation and learning-rate trials). Stages, each logged as "STAGE ..."; any failure stops the chain
# with "CHAIN STOPPED" so the main session can look. Heat rules: under 60 C and mains before every GPU job; a 20-min
# rest after the three trials (the trainer itself rests 20 min every 2 hours and pauses when hot).
cd /d/Code_secondary/llm-demo
PY=work/envs/torch214/Scripts/python.exe          # GPU jobs
PYM=python                                         # the text preparation (needs pyarrow: the main Python)
T=work/scratch/nano_trials
export PYTHONIOENCODING=utf-8 TORCHINDUCTOR_CACHE_DIR=D:/Code_secondary/llm-demo/work/cache/inductor_torch214
export NANO_RAW=D:/Code_secondary/llm-demo/data NANO_OUT=D:/Code_secondary/llm-demo/data/nano NANO_TRAINED=30e9
stop() { echo "CHAIN STOPPED: $* $(date +%H:%M:%S)"; exit 1; }
mains() { powershell -NoProfile -Command 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus' | tr -d ' \r\n'; }
gate() {
  until ! tasklist | grep -qi python; do sleep 10; done
  until [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | cut -d. -f1)" -lt 60 ]; do sleep 10; done
  until [ "$(mains)" = "Online" ]; do sleep 30; done
  [ -e research/nls/STOP ] && stop "STOP file found"
  return 0
}

echo "STAGE 1 wait for the download $(date +%H:%M:%S)"
until grep -q "^DOWNLOAD DONE" work/scratch/download_nano_30b.log; do sleep 30; done
if ! grep -q "DOWNLOAD DONE:.* 0 missing" work/scratch/download_nano_30b.log; then
  echo "download incomplete: running it once more (it continues where it stopped) $(date +%H:%M:%S)"
  JOBS=8 bash research/nano/download_nano.sh research/nano/download_nano_30b.tsv > work/scratch/download_nano_30b_retry.log 2>&1
  grep -q "DOWNLOAD DONE:.* 0 missing" work/scratch/download_nano_30b_retry.log || stop "download still incomplete (work/scratch/download_nano_30b_retry.log)"
fi
echo "download complete $(date +%H:%M:%S)"

echo "STAGE 2 prepare the text for 30B $(date +%H:%M:%S)"
$PYM -P research/nano/prepare_nano.py check > work/scratch/nano_prep_check.log 2>&1 || stop "prepare_nano check failed"
$PYM -P research/nano/prepare_nano.py tests > work/scratch/nano_prep_tests.log 2>&1 || stop "prepare_nano tests failed"
$PYM -P research/nano/prepare_nano.py sample 300 > work/scratch/nano_prep_sample.log 2>&1 || stop "prepare_nano sample failed"
$PYM -P research/nano/prepare_nano.py cut --workers 14 > work/scratch/nano_prep_cut.log 2>&1 || stop "prepare_nano cut failed"
grep -iq "SHORT\|failed" work/scratch/nano_prep_cut.log && echo "NOTE: the cut log mentions SHORT/failed sources (read it)"
echo "text prepared $(date +%H:%M:%S): $(du -sh data/nano | cut -f1)"

echo "STAGE 3 learning-rate trials $(date +%H:%M:%S)"
mkdir -p $T
$PYM -P - <<'EOF' || stop "making the trial plans failed"
import json
from pathlib import Path
base = json.loads(Path("research/nano/plan_nano.json").read_text(encoding="utf-8"))
for lr in ("0.011", "0.0078", "0.0055"):
    p = json.loads(json.dumps(base))
    p["rows"], p["pieces"] = 32, 1000 * 32 * 2048          # 1,000 steps of 65,536 pieces, own warm-up and cosine
    p["config"]["accum"], p["config"]["lr"] = 16, float(lr)
    p["note"] = f"learning-rate trial (owner 2 Dec): lr {lr}, 1,000 steps, the laptop's setup (32 rows x 2,048, 2 per pass)"
    Path(f"work/scratch/nano_trials/plan_lr_{lr}.json").write_text(json.dumps(p, indent=1))
EOF
A0="--plan $T/plan_lr_0.011.json --out $T --logs $T --name nano_lr_build"
for try in 1 2 3; do
  gate; $PY -P research/nano/train_nano.py build $A0 > $T/build_$try.log 2>&1
  grep -q "build done" $T/build_$try.log && break
  echo "trial build try $try failed $(date +%H:%M:%S)"
done
grep -q "build done" $T/build_*.log || stop "the build failed 3 times"
for lr in 0.011 0.0078 0.0055; do
  gate; echo "trial lr $lr start $(date +%H:%M:%S)"
  $PY -P research/nano/train_nano.py train --plan $T/plan_lr_$lr.json --out $T --logs $T --name nano_lr_$lr --every 250 > $T/trial_$lr.out 2>&1
  echo "trial lr $lr exit $? $(date +%H:%M:%S): $(grep -o '"update": [0-9]*, "of": [0-9]*, "hours": [0-9.]*, "loss_per_letter": [0-9.]*' $T/nano_lr_$lr.log | tail -1)"
  rm -f $T/nano_lr_$lr.ckpt* $T/nano_lr_$lr.*.pt $T/nano_lr_$lr.pt
done

echo "STAGE 4 pick the learning rate $(date +%H:%M:%S)"
LR=$($PYM -P - <<'EOF'
import json
from pathlib import Path
res = {}
for lr in ("0.011", "0.0078", "0.0055"):
    rows = [json.loads(l) for l in Path(f"work/scratch/nano_trials/nano_lr_{lr}.log").read_text(encoding="utf-8").splitlines() if l.startswith("{")]
    done = [r for r in rows if r.get("update") == r.get("of") == 1000]
    if done:
        res[float(lr)] = done[-1]["loss_per_letter"]
best = min(res.values())
close = [lr for lr, v in res.items() if v <= best * 1.005]    # the owner's rule: within 0.5% -> the lower rate
print(min(close))
Path("work/scratch/nano_trials/pick.json").write_text(json.dumps({"results": res, "picked": min(close)}))
EOF
) || stop "picking the rate failed (a trial may not have finished)"
echo "picked lr $LR from $(cat $T/pick.json)"
$PYM -P - "$LR" <<'EOF' || stop "writing the run's plan failed"
import json, sys
from pathlib import Path
p = json.loads(Path("research/nano/plan_nano.json").read_text(encoding="utf-8"))
p["rows"], p["pieces"] = 32, 30_000_000_000
p["config"]["accum"], p["config"]["lr"] = 16, float(sys.argv[1])
p["note"] = ("SlingerGPT nano on the laptop (owner 2 Dec): 30B pieces, 32 rows of 2,048 per step (2 per pass), lr "
             f"{sys.argv[1]} picked from the trials by the owner's rule (work/scratch/nano_trials/pick.json)")
Path("research/nano/plan_nano_laptop.json").write_text(json.dumps(p, indent=1))
EOF

echo "STAGE 5 20-minute rest after the three trials, then the build $(date +%H:%M:%S)"
sleep 1200
R="--plan research/nano/plan_nano_laptop.json --name slingergpt_nano"
for try in 1 2 3; do
  gate; $PY -P research/nano/train_nano.py build $R > work/scratch/nano_build_$try.log 2>&1
  grep -q "build done" work/scratch/nano_build_$try.log && break
  echo "run build try $try failed $(date +%H:%M:%S)"
done
grep -q "build done" work/scratch/nano_build_*.log || stop "the run's build failed 3 times"

echo "STAGE 6 THE RUN starts $(date +%H:%M:%S) (log research/logs/slingergpt_nano.log)"
gate
$PY -P research/nano/train_nano.py train $R --every 500 > work/scratch/nano_run.out 2>&1
echo "RUN ENDED exit $? $(date +%H:%M:%S): $(tail -1 research/logs/slingergpt_nano.log)"
