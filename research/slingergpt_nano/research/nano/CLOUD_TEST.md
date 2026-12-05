# SlingerGPT nano: the cloud test on 8x B200 (plan, 2 Dec 2026)

Owner, 2 Dec: download the text on the server; make as many code changes as possible on the laptop, push them there,
do a small test run, fix issues, verify, then **stop and delete the servers**. The goal is information for the full
run later. **Contact the owner before renting anything** (every step below that costs money waits for their yes).

Tools: research/nano/nebius_ctl.py (the November control script with nano's names; credentials from secrets.txt
loaded into the process environment only, never printed), research/nano/server_setup.sh (runs on the server).

## 0. Free checks (no money)

`nebius_ctl.py check`, `prices`, `availability` (spot and regular, 8x B200). Read the availability time stamp: in
November the list was 26-37 minutes old while it said FRESH.

**Done 2 Dec ~18:40 (nebius 0.6.48 installed with the owner's OK; secrets.txt loaded into a subshell only):**
B200 spot $2.00 per GPU-hour in us-central1 and me-west1 ($16.00 an hour for 8). B200 quota: spot 8, regular 0
(on-demand B200 needs a quota request). Availability at that moment: B200 spot "low" in both regions (H200 spot
$1.30-1.60 in Europe, also "low"; B300 not offered to this project). Nothing exists in us-central1 or me-west1 (no
servers, no disks). The control script writes the key to ~/.nebius/slingergpt_sa_key.pem on every run: delete it after.

**18:51 re-check (owner: "I think my request for B200 got declined, can you check my quotas for B300?"):** regular
(on-demand) quota 0 for both B200 (us-central1, me-west1) and B300 (eu-west2, uk-south1, us-north1); spot quota 8 GPUs
for both, in those regions. B300 spot: uk-south1 $4.00, eu-west2 $9.10, us-north1 $12.49 per GPU-hour; availability
"low" except us-north1 "medium" (the $12.49 one). B300 platform exists only in those regions' default projects
(`--region`); B200 only in us-central1 (me-west1 offers "gpu-b200-sxm-a", which GPUS does not name yet).
`cost` (new): estimate = time since creation x 8 x the day's spot price; `--limit`: save (pause file), download logs
and checkpoint, stop. Offline check work/scratch/tools/check_cost_cpu.py ALL OK; live call with no server OK.

**21:44 Nebius attempts ended, everything deleted (see HANDOFF). 21:50 owner chose Vast.ai 8x RTX 5090 to look into.**
Public offers (console.vast.ai/api/v0/bundles, no login): 34 rentable 8x RTX 5090 machines, $3.79-5.87 an hour for
all 8 ($0.47-0.73 per card), CUDA 13.0-13.5 drivers. Good picks: California $4.06 (PCIe 5 x16, reliability 0.98, 2.8
TB disk, 128 cores, 257 GB RAM, 2.4 Gb/s down); Taiwan $4.48 (PCIe 5, 0.993, 5.4 TB, 192 cores, 515 GB). Avoid hosts
with high download prices (one charges $2.60/GB). Needs from the owner: a Vast.ai account with prepaid credit and an
API key in secrets.txt; the vastai CLI (PyPI) installed with their OK.

**3 Dec, Vast.ai (owner: migrate if it works there; key in secrets.txt VAST_API_KEY; ssh key ~/.ssh/vast_nano,
registered):** China 8x5090 (machine 152090, $4.06): Hugging Face ~12 MB/s, laptop upload ~2 MB/s -> owner "switch";
California $3.63 (unverified, IP in a China range): 100 MB/s for a minute, then HTTP/2 cancels and nothing; California
$5.02 (deverified): container failed (CDI devices); Wyoming offer was a 2-card slice. **Lesson: take VERIFIED hosts
only, check num_gpus, test downloads before setup.** Now: **Oregon, verified, $4.91/h, offer 60069267, instance
63779968, ssh root@38.49.42.46 -p 58571** (relay ssh9.vast.ai:31296); 8x RTX 5090, driver 580.173, 192 cores, 472 GB,
500 GB disk; download 107 MB/s with 16 files. download_nano.sh fixed: --http1.1, own resume loop (curl --retry had
restarted files from zero). Setup + 30B download started 06:34 (tmux sessions setup, dl). Credit $100 at start.

## 1. Rent (costs money: owner's yes first)

1 TB data disk + 8x B200 server (spot with a price limit, or regular if spot is short), image
`ubuntu24.04-cuda13-latest`. Billing starts at RUNNING; November: 1.5 min to RUNNING, 2.7 min more to a working login.

## 2. Set up (~10-15 min) - server_setup.sh

- `apt install python3-venv python3.12-dev` FIRST (November lost a paid run to the missing Python.h).
- venv with the laptop's versions: PyTorch 2.14.1 (CUDA 13 build) + Triton 3.8, numpy, tokenizers 0.23, pyarrow,
  huggingface_hub, torchao (the 4-bit self-check needs it).
- `export NCCL_NVLS_ENABLE=0` (November: all 8 GPUs crashed at start-up without it).
- Code copied from the laptop (scp/rsync of research/ and work/scratch/tools/, no GitHub); caches on the data disk
  (TORCHINDUCTOR_CACHE_DIR, TRITON_CACHE_DIR).

## 3. Text for the test (server processors, GPUs idle)

- `JOBS=16 bash research/nano/download_nano.sh research/nano/download_nano_test.tsv`: 66 files, 18.6 GB (the first
  file of every source folder, every file of folders under 0.5 GB); time it (download speed per GB).
- Prepare with `NANO_TRAINED=1.5e9` (1.875B pieces prepared, the full mix in miniature) on all cores; time it per GB.
- The full 15B text is NOT prepared on the GPU server: for the full run, prepare it first on a cheap processor-only
  server onto the same network disk, then attach the disk to the GPU server (GPU-hours are the expensive part).

## 4. GPU checks (~45-75 min)

| # | Check | Why |
|---|---|---|
| a | nvfp4_train.py self-check and the 4-bit check at nano's sizes | B200 is sm_100; the laptop is sm_120 |
| b | `train_nano.py build` on 8 cards, retried if it dies | the warm-up crash fix |
| c | speed: 1 card vs 8 cards, 200 updates each | real pieces per second, scaling, the full-run time and cost |
| d | 3 learning rates (0.011, 0.0078, 0.0055), ~1,000 updates each (~0.5B pieces) | the batch is 16x the 53M's |
| e | pause, then resume on 8 cards: losses continue exactly | checkpoints and pauses |
| f | memory peak, checkpoint save/load time, GPU temperatures and power | sizing the full run |

## 5. Finish

Copy every log and timing back to the laptop (research/nano/cloud_test/), then delete the server, the disk and the
price limit, and confirm with `status` that nothing is left. Report: speed, scaling, the chosen learning rate, the
full-run time and cost, and every problem met and fixed.
