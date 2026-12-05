# SlingerGPT nano: everything learned (2-3 Dec 2026), for the 500M milestone

Owner, 3 Dec: "note down all the findings as this will help with our next milestone which is the 500M model and you
wont have to do all the testing again". Details behind each line: research/nano/PLAN.md, CLOUD_TEST.md,
TEXT_NOTES.md, TRAINING_NOTES.md, research/492m/test50m/HANDOFF.md (2-3 Dec).

## 1. Renting GPUs

**Nebius** (research/nano/nebius_ctl.py; credentials in secrets.txt, loaded into a subshell only):
- Regular (on-demand) quota is 0 for B200 and B300 on this account; spot quota 8 GPUs each. Regular B200 needs a
  quota request (one was declined).
- Spot availability for 8x B200 was "low" all day; a create was aborted by preemption while starting, then "no free
  machine" (code 8) twice. The availability list is not live (Nov: 26-37 min old).
- Spot prices seen: B200 $1.70-2.00/GPU-h; H200 $1.30-2.30; B300 $4.00-13.09; RTX PRO 6000 $1.05-2.99.
- **H200 (sm_90) cannot run NVFP4** (Blackwell only: B200, B300, RTX PRO 6000, RTX 50xx).
- "gpu-rtx6000" = RTX PRO 6000 Blackwell Server Edition (sm_120 like the laptop, 96 GB, PCIe only).
- No balance API: the bill is only on the console. Card payment: charged when the balance goes negative (monthly or
  at a threshold); a failed charge suspends the account; budgets only alert.

**Vast.ai** (API key in secrets.txt VAST_API_KEY; SSH key ~/.ssh/vast_nano registered via POST /api/v0/ssh):
- Offers: GET https://console.vast.ai/api/v0/bundles/?q=<json> (no login). Rent: PUT /api/v0/asks/{offer}/ with
  {"image","disk","runtype":"ssh_direct","label"} -> "new_contract" = instance id. Status: GET /api/v1/instances/.
  Delete: DELETE /api/v0/instances/{id}/. User/credit: GET /api/v0/users/current/ ("credit").
- **Take only VERIFIED hosts** (the offer's "verification" field). Unverified/deverified hosts failed: one had its
  internet collapse after a minute (public IP in a Chinese range though listed California); one could not start the
  container (OCI/CDI GPU injection error). **Check num_gpus**: a machine's first offer can be a 2-card slice.
- **Avoid mainland China hosts** for downloads: Hugging Face ~12 MB/s there.
- Test before setting up: login, nvidia-smi count, `curl ipinfo.io/country`, 15-s downloads from download.pytorch.org
  and huggingface.co.
- Direct SSH (public IP + the 22/tcp HostPort) may time out; the relay (ssh_host:ssh_port) works. User is root.
- Disk cannot be enlarged after renting; storage is billed per GB-month (0.07-0.67 $/GB-mo): size it to need.
- Upload from the laptop to a server: only ~2 MB/s (home upload): always download data on the server instead.
- Good host found: **Oregon, verified, 8x RTX 5090, $4.91/h** (offer 60069267, machine 147505), 192 cores, 472 GB RAM,
  ~107 MB/s from Hugging Face with 16 parallel files, driver 580.173 (CUDA 13.0).
- Image: `nvidia/cuda:13.0.3-devel-ubuntu24.04` (Python 3.12). Containers run as root without sudo.

## 2. Server setup (research/nano/server_setup.sh)

- venv on /data with the laptop's exact versions: torch 2.14.1+cu130 (index download.pytorch.org/whl/cu130),
  Triton 3.8.0 comes with it, numpy 2.5.5, tokenizers 0.23.3, huggingface_hub 2.5.0, torchao 0.18.0, pyarrow,
  pymupdf 1.28.2. apt: python3-venv python3.12-dev build-essential rsync tmux (+ curl on the CUDA image).
- env: TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR on /data, NCCL_NVLS_ENABLE=0 (Nov: NVLS crash on H200),
  PYTHONIOENCODING=utf-8. Setup takes ~10 min (most of it the torch download).
- **torchrun steals `--logs`** (prefix of its --logs-specs): train_nano.py takes `--log-folder` (alias of --logs).

## 3. Text (research/nano/prepare_nano.py, download_nano.sh)

- 30B list (research/nano/download_nano_30b.tsv, NANO_SCALE=2 in hf_pick_nano.js): 437 files, 293 GB.
- **Downloader fixes:** `--http1.1` (Hugging Face cancelled HTTP/2 streams mid-file: curl error 92) and our own
  resume loop from the part file's size (curl --retry restarted files from zero and lost the progress).
- Laptop: download 156 min at ~30-40 MB/s; cut (14 workers) 01:07-03:12 = 2 h 5 min, 69 GB out, 34 sources,
  shares for 30B, no source over its repeat cap. Server (192 cores): expect ~1 h (one main reader limits).
- Short sources and how they were handled: docs 19M/201M (cap 4 -> rest to Cosmopedia), se_other 210M/971M (cap 2
  -> rest to DCLM-Edu), simplewiki/se_math/finemath3 read 1.3x or less, small worked sets taken whole.
- The 500M will need about 3x the text (more GB, more short sources hitting their caps): plan the caps early.
- **The cut is limited by ONE reader process per source**, not by the worker count: on the 192-core Oregon server it
  ran at ~70% of the laptop's pace (~3 h vs 2 h 5 min; a server core is slower than a laptop core at boost, and the
  container disk reads slower: gutenberg 176 s to read vs 83 s). For the 500M: read several sources at once (keeping
  the duplicate-removal order), or prepare on the laptop/a cheap CPU server and move only the 2-byte pieces. Piece
  counts matched the laptop's except 2 Hugging Face sources by 0.01-0.02% (files updated since the laptop download).
- Licences checked: OpenStax Intro CS and Composing Programs are NON-commercial (left out); MIT's Mathematics for
  Computer Science licence is fine but its formulas cannot be read from the PDF.

## 4. The model on the hardware

**Warm-up crash** (fresh compiles: Inductor unloads tile-timing losers after CUDA graphs were recorded): always run
`build` first and retry it; real runs reuse the cache. Build crash rate: laptop ~1 in 2-3 fresh builds; the 8-card
server builds passed first try (3 of 3).

**4-bit (NVFP4) vs 16-bit, per layer at 16,384 rows** (check_nvfp4_nano.py, forward + backward):
| Part | Laptop (RTX 5070 Ti laptop) | RTX 5090 |
|---|---|---|
| qkv 2304x768 | NVFP4 2.4x faster | NVFP4 0.58x (slower) |
| o 768x768 | 1.8x faster | 0.34x |
| up 3968x768 | 3.1x faster | 1.18x |
| down 768x1984 | 2.6x faster | 0.58x |
On the 5090, 16-bit multiplies are so fast that the conversion to 4-bit costs more than it saves at nano's width
(768). Bit-for-bit results on both. **For the 500M (wider layers) re-measure: the balance may differ.**

**Speed and memory (nano, 201.5M, context 2,048):**
| Setup | Pieces/s | Memory per card | 30B takes |
|---|---|---|---|
| Laptop, 1 row per pass | 19,500 | 4.0 GB | — |
| Laptop, 2 rows per pass (32 rows per step) | 36,000 | 5.1 GB | ~9.6 days (+ rests) |
| Laptop, 4 rows per pass | out of memory (75% cap with CUDA graphs) | | |
| 8x RTX 5090, 2 rows per pass (32 rows per card per step) | ~560,000 | 4.9 GB | ~15 h |
| **8x RTX 5090, 8 rows per pass (accum 4)** | **~600,000-615,000 (best)** | 10.9 GB | **~13.8 h** |
| 8x RTX 5090, 16 rows per pass (accum 2) | ~545,000-582,000 | 19.0 GB | ~15 h |
(3 Dec, research/nano/vast_speed.sh, 30 steps each after their own build, both builds first try; the first reading
of each run includes the warm-up. Bigger chunks help only ~8% on the 5090s and 16 rows is slower again.)
The real 30B run (8 rows per pass): 592k pieces/s for the first ~2,700 steps, then a steady ~627k (0.84 s per step
with checks and saves) -> 30B in ~13.4 h.

**The Oregon host's links (owner spotted it, 3 Dec):** every slot is PCIe Gen 4 (a 5090 can do Gen 5); card 0 runs at
x8, the other seven at x16; cards 0-3 sit on one processor and 4-7 on the other. GeForce cards cannot send to each
other directly, so the gradient average goes through the processors' memory. Each step every card sends and receives
~1.4 GB (201.5M fp32 gradients, ring all-reduce), and the x8 card sets the pace for the ring. Estimated, not measured
(measuring would have disturbed the run): ~0.11 s of each 0.84 s step at x8 Gen 4, against ~0.06 s if all were x16
Gen 4 and ~0.03 s at x16 Gen 5. So this host is ~7-10% slower than a Gen 5 x16 one (~1 h, ~$5 over the run).
**For the 500M** (~2.5x the gradient): check `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current`
before renting long; prefer Gen 5 x16 on every card (e.g. CLOUD_TEST.md's California $4.06 host).

**8-card path (train_nano.py, torchrun + NCCL):** build first try; all cards' weights identical at every check;
stop at step 20 + restart continues from step 20; restarted vs uninterrupted differ only by run-to-run noise (4th
decimal, already at step 10 before the stop: the Engram table's gradient is added with atomic adds).

## 5. Learning rate (nano, 65,536 pieces per step, 1,000-step trials, laptop)

0.011 -> 0.8114, 0.0078 -> 0.8084, 0.0055 -> 0.8078 (picked by the owner's rule: lowest error; within 0.5% the
lower). The best was the lowest rate tried; the curve flattens. With 8 cards a step is 8x bigger (524,288 pieces):
the rate must be re-tried at that step size.

**8x RTX 5090, 524,288 pieces per step, 1,000-step trials (3 Dec, /data/trials):** 0.0055 -> 0.6787, 0.0078 ->
0.6785, 0.011 -> 0.6804 (at step 500: 0.7302 / 0.7325 / 0.7369). The rule picked 0.0055. A curve through the three
points puts the trial's best near 0.0068; one step above it cost 0.0019 error, one step below cost ~0.
**Trial length vs run length:** the trials read 524M pieces (2.6 per weight); the run reads 30B (149 per weight), 57x
longer. Bjorck et al. (arXiv 2409.19913, ICLR 2025, AdamW, fixed batch): the best rate falls as LR ~ D^-beta, beta
~0.32 at 760M-1.3B and larger for small models (0.38 at 350M); it also holds under muP. Taken literally that puts
nano's 30B best at ~0.002-0.0045; nobody has measured the drop for Muon. For the 500M: run at least one longer trial
rung (e.g. 5-10x the short trials) before a run 30x+ longer, or take a step below the short trials' best.

## 6. The scripts, and the exact commands used

All in the project; copy research/nano/ and change the sizes/names for the 500M.

**Cloud control**
- research/nano/vast_ctl.sh: `offers [GPU] [N]` (verified only), `credit`, `rent OFFER [DISK_GB]`, `status`
  (direct and relay ssh), `test HOST PORT` (GPUs, country, download speeds), `delete ID`. Key from secrets.txt.
- research/nano/nebius_ctl.py: `check | prices | availability | status | price --gpu G --region R --yes |
  create-disk | create-server | start | stop | delete-server | delete-disk | delete-price | cost [--limit $ --watch
  min --since "YYYY-MM-DD HH:MM"] | save`; --gpu b200 / b200a (me-west1) / rtx6000a / rtx6000 / h200 / b300.
  Load credentials: `( set -a; . ./secrets.txt; set +a; python -P research/nano/nebius_ctl.py ... )`; delete
  ~/.nebius/slingergpt_sa_key.pem afterwards.

**Server**
- research/nano/server_setup.sh: `bash /data/llm-demo/research/nano/server_setup.sh` (as root on Vast; writes
  /data/env.sh: `source /data/env.sh` in every shell).
- Code to the server: `tar czf code.tgz --exclude=research/492m --exclude=research/redesign --exclude=research/logs
  --exclude='*.pdf' --exclude=__pycache__ --exclude='*.pt' --exclude=research/nls/logs research`, then scp, untar in
  /data/llm-demo. Small files: data/nano/tokenizer.json -> /data/nano/; data/slinger/*/val.bin + tokenizer.json ->
  /data/raw/slinger/ (the 97M's held-out documents, used by the decontamination).
- Run long jobs in tmux on the server: `tmux new -d -s NAME "command > /data/NAME.log 2>&1"`.

**Text**
- `node research/nano/hf_pick_nano.js > research/nano/download_nano.tsv` (15B); `NANO_SCALE=2 node ... >
  download_nano_30b.tsv` (30B). Server: `cd /data/llm-demo && NANO_RAW=/data/raw JOBS=16 bash
  research/nano/download_nano.sh research/nano/download_nano_30b.tsv > /data/download.log 2>&1` (rerun continues;
  ends "DOWNLOAD DONE: N files complete (X GB), 0 missing").
- `NANO_RAW=... NANO_OUT=... NANO_TRAINED=30e9 python -P research/nano/prepare_nano.py check | tests | sample 300
  | cut --workers W | passes` (main Python with pyarrow on the laptop; read data/nano_samples/*.txt before cutting).
- Laptop download watcher (hibernate if under 2 MB/s for 15 min): work/scratch/download_watch.sh.
- Server download (Oregon): 293 GB in 34 min with 16 files at a time; one GitHub release file (tldr-pages v2.3 zip)
  is now served 509 bytes longer than the size listed from the laptop's copy: copy the laptop's file instead.
  download_nano.sh now also restarts a part file that is longer than the listed size.
- Server preparation + learning-rate trials in one go: research/nano/vast_prep_trials.sh (tmux "prep", log
  /data/prep_trials.log); writes research/nano/plan_nano_vast.json for the run.

**Model checks and training**
- `python -P research/nano/check_nvfp4_nano.py` (4-bit vs reference at nano's shapes; needs torchao).
- Plans: research/nano/plan_nano.json (8 cards x 32 rows), plan_nano_laptop.json (32 rows, accum 16, lr 0.0055).
- One card: `python -P research/nano/train_nano.py build|train --plan P --data D --out O --log-folder L --name N
  [--every 500] [--stop-after S]`; `train_nano.py pause --name N --out O`; `status --name N --log-folder L`.
- 8 cards: `torchrun --standalone --nproc_per_node 8 research/nano/train_nano.py ...` (same options; never `--logs`).
- research/nano/vast_check8.sh: 8-card build + reference run + stop/restart comparison on test text.
- research/nano/vast_speed.sh: 8-card speed at other rows per pass (accum).
- Laptop chain (download -> prepare -> trials -> pick -> build -> run): work/scratch/nano_chain.sh; laptop chunk-size
  speed test: work/scratch/queue_nano_speed.sh; crash tests: work/scratch/queue_crashtests.sh.
- Fine-tune: `python -P research/nano/finetune_nano.py data | check | train --base NAME` (main Python for data/check).
- Small file to use: `python -P research/nano/export_nvfp4.py export SRC.pt OUT.pt` then `check SRC.pt OUT.pt` (torch214,
  GPU). The middle matrices are stored exactly as the model runs them (bit-exact codes, scales row by row) and the rest
  in bf16; out.weight is the pieces table (tied), stored once. 3 Dec on the laptop save: 2.5 GB -> 204.5 MB, error
  0.70933 -> 0.70927, all middle matrices identical after re-rounding, check 3 min (eager flex attention).
  For the 500M: works as is for any model of this layout (NVFP4 loopslot5: loop_m / loop_d / fix_ names).
- CPU checks: work/scratch/tools/check_keep3_cpu.py (saves), check_cost_cpu.py (cost guard), check_decontam150.py,
  count_200m.py (weights of a shape: `count_200m.py LAYERS FFN SLOTS`).

## 7. Owner's rules learned on the way

- Stop a job only when the owner says "I want you to stop" (3 Dec); "wait ...?" is just a question.
- Training on the laptop: a 20-minute rest every 4 hours; a save every 30 minutes; at most 3 checkpoints and 3 model
  copies kept; a status report every 2,000 steps.
- Nano's identity: "SlingerGPT nano", "about 200 million weights", "trained from scratch on a single laptop" (laptop
  wording back once it trained on the laptop); hidden line "You are SlingerGPT nano, a small, friendly AI assistant."
- Check prices and test hosts before setting up; spend in small steps; the owner prefers verified, reliable hosts.

## Open questions for the 500M (owner, 4 Dec: "something that we might look into once we start preparing for 500M")

- **Does 4-bit cost knowledge, and does it compound with depth?** Owner's idea: if each 4-bit layer is ~95% as
  accurate, 10 stacked layers add up. Facts: rounding a middle matrix to NVFP4 changes it by up to ~10% of its size
  (export_nvfp4); Allen-Zhu & Li (arXiv 2404.05405) found ~2 bits of knowledge per weight, kept at int8 but cut by
  more than half at int4 when quantised after training (they say good int4 needs quantisation in training, as nano
  does). Cheap tests: (1) nano with 4-bit vs precise weights, the gap after each of the 22 layers (~10 min);
  (2) two ~50M models, same design and text, 4-bit vs 16-bit, error per letter + fact recall (~2 h each, laptop).
  The 2 Dec 50M comparison (NVFP4 base vs Pico design in 8-bit: ~0.4% worse) mixes design and precision.
- **Chat training:** test the learning rate (and the number of steps) first; never copy another model's ratio
  (4 Dec: pico's 1/5 of the main rate made nano forget 8%). Small models will make things up (owner): no
  "can't know" practice.
- **Where to rent (owner, 4 Dec: "fuck nebius man they keep taking it back ... we will need cost effective and fast
  options on vast"):** Vast.ai, not Nebius spot. Verified 8-card on-demand offers on Vast, 4 Dec ~07:50: RTX 5090
  $4.27/h (China; US ones were ~$5.2 on 3 Dec), RTX PRO 6000 Server $10.67-12.80/h (Poland, Oregon, Georgia;
  PCIe 5), RTX PRO 6000 WS $13.34/h, H200 ~$38/h (no NVFP4), B200 $59.61-70/h, B300 $90-100/h. Per card-hour the
  5090 is still the best value; the PRO 6000 (96 GB, same sm_120) only if memory runs short. Re-measure 4-bit vs
  16-bit speed at the 500M's width (at nano's width 4-bit was ~1.5x slower on the 5090). Pick PCIe 5 x16 hosts.
- **Owner's lesson (4 Dec): "as the models get larger we need to think of more situations that they need to be trained
  for".** Write the tests first: list the behaviours (facts short and long, name / maker / size, greetings, thanks,
  sums, code, poems, topic switches, ...), a test for each (research/nano/fact_test.py: 117 facts know / pick / say;
  eval_nano.py: 34 questions + the 34-kind forgetting score), then the practice for each, then let the tests judge.
  Nano's night went the other way round and found the gaps one by one (short answers, size, laptop line).
- **Owner's lesson (4 Dec): "for small models fine tuning them on data that they haven't learnt can confuse them
  and make them give wrong answers".** Matches Gekhman et al. 2024 (EMNLP; new facts in fine-tuning raise made-up
  answers). Seen twice that night: 14 memorised example answers got pasted onto look-alike questions ("Yuri Gagarin"
  for the Moon landing), and fact practice picked by plain familiarity let in facts nano never knew (a French village:
  the wording was predictable, the fact was not). Practice facts must pass a knowledge test on the part that is the
  fact (finetune_nano.facts: the short answer, own question vs a swap question about another subject).
