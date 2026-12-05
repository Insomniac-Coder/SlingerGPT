# SlingerGPT nano: the training side (2 Dec 2026, helper 2 "training")

Plan: research/nano/PLAN.md. Cloud test steps: research/nano/CLOUD_TEST.md. This file: what the training code does,
how to run it on the server, and what was checked on the laptop.

## Files

| File | What |
|---|---|
| research/nano/train_nano.py | pretraining, one card or several (torchrun); from research/train_150m.py |
| research/nano/plan_nano.json | the model and run (201.54M trained weights, 15B pieces, 32 rows of 2,048 per card) |
| research/nano/check_nvfp4_nano.py | the 4-bit conversion and multiply at nano's sizes against torchao / exact maths |
| research/nano/finetune_nano.py | the conversation fine-tune (the 97M's chat2 recipe, nano's identity answers) |
| research/finetune_slinger.py | one change: the piece list is a module setting (TOKENIZER), the 97M's behaviour unchanged |
| research/nls/nls_lab.py | one change: no wait per update in the main loop (checked, see below) |

## How train_nano.py runs on several cards

- torchrun starts one process per card; NCCL on Linux (gloo on Windows, laptop checks only). Without torchrun: one
  card, no process group (the laptop).
- Every card builds the same model from the same seed; a checksum of every weight and saved buffer is compared across
  the cards at the start, every `--check-every` updates (100), at every save and at the end. A difference stops the run.
- Text: each source's train.bin is cut into one stretch per card; a card draws its windows at random inside its own
  stretch (its own random generator, seed 2024 + seed + 1000 x card). The cards never read the same text. Held-out
  windows are the same on every card.
- Gradients: after the update's backward passes (outside the recorded CUDA graphs) every gradient is averaged over the
  cards (nls/mech/replicas.average_gradients: large ones one all-reduce each, small ones packed into one), then
  clipping and the optimiser steps run on every card on identical numbers (FastMuon, AdamW), so the weights stay
  identical without sending them.
- 4-bit random rounding: each card's seed is offset by card x 2^28 (only the low 32 bits are used), so the cards draw
  different numbers (one card would also draw new ones for every part of a batch).
- Card 0 alone writes the log, checkpoints and copies. A checkpoint holds every card's data position and rounding seed
  and the number of cards; `train` carries on exactly with the same number of cards (another number is refused).
- Stop requests (the `pause` file, Ctrl+C / SIGTERM / SIGHUP on any card) and a non-finite loss on any card are agreed
  by all cards every 10 updates, at every score check and before every save or copy (one tiny all-reduce, which waits
  for the cards). Between those points nothing waits for the GPU.
- Heat and mains rules only on the laptop (Windows). On the server every card's temperature, power and clock go into
  the log at the start and at every score check, with a warning at 90 C or more; no waits.

## Server commands (8x B200; after research/nano/server_setup.sh)

    source /data/env.sh          # venv, TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR on the data disk,
                                 # NCCL_NVLS_ENABLE=0, PYTHONIOENCODING=utf-8
    cd /data/llm-demo
    python -P research/nano/check_nvfp4_nano.py                      # the 4-bit check on sm_100 (needs torchao)
    T="torchrun --standalone --nproc_per_node 8 research/nano/train_nano.py"
    A="--data /data/nano --out /data/runs --log-folder /data/runs/logs --name nano_test"
    $T build $A                    # compiles and times everything; rerun until "build done" (fresh compiles crash often)
    $T train $A --stop-after 200 --every 50       # the test run: saves and stops at update 200
    python research/nano/train_nano.py pause --name nano_test --out /data/runs     # from another shell: save and stop
    $T train $A                    # carries on exactly from the checkpoint
    python research/nano/train_nano.py status --name nano_test --log-folder /data/runs/logs

Run inside tmux (a lost login must not stop the run). Learning-rate trials: copies of plan_nano.json with another
"lr", each with its own `--name` (the plan is read at every start; one `build` per shape covers all rates: the rate is
not part of the compiled code). The text folder must be prepared with nano's 16,384-piece list (research/nano/
prepare_nano.py); train_nano refuses text whose list is larger than the model's.

## Fine-tune (after the pretraining)

    C:\Python314\python.exe -P research/nano/finetune_nano.py data      # practice files (needs pyarrow and data/raw_slinger)
    python -P research/nano/finetune_nano.py train --base <pretrained name>   # one GPU, 2,000 steps x 65,536 pieces

## Laptop checks (RTX 5070 Ti laptop, sm_120, PyTorch 2.14.1)

### 4-bit at nano's sizes (research/nano/check_nvfp4_nano.py, 16,384 positions): ALL OK

For qkv 2,304 x 768, o 768 x 768, up 3,968 x 768 and down 768 x 1,984: the converter equals torchao bit for bit
(weight, transposed weight, input, output gradient); the 4 loops in one call equal one by one; the both-forms converter
equals quant(x) and quant(x^T); 4-bit forward vs de-converted reference 1.66e-3 (vs exact 32-bit 0.134); input /
weight gradient vs exact 0.156-0.163 / 0.160-0.170 (average of 8: 0.107-0.109); compiled forward + backward and 37
rows OK. Forward + backward ms (16-bit | NVFP4): qkv 4.47 | 1.85, o 1.68 | 0.96, up 8.06 | 2.61, down 4.39 | 1.69.
1,984 (62 x 32, 124 blocks of 16, rows padded to 2,048 in the transposed copy) works.

### No wait per update (job 4): kept out of nls_lab.py and train_nano.py

The NVFP4 new base plan (53M), `nls_lab.py build` (warm cache, clean, 55 s), then 200 updates (stop_at 200 of the
8,000-step schedule, no save; records chk_wait_removal_* in research/nls/logs/runs.jsonl), without and with the wait,
alternating, each started under 60 C:

| Run | Training loss per letter at 200 | Held-out per letter at 200 | Pieces/s |
|---|---|---|---|
| no wait 1 | 1.0862 | 1.1810 | 116,697 |
| wait 1 | 1.0829 | 1.1796 | 115,158 |
| no wait 2 | 1.0834 | 1.1810 | 115,638 |
| wait 2 | 1.0822 | 1.1806 | 115,235 |

Clean (no crash, no error), losses within run-to-run noise (this model is not bit-repeatable: the Engram table's
gradient adds with atomics; the morning s1 run had 1.0848 at 200). Gain: 116,168 against 115,197 pieces/s = +0.8%
(about 2.4 ms of 282 ms per update). Against the 16:55 loss check (111,911, 800 updates, hotter card): +3.8%, but that
compares different conditions; the same-conditions number is +0.8%. The waits inside the warm-up stay.
(Timed before the HOLD_CPU rule existed, so not under the hold; each run started with no other Python running.)

### train_nano.py, one card, nano's real shape (4 rows of 2,048 per update, accum 4 = 1 row per pass)

Text: two "sources" cut from data/pieces1g/bpe4096 (10M pieces each, 4,096-piece list in a 16,384-piece model), in a
scratch folder (deleted). All runs without the per-update wait.

- `build`: fresh compile of the new shape, clean on the first try, 4.8 min; 201,535,752 trained weights (= PLAN's
  201.54M); peak 3.81 GB.
- Speed and memory: 18,600-20,400 pieces/s once warm (0.40-0.44 s per update of 8,192 pieces); peak 3.95 GB.
  Start-up (warm-up passes on the built cache) about 1 min; the first 5 updates are slower (graphs recorded).
  With 1 row per update (accum 1): 9,490 pieces/s, peak 3.81 GB: about 0.11 s of every update is fixed cost (the
  4-bit conversion of all weights, the optimiser steps), which 32 rows per card on the server spread thin.
  Timings under work/scratch/HOLD_CPU (part A); the first run's start overlapped the text helper's `cut` job
  (12 processes), the later runs had no other Python running; the speeds agree.
- Pause and exact resume: a run stopped at 30 and carried on to 60 gave the same held-out and training losses to all 4
  printed decimals at 35-60 as the uninterrupted run; a second uninterrupted run was identical too.
- accum 1 (the server plan's setting) runs clean (40 updates).

### Two processes (gloo) on the one card: the multi-card code path

A narrow copy of the plan (width 256, 4 heads, ffn 672, Engram 4,099 slots; 23.8M weights; 2 rows per card, accum 1,
CUDA graphs on), two ranks started as torchrun starts them (RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR/PORT).
- Reference to 40, and a run paused at 20 and carried on to 40: identical losses at 30 and 40; the checksum across
  the ranks passed every 10 updates, at every save and at the end (the ranks read different text, so without the
  gradient averaging they would differ).
- Windows-only problems met (none on the server's path): torchrun's own stores need libuv, which this PyTorch build
  lacks (the ranks were started by hand); gloo here crashes on GPU tensors (a probe segfaulted), so with gloo every
  all-reduce goes through a processor copy (train_nano patches dist.all_reduce for gloo only); Inductor on Windows
  overwrites an existing cache file in place (shutil.copy2; Linux renames atomically), so two processes compiling
  the same code read half-written files (4 of 4 two-rank builds failed so): the cache was filled by one process
  first, then the two-rank build and runs were clean.

### Pause command, fine-tune

- `pause` during a run (asked after update 20, scores every 5): saved and stopped at 25, the next agreement point.
- finetune_nano.py `check` (processor): 300 who-are-you chats and 2 hand-made chats built with data/nano/tokenizer.json
  read back right (pieces < 16,384, marks = Assistant replies + end-of-text, answers say "SlingerGPT nano", "about 200
  million weights", "trained from scratch", never "single laptop" / "one laptop" / "97 million").
- finetune_nano.py `train` smoke test: a 3-update nano model from train_nano.py, then 6 steps (1 row x accum 2, who +
  scratch general/plain text): clean, rate 0.0022 (0.2 x 0.011), loss down, copies at 3 and 6 with the tokenizer.

### Laptop speed with bigger chunks (main session, 2 Dec ~22:05-22:20, owner: "measure the laptop speed with bigger chunks")

32 rows of 2,048 per update (65,536 pieces, as Pico's updates), scratch text from data/pieces1g/bpe4096, fresh cache:
- 2 rows per pass (accum 16): build crashed once (the known warm-up crash), clean on the retry; **34,647 / 36,070 /
  36,039 pieces/s** at updates 20/40/60, peak 5.12 GB, card 73-81 C (log: work/scratch/nano_speed_r32_a16.log).
  15B pieces at ~36,000/s = ~4.8 days of training (plus the 20-min rests: ~5.6 days).
- 4 rows per pass (accum 8): build clean, training OUT OF MEMORY (7.88 GB allowed = train_nano's 75% cap with CUDA
  graphs; 4.41 GB in the graphs' pools). 8 rows per pass therefore not tried.
- Baseline (training helper): 1 row per pass, 4 rows per update: 18,600-20,400 pieces/s.

## Not checkable on the laptop (the server test must show it)

- sm_100: the FP4 multiply (cuBLAS), the Triton converters and rounding, FlexAttention, Inductor's kernels on B200;
  run check_nvfp4_nano.py first.
- NCCL, torchrun, 8 processes compiling into one cache (Linux renames atomically, so the Windows race above should not
  happen; rerun `build` if it dies), the gradient all-reduce's cost, the speed with 32 rows per card.
- Memory with 32 rows per card and accum 1 (the laptop measured 1-row passes only: 3.8-3.95 GB in all); if it does not
  fit, raise "accum" in plan_nano.json (same maths; a new shape, so `build` again).
- Whether the warm-up crash (compiled code unloaded after graphs were recorded) happens on sm_100 as on the laptop.

## Open questions for the owner

1. Learning rate: plan_nano.json keeps the 53M's 0.011; CLOUD_TEST.md plans trials at 0.011 / 0.0078 / 0.0055.
2. accum 1 (32 rows in one pass) for the server: fastest if it fits; untested at that size.
3. Fine-tune rate: 0.2 x the pretraining rate (the 97M's ratio 0.0004 / 0.002), i.e. 0.0022 at 0.011; or the 97M's
   0.0004 as a number?
4. Fine-tune "general" and "plain" text mapped to nano's sources: fineweb_best + cosmopedia; finewiki, simplewiki,
   soda, finemath4, worked (Orca-Math is in worked).
5. The chat page's hidden System line stays the 97M's ("You are SlingerGPT, a small, friendly AI assistant."), as
   asked ("everything else as the 97M's"); "SlingerGPT nano" there too?
6. The fine-tune runs on one GPU (131M pieces) with a fresh compile and no CUDA graphs (no build step needed: the
   crash needs recorded graphs); on the server it could use one B200 for ~10-20 min.
