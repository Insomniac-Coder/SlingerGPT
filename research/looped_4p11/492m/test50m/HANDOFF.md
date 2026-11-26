# Hand-off: the 50M tests of the 4+11 looped design, end of 26 November 2026

For whoever continues this work. Nothing is running or queued. Every test below is done unless it says otherwise.

## Where things stand

The 50M practice model (`../LOOPED_4P11_DESIGN.md`, section 9) is 48,906,880 weights counted like the 500M (each
looped block once per loop). The training program reports 59.7M because it also counts the shared shadows, which
exist only while training.

| Test | Result file | State |
|---|---|---|
| Experts, exact copies | `results_by_test.md` | done; exact copies out (owner) |
| Local layers (whole text / look back 256 / 512), 2 seeds each | `results_overnight.md` | done |
| The attention sink (look back 256 + sink), 1 seed | `results_overnight.md` | done |
| Engram at the same size (4 runs) | `results_engram_equal.md` | done |
| Engram runs of the morning of 26 Nov (33.9M on top) | `results_overnight.md` | **invalid** (owner) |

**The owner's view (26 Nov, evening):** two contenders with opposite strengths, no decision yet:
- **whole text + Engram once:** the only run good in training wording (50.7%); weak at reading back (16.3% at 400 back);
- **256 + sink + Engram every loop:** best on facts (60.8% at 166 times seen) and seen vs never seen (0.680); training
  wording near guessing (9.9%, "a pain point"); weaker at reading back (27.3% at 400 back).

## Waiting for the owner's word

1. **The pico-style 50M** (`run_pico50.json`), prepared and **not run** ("don't run it until I tell you"). SlingerGPT
   pico's design at the test size, to see whether the 4+11 design is better than what exists: 13 layers x 512, 8 full
   heads of 64, SwiGLU 1,408, Engram 8,647 rows (10.1%), all global, no loops or experts, 48,901,504 weights. 8-bit
   block multiplies, 16-bit weights (owner: fine with the comparison). Peak rate 0.002 and weight decay 0.1 (pico's);
   everything else as the 4+11 runs. Closest 4+11 twin: whole text + Engram once (same size, seed 2). To run, from
   `D:\Code_secondary\llm-demo`, watchdog on, one Python at a time:
   - `python -P work/scratch/tools/check_pico_cpu.py` (size and 8-bit layers; must print ALL OK; the 48,901,504 is
     worked out by hand and not yet checked);
   - `python -P research/nls/nls_lab.py queue research/492m/test50m/run_pico50.json` (about 1 hour, a guess);
   - `python -P work/scratch/evals_capped.py t50_pico50`.
2. **Maybe 512 + sink + Engram every loop** (owner: "I might throw in"). Not prepared.
3. **Open problem:** training wording near guessing without Engram and on 256 + sink; job near guessing in every run.
   Cause unknown (`results_engram_equal.md`).
4. **Older open items:** a second seed for 256 + sink; the multi-GPU phase (after the speed report); the `cuda_graphs`
   switch in the plans (4 chunks); `TORCHINDUCTOR_DETERMINISTIC` (+1.1-1.8%).

## How a test is run on the laptop

- **One GPU job and one Python program at a time.** Check `tasklist | grep -i python` first.
- **Watchdog on** for every run: `bash work/scratch/tools/watchdog.sh` in the background (kills Python at 95 C, under
  4 GB free memory, under 10 GB free on C:). Report heat highs from 87 C, and every 5 minutes at 90 C or above.
- **Mains power only.** On battery the laptop sleeps when idle and the run pauses (26 Nov, 10:08 to 15:19). A run
  script should wait for mains before each run (`work/scratch/engram_equal.sh` shows how).
- **Stopping:** a stopped background task can leave its bash script and Python running on Windows. Kill the script
  first, then Python, and check both are gone.
- **Train** `python -P research/nls/nls_lab.py queue research/492m/test50m/<plan>.json`; **score**
  `python -P work/scratch/evals_capped.py <save name>`; **table** `node work/scratch/tools/c_table.js <save names>`
  (reads `research/nls/logs/runs.jsonl` and `evals.jsonl`; Node, so it can run while a Python job trains).
- Compile caches: `work/cache`. Models: `models/<save name>.pt`.

## How the owner wants results

One table per test, the runs side by side, the same rows every time (loss, near and far loss, far-back quiz at 100,
400 and 900 back, facts seen 166 / 50 / 27 times, training wording, seen vs never seen, training time, memory), the
best in bold, then short "What it shows" and "How sure". Full run names, no letters. Explain a term the first time
it is used, and keep the same words afterwards. No combined jumbo tables.

## Changes made on 26 November

`audit/fixes.md`, section 32: `evals.py` (the run's own Engram; plain models), `nls/mech/base.py` `make()` (8-bit
when `fp8` is set), the four equal-size Engram plans, `run_pico50.json`. Backups in `work/fixes_backup/`. Helper
scripts in `work/scratch/tools/`.
