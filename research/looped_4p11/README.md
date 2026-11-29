# The 4+11 looped design: the 50M tests (November 2026)

A research snapshot, separate from SlingerGPT pico and the 492M pipeline (whose files in `research/` are untouched).
It is the working copy of the files behind the 4+11 looped design, laid out as in the project's own `research/`
folder, so `arch.py` here is the 4+11 version and not pico's.

**The design:** 22 layers of 1,280 for the full model; layers 2-21 are 5 stored blocks run 4 times. Each stored weight
is a 16-bit "4+11 slot" that holds a weight for all 4 loops (1 of 4 base values the loops share, plus 1 of 11
modifiers per loop), so 4 bits per weight. 16 experts per layer, 4 used per word piece; 17 local and 5 whole-text
layers. 500,623,544 weights counted once per loop, 198,338,744 stored. See `492m/LOOPED_4P11_DESIGN.md`.

**The tests** run a 48.9M version of it (26 layers of 384) on a laptop GPU: experts, exact copies, local layers and
the attention sink, and an Engram lookup memory at the same parameter count. Since 29 November it also holds the
LoopPack 14 × 476 runs on the new text, the newer scoring (`evals3.py`), and a test of the owner's 16-bit packing in
place of 4+11. Start with:

| File | What it is |
|---|---|
| `492m/test50m/HANDOFF.md` | where the work stands, what waits, how a test is run |
| `492m/test50m/HANDOFF_2026-11-27.md` | the notes from 27 Nov |
| `492m/test50m/results_pack16.md` | the owner's 16-bit packing against 4+11 and Pico (latest) |
| `492m/test50m/results_pico_512_tweaks.md` | the pico-style 50M (512 + sink + Engram every loop) and three tweaks, 26-27 Nov |
| `492m/test50m/evals3.py`, `evals3.jsonl` | the newer scoring and every run's scores (`evals2.*`, `evals.jsonl`: the older ones) |
| `492m/test50m/analysis/` | the 27-28 Nov overnight report, the extra runs, the workflow summaries, the results pack (`pack/`) and code drafts (`wf4_drafts/`, not run) |
| `dashboard/` | the local results site (`index.html`; `update.js` rebuilds `data/` from the runs) |
| `492m/test50m/results_engram_equal.md` | the Engram test at the same size |
| `492m/test50m/results_overnight.md` | local layers, the sink, and the luck between seeds |
| `492m/test50m/results_by_test.md`, `results_full_table.md` | every score of the earlier runs |
| `492m/test50m/audit/fixes.md` | every code change, with measurements |
| `492m/test50m/run_*.json` | the run plans |
| `nls/nls_lab.py`, `nls/facts.py`, `nls/mech/` | the training harness, the facts quiz, the looped model (`loopslot5.py`) |
| `tools/` | helpers: size checks, timing, the results tables, the watchdog, the CPU checks run before each test (`check_*_cpu.py`) and the run scripts (`run_queue.sh`) |

Not included: trained models, training text, run logs, the per-question score files (`evals2_q/`, `evals3_q/`). The scripts expect to sit in a project's `research/` folder
(their paths are relative to it, and some helpers in `tools/` use the original machine's paths).
