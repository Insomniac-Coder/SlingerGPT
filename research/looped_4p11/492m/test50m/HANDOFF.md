# Hand-off: the 50M tests, 27-29 November 2026 (last updated 29 Nov, about 14:45)

For whoever continues this work. Read `NOTE_FOR_FUTURE_AGENTS_2026-11-29.md` in this folder first: it covers how this
session went wrong and how to explain things to this owner. The hand-off before this one (26-27 Nov) is
`HANDOFF_2026-11-27.md`.

## Where things stand

- **No training is running.** Still running in the background since 29 Nov 04:46: the GPU watchdog
  (`work/scratch/tools/watchdog.sh`) and the heat logger (`work/scratch/heatlog.sh`). The results site
  (`node dashboard/serve.js`, port 8150) is also up. Stop them only on the owner's word, and check the bash scripts
  are gone afterwards (`ps -ef`), because a stopped task can leave its script running.
- **The owner called the project dead on 28 Nov,** then kept asking for runs on 29 Nov. Do not start, queue or propose
  anything unless the owner asks.
- **No LoopPack model beats the plain pico-style 50M ("Pico (Gen 1)")** on loss: the best LoopPack is 0.7136, Pico
  0.7026.
- **The open question is the owner's:** how to free LoopPack's 4 loop weights (today tied by the 4+11 slot's shared
  base) without more memory while keeping the loop. The 29 Nov workflow did not answer it (see below).

## Results on the new text (held-out loss per letter, lower is better; facts asked in new words, higher is better)

Seed luck on loss is about 0.0003-0.0006. Every LoopPack row is one seed unless marked.

| Run (save name without `t50_`) | What it is | Loss | Facts in new words | Facts seen 100 times |
|---|---|---|---|---|
| `pico50_text2qa_s1` | Pico (Gen 1), the benchmark | **0.7026** | 5.9% | 7.4% |
| `sink_engram_once_text2qa_s1` | 256 + sink + Engram once 6.9% (workflow 3's pick) | 0.7232 | 1.0% | 1.9% |
| `sink512_engram_share118_lr10_text2qa_s1` | 512 + sink + Engram every loop 11.8%, rate 0.11 | 0.7218 | 0.3% | 0.5% |
| `sink512_engram_share98_loopmatched_text2qa_s1` | 512 + sink + Engram 9.8%, loop-matched | 0.7235 | **5.9%** | **8.8%** |
| `loop14x476_lb256_text2qa_s1` | 14 x 476, look back 256, sink, experts, Engram once | 0.7226 | 0.0% | 0.0% |
| `loop14x476_lb512_engloopmatched_text2qa_s1` | 14 x 476, look back 512, sink, experts, Engram loop-matched | 0.7260 | 2.2% | 3.8% |
| `loop14x476_lb512_engloopmatched_dense_text2qa_s1` | the same, no experts | 0.7161 | 0.7% | 1.3% |
| `loop14x476_whole_engloopmatched_text2qa_s1` | 14 x 476, whole text, no sink, experts, Engram loop-matched | 0.7276 | 0.8% | 0.9% |
| `loop14x476_whole_engloopmatched_dense_ownrates_text2qa_s1` | whole text, no sink, dense, **the owner's rates** (best LoopPack) | **0.7136** | 1.6% | 2.6% |
| `..._dense_ownrates_nofade_cont_text2qa_s1` | owner's rates, no fade, late loops join the main rate | 0.7152 | 0.6% | 1.0% |
| `..._dense_ownrates_looprates_text2qa_s1` | owner's rates + gentle push ×1/1.2/1.5/2 per loop, seed 1 | 0.7168 | 3.7% | 5.4% |
| `..._dense_ownrates_looprates_text2qa_s2` | the same, seed 2 | 0.7171 | 1.7% | 2.7% |
| `..._dense_ownrates_looprates_wdscaled_text2qa_s1` | gentle push + each loop's decay ÷ its push (0.15/0.125/0.10/0.075) | 0.7144 | 1.2% | 1.6% |
| `..._dense_ownrates_looprates_mid_text2qa_s1` | medium push ×1/1.25/1.75/3, decay 0.15 | 0.7174 | 0.2% | 0.4% |
| `loop14x476_lb512_engloopmatched_ownrates_looprates_text2qa_s1` | gentle push + experts 16/4, look back 512, sink | 0.7184 | 0.4% | 0.7% |

(`...` = `loop14x476_whole_engloopmatched`.) Full tables with every measure:
`node research/492m/test50m/analysis/evals3_table.js`, or the results site's "Results table" tab.

**What the 29 Nov runs showed:**
- **Gentle push, both seeds:** loss 0.003 worse than the owner's rates, a real difference. It is also the only setting
  with fewer made-up answers about strangers in both seeds (makes one up 6.3% / 7.4%, holds back 14.8% / 13.8%, against
  10-13% for every other run). Far-back at 100 is worse (23% / 20% against 34%). Facts in new words: 3.7% in seed 1 was
  luck (1.7% in seed 2).
- **Decay ÷ push:** loss 0.7144, nearly the owner's rates. The gentle push's made-up-answer gain is gone.
- **Medium push:** the worst loss of the push runs. A harder push does not help.
- **Experts, look back 512 and sink back on:** loss 0.7184, trains 5 min faster in less memory. The best "question
  words it practised" (78.7%), and far-back at 100 recovers. Strangers: both makes things up (24%) and holds back (23%)
  more often.

The owner's own rates (the 0.7136 run): main matrices 0.0055 / decay 0.15; each loop's changes 0.0055 / 0.15;
word-piece embeddings 0.011 / 0.15; Engram table 0.0055 / none; Engram reader matrices 0.011 / 0.15; Engram reader
scale values 0.011 / none; norms and other small weights 0.011 / none.

## What the models actually write (29 Nov, `work/scratch/show_answers3_out.txt`)

Pico, the owner's-rates run and the gentle push, the same questions to each:
- **Asked in the training's own question words,** they mostly know the facts: Pico 12/12, both LoopPack runs 10/12.
- **Asked in new words** ("By profession, X was a"), all three answer a different attribute ("native of Doivastead")
  with the right fact for the wrong question.
- **After every answer,** all three drift into "Once upon a time, there was a little girl named Lily…".
- **About strangers,** all three make up an answer; none says "I don't know".
- **Writing freely,** all three loop on themselves.

These problems are shared with Pico, so they come from the training text and the model size, not from LoopPack.

## The storage discussion (29 Nov)

- **Counted on the CPU** (`work/scratch/tools/count_stored_cpu.py`): Pico stores 48.9M numbers. LoopPack 14 x 476
  counts 50.3M but stores 23.4M, of which 8.96M are 16-bit slots each holding 4 loop values.
- **The owner rejected the "half the storage" framing:** each slot holds 4 weights at about 4 bits each, and Bonsai
  keeps most of its knowledge at 1.76 bits. "Bits are not the problem."
- **Bonsai research:** PrismML's Ternary Bonsai 2.5 27B, from 24 Nov 2026, is derived from Qwen3.8-27B. It uses
  {-1, 0, +1} × one FP16 scale per 128 weights, with a Hadamard rotation, about 1.76 bits per weight. It is
  2.4 points behind on MMLU-Redux at 27B; the first Ternary Bonsai 8B was 10.4 points behind. The training method isn't
  public: the whitepapers couldn't be read.
- **The owner's position:** the problem is that the 4+11 slot ties the 4 loop weights together. They share one base
  (1 of 4), and each loop has only 11 modifier states around it. The 22 Nov practice-model tests (2+13, and 16
  independent states) tied with 4+11, but that was never tested at 14 x 476.

## 29 Nov: the loop-decoupling workflow

The owner asked: "is there an architectural change that can decouple the 4 weights without taking more memory and while
keeping the loop".
- 18 Opus agents, about 2 h. Report: `research/loop_decouple/REPORT.md`. Data: `phase1_research.json`, `rounds.json` and
  `winners.json` in the same folder.
- **Its pick, EC-M:** each loop rounds on its own grid, and the 4 numbers are packed with an entropy coder (rANS). On the
  0.7136 checkpoint it gave a rounding error of 0.00242 against 0.00349, at 15.97 bits per position on average.
- **The owner's verdict, accepted:** EC-M is file compression, not a 16-bit layout the model can use directly. It must be
  unpacked before the model runs (about 2× the looped part's memory, or decoding on every pass), so it does not meet
  "no more memory". It passed only because Claude wrote the requirement as "16 bits per position", which the agents
  read as an average.
- **What the workflow did find for a fixed 16-bit slot**, measured on the checkpoint:
  - 4+11 is within a few percent of the best rounding error any 16-bit-per-4-loops code could reach.
  - Giving each loop its own 4 bits frees the loops but has 2.4× the rounding error.
  - A learned 4-D codebook keeps the 4 loops chosen together (refuted by both sceptics).
  - Per-loop low-rank add-ons can't carry the loop differences (rank 5 holds only 2-4% of them).
- **Process faults:** round 1's designs skipped the sceptics (a name-matching bug in the script), and research agents
  ran Python on the CPU at the same time, against the one-Python rule.
- **Nothing about EC-M is built, decided or dropped.** That is the owner's call.
- **Explaining EC-M's unpacking (rANS) failed for about four hours.** Before trying again, read the note for future
  agents.

## Known problems (none fixed)

- **The tests barely tell models apart.** "Facts in new words" is 0-6% for every model. "Question words it practised"
  is 63-79%. Several rows are 0 for every model. The "of 100 it knew" rows rest on few questions for LoopPack.
- **Fact scores swing between near-identical runs.** Most LoopPack rows have one seed.
- **Why LoopPack trails Pico on loss has not been found.**

## Not done (only if the owner asks)

- A training run with no rounding at all (the "ceiling"). It needs no code change (`round_from`).
- Tests 2 and 3 of the 14 x 476 set. The "reader question" (per-loop multiplier for the Engram readers). The plan
  `run_loop14x476_whole_engloopmatched_dense_nodecay_text2qa_s1.json`.

## How a test is run on the laptop

- **One GPU job and one Python program at a time.** Check `tasklist | grep -i python` first.
- **Run a plan:** `bash work/scratch/run_queue.sh TAG PLAN [PLAN ...] >> work/scratch/newtests.log 2>&1` (PLAN = the
  plan file name without `run_` and `.json`). It does a CPU check, the leak check, waits for mains, trains, runs
  `evals3` and refreshes the site. A STOP file `research/nls/STOP` stops it before the next step.
- **Before every new kind of change, a CPU check** in `work/scratch/tools/check_*_cpu.py`. The latest are
  `check_loop_wd_cpu.py`, `check_loop_mid_cpu.py` and `check_experts_back_cpu.py`.
- **Watchdog on** for every run: it stops Python at 95 C, under 4 GB free memory, or under 10 GB free on C:. Report heat
  highs from 87 C. On 29 Nov runs peaked at 88-89 C.
- **Mains power only.** Stop a run by killing the script first, then Python, and check both are gone.
- **The results site:** a new run needs a line in `RUNS` in `dashboard/update.js` and a name in `HEAD` in
  `dashboard/measures3.js`.
- A 14 x 476 run takes about 42-47 min to train and 4 min to test. Progress lines appear every 200 steps in
  `run_<PLAN>_queue.log`.

## How the owner wants results, updates and explanations

- **Results:** one table. The rows are the measures (bold name, ↑ or ↓), the columns are the models with full names,
  and only a single best is bold. Same rows every time (`dashboard/measures3.js`).
- **Updates during a run:** the same layout every time: the step and time, the run side by side with what it's compared
  against, heat, and the finish time.
- **Explanations:** see the note for future agents, section 3. One fixed example, one name per thing, every word
  defined first, tables labelled, made-up numbers marked, the exact question answered, gaps rebuilt into the whole
  explanation rather than patched.
- **Rules from the owner:**
  - Do nothing without permission and an explanation. Don't suggest anything unless asked. Questions are not
    instructions.
  - Never decide what is useful or dropped. Don't assume.
  - Get a yes before any workflow or agent fan-out. No subagents when the owner says so.
  - No notes or memory without permission. No visuals.
  - Never print keys, tokens or `secrets.txt`.
  - If a result overturns something said earlier, start with "Earlier I said X, that was wrong".

## Code changes

- 27-28 Nov: `audit/fixes.md`, section 34, items 1-15.
- 29 Nov: items 16-20:
  - the results site counts only a run's latest attempt;
  - `loop_wd_scaled` in `loopslot5.py`;
  - the medium-push, seed-2 and experts-back plans.
- Backups are in `work/fixes_backup/` (the `before_*` folders).
