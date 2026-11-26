# Overnight tests, 25-26 November 2026

> **Correction (26 Nov, later):** the Engram runs below (whole-text + Engram once, and every later Engram run of that
> morning) carried the 500M plan's Engram, 33.9M weights, **on top of** the 48.9M model. The owner ruled them
> invalid: an Engram run must have the same parameter count. The Engram test was run again at the same size; its
> results are in `results_engram_equal.md`. The other runs here (whole text, look back 256 and 512, the sink) stand.

Written by Claude while the owner sleeps. Every run is the 50M model on the laptop, one at a time. Each run is scored
the same way as the earlier runs: loss on unseen text, near/far loss, the far-back quiz, and the facts quiz.

## Order

1. **The owner's three local-attention runs again, with seed 2.** Seed 2 means different random starting numbers;
   everything else is the same as the seed-1 runs.
   - the model where every layer sees the whole text (`run_B2_s2.json`);
   - local layers looking back 256 (`run_C_s2.json`);
   - local layers looking back 512 (`run_C2_s2.json`).
2. **The attention sink** (`run_D.json`): the look-back 256 model plus the sink.
3. **Engram, two runs**, on the model chosen by the rule below:
   - Engram once, in front of layer 2;
   - Engram inside layer 2, used in every loop.

## The owner's rule for the Engram runs' model, written down before any seed-2 result is seen

"If 512 still seems problematic then go for whole text." Look-back 512 counts as still problematic if, on facts seen
166 times, it scores lower than the whole-text model **with both seeds**, by more than the gap between the two
whole-text runs (seed 1 against seed 2). That gap is the measured size of luck.

## Stop rule

If anything is not right at any point (the agent's report fails a check, a run crashes, a score is missing or broken,
the watchdog has to stop Python), it is noted here, nothing more is run, and the laptop is hibernated. If everything
goes well, the results are noted here and the laptop is hibernated.

## Log

### 26 Nov, about 00:40: the agent's report, checked point by point

Its full report is in `audit/fixes.md`, section 31. Every pass condition it was given is met:

| What it had to do | Met? |
|---|---|
| Find exactly what makes repeated runs differ, with evidence | Yes: (1) the word-piece table's learning step adds in a random order; (2) the whole-text layers' attention routine (cuDNN) changes single numbers at random, at every text length; (3) a new one: an emptied compile cache can pick different tile sizes |
| Make a whole update repeat exactly, 10 of 10, in 4 settings, inside one program and between separate programs | Yes, 10 of 10 everywhere |
| Show that these causes explain the earlier test (443, 179, 74 of 444) | Yes for 443 and 179; 74 shown to be the same kind, not re-run exactly |
| Measure the cost of each fix | Yes (below) |
| Say exactly how the attention fix works, measure it on long texts, look for a cheaper way | Yes: it moves those layers to the other attention routine (FlexAttention); 13 tile settings and 3 options tried, none cheaper |
| The split gradient work: find where the gain went, fix it, keep it only if training is faster | Yes: the adding-up of the split pieces ate the gain; now the split is used only where it pays (whole-text model, 0.4% faster per update) |
| All checks pass on the final code | Yes: 18 GPU jobs, 8 repeat jobs, 12 CPU jobs |

**Correction to what I (Claude) told the owner earlier.** I read the agent's timing labels the wrong way round.
The attention fix does **not** cost 2.8% at 1,024 word pieces and does **not** make long texts faster. The truth, on a
whole update of the whole-text model (all 26 layers use this attention, the worst case):

| Text length | The attention fix |
|---|---|
| 1,024 | 2.7% **faster** |
| 2,048 | 0.7% slower |
| 4,096 | 4.0% slower |
| 16,384 | 14.3% slower |

For the 500M, with only 5 of its 22 layers using this attention, the agent expects roughly a fifth of these gaps
(an estimate, not measured). There was also no contradiction between the attention-alone and whole-update timings;
that was the same misreading.

**For the owner to decide (nothing changed):**
- The third cause, an emptied compile cache, has a switch (`TORCHINDUCTOR_DETERMINISTIC=1`). It costs 1.1-1.8% and is
  off. It only matters if a run must repeat exactly after the cache folder is emptied, or on another machine.

**Small things not right, noted as asked:**
- The agent twice broke the one-Python-at-a-time rule: an idle Python program sat beside a job for about 20 minutes, and
  a one-second one ran once. Neither used the GPU, and no harm came of it.
- The repeat test covers all 4 loops on, not 1-3 loops or the moments loops switch on.

None of these touches the code the tests run on, so the tests go ahead.

**What differs from the seed-1 runs besides the seed:** the seed-2 runs use today's code, with all the speed changes
and the two repeat fixes (the same maths, but rounding can land differently). So seed 1 against seed 2 measures luck
plus that rounding difference.

### 26 Nov 00:43: the runs start

Part 1 (the three seed-2 runs, then the sink run) started at 00:43:54, through `work/scratch/overnight1.sh`.

### 01:24: run 1 of 6 done: the whole-text model, seed 2

- Finished normally. Training took 2,046 s (34.1 min; the seed-1 run took 2,301 s). Start to finish was 2,404 s
  (40 min). The hottest point was 88 C.
- Facts seen 166 times: **47.8%** right. The seed-1 run got 41.9%, so luck alone moved this score by **5.9 points**.
  (Full table at the end.)

### 02:04: run 2 of 6 done: local layers looking back 256, seed 2

- Finished normally. Training took 2,070 s (34.5 min). Start to finish was 2,396 s. The hottest point was 87 C.
- **Facts seen 166 times: 19.1% right.** That's a big drop: the seed-1 run got 38.9%, and the whole-text model with
  seed 2 got 47.8%.
- Being able to tell seen facts from never-seen ones dropped to 0.517, close to the 0.5 of pure guessing.
- Everything else is normal or better: loss per letter 0.7265, far-back quiz 75.0% at 100 back and 29.7% at 400 back.
  So the model reads text fine; only stored facts dropped.
- I checked whether the score could be broken (the stop rule). It's computed the same way as every other run, and the
  rest of the model is healthy, so it counts as a result, not a fault. The runs carry on.

### 02:45: run 3 of 6 done: local layers looking back 512, seed 2

- Finished normally. Training took 2,134 s (35.6 min). Start to finish was 2,436 s. The hottest point was 87 C.
- Facts seen 166 times: **30.1%** right (seed 1: 35.4%).
- Far-back quiz: 75.7% at 100 back, 31.3% at 400 back, 6.3% at 900 back.

### The Engram decision, by the rule written down before the results

| Facts seen 166 times | Seed 1 | Seed 2 |
|---|---|---|
| Whole-text model | 41.9% | 47.8% |
| Look-back 512 | 35.4% | 30.1% |
| Look-back 512's shortfall | 6.5 points | 17.7 points |

- **The size of luck:** the gap between the two whole-text runs is 5.9 points.
- **The test:** look-back 512 is lower with both seeds (by 6.5 and 17.7 points), and both shortfalls are bigger than 5.9.
- **So look-back 512 is still problematic,** and the two Engram runs are built on the **whole-text model**.

### 03:26: run 4 of 6 done: the attention sink (look-back 256 plus the sink, seed 1)

- Finished normally. Training took 2,074 s (34.6 min). Start to finish was 2,416 s. The hottest point was 86 C.
- **The best scores of any run so far on almost everything:**
  - loss per letter 0.7246;
  - far-back quiz 87.3% at 100 back and 42.0% at 400 back;
  - facts seen 166 times 45.5%;
  - telling seen facts from never-seen ones 0.638.
- Caution: its closest comparison, look-back 256 with seed 1, ran on the old code, so the sink's own effect is mixed
  with the code changes. Look-back 256 has a seed-2 run on today's code, but that's a different seed.

### 03:26: part 2 starts (the two Engram runs)

**Seed for the Engram runs:** seed 2. The whole-text model with seed 2 (run 1 tonight) is the only whole-text run made
on today's code, so seed 2 lets each Engram run differ from it in exactly one thing: the Engram.

### 04:09: STOPPED after run 5 of 6. Something was not right, so the last run was not started and the laptop was hibernated.

**What went wrong:** run 5 (Engram once, in front of layer 2) trained normally. But the extra scoring script,
`test50m/evals.py`, couldn't load the saved model:
- Its `load()` function builds the model with the Engram switched off (line 47 removes the Engram setting, and line 48
  sets `engram=()`). It was written before any Engram run existed.
- So the saved Engram weights didn't fit ("Unexpected key(s) in state_dict: engram.1....") and the script stopped.
- **Missing for run 5:** near/far loss and the far-back quiz.
- **Not missing:** the loss and the facts quiz, which are scored inside training.
- **Run 6** (Engram in every loop) was not started, as the stop rule says.
- **The fix is small:** let `evals.py` build the model with the saved run's Engram settings. Not done, waiting for the
  owner.

**Run 5's results** (whole-text model + Engram once, seed 2; compare with run 1, the same model and seed without Engram):
- Training took 2,100 s (35 min), start to finish 2,515 s. The hottest point was 86 C.
- **Loss per letter 0.7184**, the best of any run (run 1: 0.7299).
- **Facts seen 166 times, asked in new wording: 26.2%** (run 1: 47.8%).
- **The same facts asked in a familiar wording: 53.1%** (run 1: 7.8%). "Familiar wording" means the question ends with
  the same last words as a training sentence. Engram looks things up by the last few words, so it does very well
  there, and much worse when the question is worded differently.
- Telling seen facts from never-seen ones: 0.570 (run 1: 0.625).

## All results so far

Every number is from one run. "Seed 1" runs used the old code (24-25 Nov) and "seed 2" runs today's code.

| Run | Loss per letter (lower is better) | Near / far loss (lower is better) | Far-back quiz 100 / 400 / 900 back (chance 6.25%) | Facts seen 166 / 50 / 27 times, new wording | Seen vs never (0.5 = can't tell) | Training time |
|---|---|---|---|---|---|---|
| Whole-text, seed 1 | 0.7305 | 2.5481 / 2.4074 | 72.3% / 20.0% / 4.3% | 41.9% / 34.8% / 27.8% | 0.609 | 2,301 s |
| Whole-text, seed 2 | 0.7299 | 2.5481 / 2.4050 | 73.3% / 23.3% / 5.3% | 47.8% / 36.2% / 28.9% | 0.625 | 2,046 s |
| Look-back 256, seed 1 | 0.7267 | 2.5379 / 2.3942 | 75.3% / 28.3% / 5.0% | 38.9% / 31.5% / 27.2% | 0.586 | 2,347 s |
| Look-back 256, seed 2 | 0.7265 | 2.5339 / 2.3944 | 75.0% / 29.7% / 5.0% | **19.1% / 12.9% / 9.8%** | 0.517 | 2,070 s |
| Look-back 512, seed 1 | 0.7271 | 2.5356 / 2.3967 | 82.7% / 31.7% / 8.7% | 35.4% / 27.7% / 23.3% | 0.576 | 2,323 s |
| Look-back 512, seed 2 | 0.7283 | 2.5400 / 2.4008 | 75.7% / 31.3% / 6.3% | 30.1% / 24.6% / 18.7% | 0.548 | 2,134 s |
| Look-back 256 + sink, seed 1 | **0.7246** | **2.5255 / 2.3891** | **87.3% / 42.0%** / 6.3% | 45.5% / 36.2% / 28.9% | **0.638** | 2,074 s |
| Whole-text + Engram once, seed 2 | **0.7184** | not scored | not scored | 26.2% / 15.7% / 10.7% (familiar wording: 53.1% / 31.9% / 19.4%) | 0.570 | 2,100 s |
| Whole-text + Engram every loop | not run | | | | | |

## What it shows (one run each, so read with care)

1. **Luck is large on the facts quiz.** The same whole-text model moved by 5.9 points between seeds (41.9% to
   47.8%). Gaps smaller than about 6 points on facts can't be trusted from one run per side.
2. **Local layers without the sink cost facts, with both seeds.** Look-back 256 fell to 19.1% with seed 2, and
   look-back 512 sat below the whole-text model with both seeds. In return they read better (far-back quiz).
3. **Local layers with the sink** scored the best or near-best on everything, facts included (45.5%). The sink run has
   only one seed, and it ran on today's code while its seed-1 comparison ran on the old code. It needs a second seed
   before anyone trusts it.
4. **Engram once** predicts text best (loss 0.7184), but answers facts much worse unless the question is worded like
   the training text. Its far-back scores are missing (see the stop above).
5. **Today's code trains about 10% faster than the seed-1 runs** (whole-text model: 2,046 s against 2,301 s).

## Hibernation

The laptop was hibernated at the end of this note, as the owner asked.
