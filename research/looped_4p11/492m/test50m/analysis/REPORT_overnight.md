# Overnight report, 27-28 Nov

Everything the owner asked for before going to sleep, in order: the two Engram rate 0.011 + weight decay models, workflow 1 (analysis), the extra runs it asked for, workflow 2 (design), and the 3-seed test of the chosen design.

All numbers are from the new tests (evals2). ↑ = higher is better, ↓ = lower is better. Best in a column is bold.

## 1. Timeline

| Time | What | Result |
|---|---|---|
| 27 Nov, evening | 512 + sink + Engram 9.8%, rate 0.011 + weight decay, seeds 1 and 2 | trained and scored |
| 22:36 | 512 + sink + Engram 9.8%, rate 0.11 + weight decay | stopped by the owner's request ("remove the other model test") |
| 22:40-23:27 | 512 + sink + loop-matched Engram 9.8%, seed 1 | trained and scored |
| 23:00-23:30 | Workflow 1 (analysis), 5 agents | done, no errors (`wf1_summary.md`) |
| 23:57-04:35 | The 6 extra runs workflow 1 asked for | all 6 trained and scored, no failures |
| 04:39-05:09 | Workflow 2 (design), 5 agents | done, no errors (`wf2_summary.md`) |
| 05:10- | The chosen design: 3 seeds with notes + 2 partner runs without notes | see section 5 |

GPU heat: the highest reading all night was **88.7 °C** (04:05, during the 2 key/value sets run). It never reached 90 °C. The watchdog never had to stop anything. Mains power the whole night.

## 2. What tonight's extra runs overturned

- **Earlier I said the Engram is the biggest help on facts. That was wrong.** It came from workflow 1 and was not shown beyond luck once the no-Engram control had two seeds:
  - 512 + sink, no Engram, seed 1 and 2: facts seen 166 times **21.7** and **40.0**.
  - 512 + sink + Engram 9.8%, rate 0.11, seed 1 and 2: **56.4** and **31.5**.
  - Seed for seed, the Engram is +34.7 on seed 1 and -8.5 on seed 2.
- **What the Engram does do, on both seeds:**
  - **Fewer confident made-up answers:** 36.9 → 25.8 and 33.4 → 27.2. Both gaps are past the 5.3 luck size.
  - **Better far-back at look back 512:** the far-back average goes 40.7 → 50.3 and 41.7 → 57.1.
- **Earlier I said the sink is the one clear far-back help. That was wrong for look back 512.**
  - Without an Engram, at 512, the sink does not help far-back: 40.7 and 41.7 with the sink, against 43.8 and 51.8 without.
  - Its +17.8 gain was only ever measured at look back 256.
- **Earlier I passed on that a dense feed-forward is a strong lead for note use and made-up answers. That was wrong with the Engram on.**
  - With the Engram, dense gave note just before helps by 23.6, the same as the expert model's seed 1. Its confident made-up answers were 30.5, slightly worse than the expert models' 25.8 and 27.2.
  - Dense did give the best loss (0.7166) and the best far-back 100 (81.1) of all 38 models.
- **Earlier I passed on workflow 1's finding that the models without an Engram are steady between seeds. That was wrong for facts.** The 512 + sink no-Engram control moved 15.3 on the facts average, more than the 9 allowed.

## 3. The 6 extra runs

| Model | Facts seen 166× ↑ | Confident made-up % ↓ | Right with the right note ↑ | Never-seen people right with the note ↑ | Note just before helps by ↑ | Right note made it wrong % ↓ | Copies a wrong note % ↓ | Far-back 100 ↑ | Far-back 400 ↑ | Loss per letter ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 + sink, no Engram, seed 1 | 21.7 | 36.9 | 63.4 | 16.6 | 38.6 | 2.2 | 9.1 | 63.2 | 18.1 | 0.7250 |
| 512 + sink, no Engram, seed 2 | 40.0 | 33.4 | 57.3 | 10.9 | 26.5 | 3.4 | **4.6** | 56.9 | 26.5 | 0.7261 |
| 512 + sink + Engram 9.8%, rate 0.11, dense, seed 1 | 50.5 | 30.5 | 60.8 | 10.8 | 23.6 | 2.6 | 7.3 | **81.1** | 37.2 | **0.7166** |
| 512 + sink + Engram 9.8%, rate 0.11, notes in training, seed 1 | 36.6 | **24.0** | **80.0** | **53.6** | **49.3** | **1.4** | 47.0 | 66.4 | 27.2 | 0.7258 |
| 512 + sink + Engram 9.5%, rate 0.055, 2 key/value sets, seed 2 | 41.7 | 27.4 | 51.2 | 19.6 | 31.8 | 3.3 | 25.1 | 73.0 | 40.0 | 0.7253 |
| 512 + sink + loop-matched Engram 9.8%, seed 2 | 47.4 | 32.9 | 65.3 | 18.6 | 27.9 | 2.5 | 12.0 | 61.0 | 20.7 | 0.7223 |
| *(for comparison)* 512 + sink + Engram 9.8%, rate 0.11, seed 1 | **56.4** | 25.8 | 58.6 | 15.6 | 23.6 | 1.9 | 10.1 | 65.1 | 35.5 | 0.7226 |
| *(for comparison)* 512 + sink + Engram 9.8%, rate 0.11, seed 2 | 31.5 | 27.2 | 63.1 | 23.4 | 38.3 | 3.1 | 9.3 | 71.8 | 42.5 | 0.7240 |
| *(for comparison)* 512 + sink + Engram 9.5%, rate 0.055, 2 key/value sets, seed 1 | 39.9 | 25.8 | 60.6 | 19.6 | 33.1 | 1.7 | 14.6 | 77.7 | **52.4** | 0.7254 |
| *(for comparison)* 512 + sink + loop-matched Engram 9.8%, seed 1 | 39.4 | 28.2 | 64.6 | 17.6 | 30.9 | 2.4 | 15.1 | 74.9 | 37.6 | 0.7236 |

What each run showed:
1. **No Engram (seeds 1 and 2).** See section 2: the facts gain is not shown, but fewer confident made-up answers and better far-back hold on both seeds.
2. **Dense with the Engram.** No note-use gain. It has the best loss and the best far-back 100.
3. **Notes in the training text.** This gave the biggest gain of the night, and of all 38 models, in using a note:
   - never-seen people right with the note: 53.6 against 15.6 and 23.4;
   - right with the right note: 80.0 against 58.6 and 63.1.
   - It also had the fewest confident made-up answers (24.0) and the fewest answers made wrong by a right note (1.4%).
   - **The cost: it copies a wrong note 47% of the time, against about 10%.**
4. **2 key/value sets, seed 2.** The steadiest Engram design on facts: 39.9 and 41.7, only 1.8 apart. But it copies a wrong note more on seed 2 (25.1).
5. **Loop-matched Engram, seed 2.** Nothing beyond luck against the plain Engram. Far-back 400 dropped to 20.7.

## 4. The chosen design (workflow 2)

Workflow 2 had two writers: a best-of-all writer and a steady-first writer. Two skeptics, one checking luck and one checking size at the 500M, both independently chose the best-of-all design. The final pick took it with both skeptics' changes.

**The design: 256 + sink + Engram 6.9% read once + notes in 5% of the training text.**

| Part | Setting | Why (from the evidence) | At the 500M |
|---|---|---|---|
| LoopPack core | 4 loops over 6 stored blocks, one 16-bit number per weight | the owner's design; unchanged | as planned |
| Look back | 256 in local layers + sink + 5 whole-text layers | the sink's gain was measured at 256, not at 512; 256 of 1,024 is the 500M's own quarter | as planned (1,024 of 4,096) |
| Engram | 6.9% of the size count, read once in front of layer 2, rate 0.055, no decay | kept for fewer confident made-up answers, the one Engram gain that held on both seeds; no bigger share or more reads helped beyond luck | 7.0% is the plan's share; the rate must be written as the number 0.055, not 5 × the main rate |
| Experts | 16, 4 used per word piece | dense showed no gain with the Engram on; 1 in 4 is the plan's training saving | as planned |
| Key/value sets | 3 (2 heads per set) | 2 sets (3 heads per set) cannot be built with the 500M's 20 heads | as planned (10 for 20 heads) |
| Notes | 5% of training rows | the only thing that taught the model to use a note | only after the owner's yes (see section 7) and a 120M check |

- **Size count:** 48,907,100 for every run (+0.0% of 48.9M). No code change.
- **New or existing practice:** nothing in it is new (about 1 out of 10). Every part is existing practice. What is new is the combination with LoopPack's packing, which is the owner's own.

**The pass rule, fixed before any result:**
- **A. The gains must show on every seed.** Any miss is a fail.
  - A1. Never-seen people right with the note: at least 35 on each seed, and at least 10 above the same-seed run without notes.
  - A2. Right with the right note: on average at least 9.0 above the runs without notes (7.4 if there are three of them), and no seed below its partner.
  - A3. Confident made-up answers: the 3-seed average at most 30.0, and no seed above 32.0.
- **B. No damage.** A number is flagged if one seed misses its floor or the spread between seeds is too wide.
  - B1. Facts average: at least 15 on every seed; spread at most 25.
  - B2. Far-back average: at least 41 on every seed; spread at most 26.
  - B3. Right note made it wrong: at most 3.8 per 100 on every seed.
  - B4. Confident made-up answers: spread at most 7.
- **Verdict:** PASS if A holds and nothing is flagged. PASS WITH A FLAG if A holds and exactly one number is flagged. FAIL if any part of A misses, or two or more numbers are flagged.

## 5. The 3-seed test

(filled in when the runs finish)

## 6. For the 500M

(from workflow 2, adjusted by the test result; filled in at the end)

## 7. Decisions that are the owner's

1. **Should the model follow a note even when the note is wrong?** A model trained with notes copies a wrong note about half the time (47% in the 512 run), against about 10% without notes. It also follows the owner's rule better: a right note made a right answer wrong only 1.4% of the time, against 1.9-3.1%. Tonight's notes runs are a 50M measurement only. Nothing goes into the 500M text without the owner's yes.
2. Everything else in the 500M plan change list (section 6).

## 8. Files

- `analysis/wf1_summary.md`, `wf1_results.json`: workflow 1.
- `analysis/extra_runs.md` (built by `build_extra_runs.js`): the extra runs.
- `analysis/wf2_summary.md`, `wf2_results.json`: workflow 2.
- `research/492m/test50m/run_sink256_engram_once_notes*.json`, `run_sink_engram_once_s2.json`, `run_sink_engram_once_s3.json`: tonight's design plans.
- The results site (`node dashboard/serve.js`, port 8150): all models, including tonight's.
