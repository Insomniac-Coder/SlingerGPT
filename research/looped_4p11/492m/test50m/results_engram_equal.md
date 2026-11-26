# The Engram test at the same size, 26 November 2026

The 50M practice model of the 4+11 looped design (`../LOOPED_4P11_DESIGN.md`, test 4 of section 9), trained on the
laptop one run at a time. Every run: the same text and 262 million word pieces (8,000 updates of 32 windows of
1,024), the facts mixed in at 10%, the same quizzes.

## The owner's rule for these runs

An Engram run must have **the same parameter count** as the run without it. The Engram's numbers are taken out of
the model, not added on top.

- The models without Engram: **48,906,880** weights (whole text), **48,907,036** (256 + sink; the sink adds 156),
  counted like the 500M (each looped block once per loop, as the 500M's 500,623,544).
- To make room, every layer's 16 experts go from 74 wide to **67** (feed-forward 1,184 to 1,072). That frees
  3,360,448 weights.
- The Engram gets that room: 8 tables (2 lookups x 4 hashes) of **5,791 rows** x 64, plus 395,520 to join it to the
  model = **3,360,512**. Totals: **48,906,944** (whole text) and **48,907,100** (256 + sink), 64 over (the rows come
  in steps of 512).
- That is 6.9% of the count, the 500M's share (34,865,152 of 500,623,544 = 7.0%).
- Checked by building every plan on the CPU as training builds it (`work/scratch/tools/check_plans_cpu.py`).

The training program reports a bigger number (59.7M without Engram) because it also counts the shared shadow of
every looped slot (6 blocks x 1,806,336 = 10,838,016), which exists only while training.

## Results (each model trained once)

| Score | Whole text | Whole text + Engram once | Whole text + Engram every loop | 256 + sink | 256 + sink + Engram once | 256 + sink + Engram every loop |
|---|---|---|---|---|---|---|
| Loss per letter (lower is better) | 0.7299 | 0.7299 | 0.7288 | 0.7246 | 0.7244 | **0.7229** |
| Near loss (lower is better) | 2.5481 | 2.5445 | 2.5454 | 2.5255 | 2.5275 | **2.5250** |
| Far loss (lower is better) | 2.4050 | 2.4068 | 2.4011 | 2.3891 | 2.3876 | **2.3816** |
| Far-back quiz, 100 back | 73.3% | 67.7% | 67.7% | **87.3%** | 74.7% | 65.3% |
| Far-back quiz, 400 back | 23.3% | 16.3% | 11.7% | **42.0%** | 38.3% | 27.3% |
| Far-back quiz, 900 back (chance 6.25%) | 5.3% | 5.7% | 5.0% | **6.3%** | 3.7% | **6.3%** |
| **Facts seen 166 times** | 47.8% | 44.9% | 45.4% | 45.5% | 31.8% | **60.8%** |
| Facts seen 50 times | 36.2% | 31.7% | 32.9% | 36.2% | 19.9% | **48.8%** |
| Facts seen 27 times | 28.9% | 24.1% | 25.9% | 28.9% | 16.4% | **35.9%** |
| Facts seen 166 times, asked in training wording | 7.8% | **50.7%** | 19.4% | 8.7% | 11.9% | 9.9% |
| Seen vs never seen (0.5 = can't tell) | 0.625 | 0.640 | 0.632 | 0.638 | 0.580 | **0.680** |
| Training time | **34.1 min** | 35.4 min | 36.3 min | 34.6 min | 36.6 min | 37.1 min |
| Memory | 6.4 GB | 6.4 GB | 6.5 GB | **4.1 GB** | 4.2 GB | 4.3 GB |

Saved models (`models/`): `t50_B2_s2`, `t50_whole_engram_once`, `t50_whole_engram_loops`, `t50_D_local_sink`,
`t50_sink_engram_once`, `t50_sink_engram_loops`. Plans: `run_B2_s2.json`, `run_whole_engram_once.json`,
`run_whole_engram_loops.json`, `run_D.json`, `run_sink_engram_once.json`, `run_sink_engram_loops.json`. Whole text
uses seed 2, 256 + sink seed 1.

**What it shows:**
- **256 + sink + Engram every loop** is best on facts in new wording (60.8% at 166 times seen; +15.3 over 256 + sink,
  +13.0 over the best whole-text run), on seen vs never seen (0.680) and on loss. Its weak spots: training wording
  stays near guessing (9.9%), and reading back falls (65.3% at 100 back, 27.3% at 400 back, against 87.3% and 42.0%).
- **Whole text + Engram once** is the only run that does well in training wording (50.7%), with new-wording facts
  within luck of no Engram (44.9% against 47.8%) and seen vs never seen 0.640. Its weak spot: reading back (16.3% at
  400 back).
- **The Engram's place works opposite ways on the two models:** on 256 + sink, every loop beats once by 29.0 points on
  facts; on whole text the two tie on new wording and once is far better in training wording.
- **256 + sink + Engram once** lost facts (-13.7) and seen vs never seen, and barely moved training wording.

**How sure:** within each model the runs share code, seed and size. Luck moves facts by about 6 points (whole text,
seed 1 against seed 2: 41.9% and 47.8%), the far-back quiz at 400 back by 0.4 to 3.3 points, and loss by about
0.001. The facts gain of 256 + sink + Engram every loop is about 2.5 times luck.

## Facts seen 166 times, by question (chance 6.25%)

New wording asks with words never seen in training (e.g. "The birth year of X is"); training wording ends with the
words of a training sentence ("According to the records, X was born in the year").

| Question | Whole text | + Engram once | + Engram every loop | 256 + sink | + Engram once | + Engram every loop |
|---|---|---|---|---|---|---|
| Birth year, new wording | 83.6% | 85.3% | 86.0% | 94.4% | 64.9% | 91.1% |
| Birth year, training wording | 9.8% | 41.6% | 18.0% | 9.1% | 9.6% | 7.1% |
| Book, new wording | 82.7% | 70.9% | 65.6% | 60.2% | 36.2% | 98.7% |
| Book, training wording | 8.7% | 79.8% | 21.8% | 13.3% | 21.1% | 11.3% |
| Town, new wording | 16.7% | 15.3% | 23.8% | 19.3% | 16.7% | 42.0% |
| Town, training wording | 7.8% | 55.6% | 18.9% | 6.0% | 10.0% | 12.4% |
| Job, new wording | 8.4% | 8.2% | 6.2% | 8.0% | 9.3% | 11.6% |
| Job, training wording | 4.9% | 25.8% | 18.9% | 6.4% | 6.9% | 8.9% |

Open problem (owner, 26 Nov: "a pain point"): without Engram, and with Engram on 256 + sink, training wording stays
near guessing. Job is near guessing in new wording in every run. A scan of every earlier run with this quiz (1.3M to
60M, `work/scratch/tools/facts_sizes.js`) shows no size effect on job, town or training wording; only book grew with
size. The cause is not known.

## Speed (one update, all 4 loops on, 32 windows; `work/scratch/tools/time_engram.py`)

| Model | One update |
|---|---|
| Whole text, no Engram | 378.5 ms |
| Whole text + Engram once | 378.6 ms |
| Whole text + Engram every loop | 398.5 ms (+5.3%) |
| 256 + sink + Engram once (4 chunks) | 382.8 ms |

## What happened along the way

- **Invalid runs (owner, 26 Nov):** `t50_E_engram_once_s2`, `t50_DE_sink_engram`, `t50_F_engram_loops_s2` copied the
  500M plan's Engram (65,521 rows, 33,942,272 weights) on top of the 48.9M model. Their files are kept but their
  results do not count. A fourth (`t50_DF_sink_engram_loops`) was stopped part way; nothing was saved.
- **`evals.py` could not load an Engram model** (it built every model without the Engram). Fixed on 26 Nov: it builds
  the run's own Engram (`audit/fixes.md`, section 32).
- **256 + sink + Engram once ran twice:** the first try paused when the laptop went to sleep at 10:08 (charger out,
  idle timeout) until 15:19, then was stopped for a power cut. It was run again from the start at 17:11.
