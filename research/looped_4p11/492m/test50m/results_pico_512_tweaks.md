# The pico-style 50M, 512 + sink + Engram every loop, and three tweaks: 26-27 November 2026

The 50M practice model of the 4+11 looped design (`../LOOPED_4P11_DESIGN.md`, section 9), trained on the laptop one run
at a time. Every run: the same text and 262 million word pieces (8,000 updates of 32 windows of 1,024), the facts
mixed in at 10%, the same quizzes (as in `results_engram_equal.md`). Each model trained once.

**The owner's choice (26 Nov, night):** the 512 variant (512 + sink + Engram every loop), "for now". The three tweaks
below were tried on it overnight, each changing one thing.

## 1. The pico-style 50M against the 4+11 runs

SlingerGPT pico's design at the test size, to see whether the 4+11 design is better than what exists: 13 layers x 512,
8 full heads of 64, SwiGLU 1,408, Engram 8,647 rows (10.1%), all global, no loops or experts, **48,901,504** weights
(checked on the CPU). 8-bit block multiplies, 16-bit weights (owner: fine with the comparison), peak rate 0.002 and
weight decay 0.1 (pico's), seed 2. Plan `run_pico50.json`, model `t50_pico50`.

| Score | Whole text | Whole text + Engram once | Whole text + Engram every loop | 256 + sink | 256 + sink + Engram once | 256 + sink + Engram every loop | Pico-style 50M |
|---|---|---|---|---|---|---|---|
| Loss per letter (lower is better) | 0.7299 | 0.7299 | 0.7288 | 0.7246 | 0.7244 | 0.7229 | **0.7024** |
| Near loss (lower is better) | 2.5481 | 2.5445 | 2.5454 | 2.5255 | 2.5275 | 2.5250 | **2.4554** |
| Far loss (lower is better) | 2.4050 | 2.4068 | 2.4011 | 2.3891 | 2.3876 | 2.3816 | **2.3132** |
| Far-back quiz, 100 back | 73.3% | 67.7% | 67.7% | **87.3%** | 74.7% | 65.3% | 79.3% |
| Far-back quiz, 400 back | 23.3% | 16.3% | 11.7% | **42.0%** | 38.3% | 27.3% | 15.0% |
| Far-back quiz, 900 back (chance 6.25%) | 5.3% | 5.7% | 5.0% | **6.3%** | 3.7% | **6.3%** | 4.3% |
| Facts seen 166 times | 47.8% | 44.9% | 45.4% | 45.5% | 31.8% | **60.8%** | 46.2% |
| Facts seen 50 times | 36.2% | 31.7% | 32.9% | 36.2% | 19.9% | **48.8%** | 35.8% |
| Facts seen 27 times | 28.9% | 24.1% | 25.9% | 28.9% | 16.4% | **35.9%** | 30.7% |
| Facts seen 166 times, asked in training wording | 7.8% | **50.7%** | 19.4% | 8.7% | 11.9% | 9.9% | 10.9% |
| Seen vs never seen (0.5 = can't tell) | 0.625 | 0.640 | 0.632 | 0.638 | 0.580 | **0.680** | 0.611 |
| Training time | **34.1 min** | 35.4 min | 36.3 min | 34.6 min | 36.6 min | 37.1 min | 52.2 min |
| Memory | 6.4 GB | 6.4 GB | 6.5 GB | **4.1 GB** | 4.2 GB | 4.3 GB | 4.7 GB |

**What it shows:**
- The pico-style 50M predicts text clearly better: loss per letter 0.0205 lower than the best 4+11 run.
- The lower loss did not give better facts: 46.2% at 166 times seen, level with whole text (47.8%) and 14.6 points
  behind 256 + sink + Engram every loop; seen vs never seen 0.611.
- Training wording is near guessing here too (10.9%): the problem is not caused by the 4+11 design.
- Reading back: 79.3% at 100 back, 15.0% at 400 back.
- 1.5 times slower (52.2 min against 34-37 min); why is not measured.

**How sure:** luck moves facts by about 6 points, the far-back quiz at 400 back by 0.4 to 3.3 points, loss by about
0.001. The loss gap is about 20 times luck; the facts gap to 256 + sink + Engram every loop about 2.4 times. Each
design ran at its own settings (pico 0.002 / 0.1; 4+11 0.011 / 0.15), neither tuned for this comparison.

## 2. 512 + sink + Engram every loop

`run_sink_engram_loops` with the look-back 256 -> 512, nothing else (48,907,100 weights, seed 1). Plan
`run_sink512_engram_loops.json`, model `t50_sink512_engram_loops`. Look back 512 is `t50_C2_local512` (seed 1).

| Score | Look back 512 | 256 + sink | 256 + sink + Engram every loop | 512 + sink + Engram every loop | Whole text + Engram once | Pico-style 50M |
|---|---|---|---|---|---|---|
| Loss per letter (lower is better) | 0.7271 | 0.7246 | 0.7229 | 0.7254 | 0.7299 | **0.7024** |
| Near loss (lower is better) | 2.5356 | 2.5255 | 2.5250 | 2.5313 | 2.5445 | **2.4554** |
| Far loss (lower is better) | 2.3967 | 2.3891 | 2.3816 | 2.3906 | 2.4068 | **2.3132** |
| Far-back quiz, 100 back | 82.7% | **87.3%** | 65.3% | 82.0% | 67.7% | 79.3% |
| Far-back quiz, 400 back | 31.7% | **42.0%** | 27.3% | 25.7% | 16.3% | 15.0% |
| Far-back quiz, 900 back (chance 6.25%) | **8.7%** | 6.3% | 6.3% | 4.0% | 5.7% | 4.3% |
| Facts seen 166 times | 35.4% | 45.5% | **60.8%** | 52.5% | 44.9% | 46.2% |
| Facts seen 50 times | 27.7% | 36.2% | **48.8%** | 41.0% | 31.7% | 35.8% |
| Facts seen 27 times | 23.3% | 28.9% | **35.9%** | 31.8% | 24.1% | 30.7% |
| Facts seen 166 times, asked in training wording | 10.9% | 8.7% | 9.9% | 17.6% | **50.7%** | 10.9% |
| Seen vs never seen (0.5 = can't tell) | 0.576 | 0.638 | **0.680** | 0.670 | 0.640 | 0.611 |
| Training time | 38.7 min | **34.6 min** | 37.1 min | 39.0 min | 35.4 min | 52.2 min |
| Memory | **3.9 GB** | 4.1 GB | 4.3 GB | 4.3 GB | 6.4 GB | 4.7 GB |

**What it shows (against 256 + sink + Engram every loop, the one change being the look-back):**
- Reading back at 100 recovers: 82.0% against 65.3% (+16.7). At 400 back no gain: 25.7% against 27.3%.
- Facts lower: -8.3 / -7.8 / -4.1 at 166 / 50 / 27 times seen. Seen vs never seen about the same (0.670 against 0.680).
- Training wording 17.6% against 9.9%. Loss 0.0025 worse, time 1.9 min longer, memory the same.
- Owner (26 Nov): "mostly evenly matched with a few decent wins"; chosen for now.

**How sure:** the facts drop is about 1.4 times luck; the +16.7 at 100 back is far beyond the luck measured at 400
back (luck at 100 back and for training wording not measured).

## 3. Three tweaks on 512 + sink + Engram every loop (overnight, 26-27 Nov)

Each changes one value of `run_sink512_engram_loops` (seed 1); all checked on the CPU before training
(`work/scratch/tools/check_engram_lr_cpu.py`, `check_tweaks_cpu.py`).

- **Engram rate 0.011:** the Engram tables' learning rate 0.055 (5 x the main rate 0.011) -> 0.011 (1 x; pico's
  tables use 0.01). Plan `run_sink512_engram_lr1.json`. 48,907,100 weights.
- **Engram read in loops 1 and 2:** the Engram read in front of block A in the first 2 loops, not all 4. Plan
  `run_sink512_engram_reads2.json`. 48,907,100 weights.
- **Engram share 9.8%:** experts 67 -> 64 wide, the freed weights to the Engram's rows (5,791 -> 8,599): the Engram
  6.9% -> 9.8% of the count (pico 10.1%). Plan `run_sink512_engram_share98.json`. 48,904,604 weights (2,496 down).

| Score | 512 + sink + Engram every loop | 512 + sink + Engram every loop, Engram rate 0.011 | 512 + sink + Engram every loop, Engram read in loops 1 and 2 | 512 + sink + Engram every loop, Engram share 9.8% |
|---|---|---|---|---|
| Loss per letter (lower is better) | 0.7254 | **0.7233** | 0.7237 | 0.7262 |
| Near loss (lower is better) | 2.5313 | 2.5273 | **2.5271** | 2.5341 |
| Far loss (lower is better) | 2.3906 | **2.3827** | 2.3843 | 2.3936 |
| Far-back quiz, 100 back | 82.0% | 83.7% | 74.0% | **92.0%** |
| Far-back quiz, 400 back | 25.7% | 21.0% | 18.7% | **30.0%** |
| Far-back quiz, 900 back (chance 6.25%) | 4.0% | 4.0% | **4.3%** | 3.7% |
| Facts seen 166 times | **52.5%** | 38.1% | 39.2% | 48.3% |
| Facts seen 50 times | **41.0%** | 25.1% | 28.9% | 33.9% |
| Facts seen 27 times | **31.8%** | 18.8% | 23.3% | 23.4% |
| Facts seen 166 times, asked in training wording | 17.6% | 25.9% | 10.6% | **52.7%** |
| Seen vs never seen (0.5 = can't tell) | **0.670** | 0.573 | 0.621 | 0.633 |
| Training time | 39.0 min | 38.1 min | 37.3 min | **35.8 min** |
| Memory | 4.3 GB | 4.3 GB | **4.2 GB** | 4.3 GB |

Models: `t50_sink512_engram_lr1`, `t50_sink512_engram_reads2`, `t50_sink512_engram_share98`.

**What it shows:**
- **No tweak beats the 512 model across the board.** It stays best on facts at every level and on seen vs never seen.
- **Engram rate 0.011 is worse:** facts -14.4 (38.1% at 166 times seen), seen vs never seen 0.573. Only loss and
  training wording (25.9%) move up a little. The high Engram rate (0.055) helps facts.
- **Engram read in loops 1 and 2 is worse:** facts -13.3, and reading back falls too (74.0% at 100 back, 18.7% at 400
  back), the opposite of what it was meant to fix. Reading the Engram in all 4 loops is better.
- **Engram share 9.8% trades:**
  - training wording **52.7%** against 17.6%, the best of every run so far (whole text + Engram once: 50.7%), and up
    on three of the four questions (year 22.0% -> 60.0%, book 12.9% -> 75.3%, town 24.7% -> 64.4%; job 10.9% -> 11.1%);
  - reading back **92.0%** at 100 back (the best of every run so far) and 30.0% at 400 back;
  - facts in new wording: 48.3% at 166 times seen (-4.2), but 33.9% at 50 (-7.1) and 23.4% at 27 (-8.4);
  - seen vs never seen 0.633 against 0.670; loss the same (0.7262 against 0.7254); 3.2 min faster.

**How sure:** one run each, seed 1 for all four. The facts drops of the first two tweaks are about 2.4 and 2.2 times
luck (6 points). For Engram share 9.8%: the facts drop at 166 times seen is within luck, at 50 and 27 a little beyond;
the +4.3 at 400 back is about at the top of the luck measured there; the training-wording gain (+35.1) is far larger
than any luck seen on facts, but luck for that row was never measured on its own.

## What happened along the way

- Heat (the training program's own record, hottest point of each run): pico-style 50M 87 C, 512 + sink + Engram every
  loop 88 C, Engram rate 0.011 86 C, read in loops 1 and 2 85 C, Engram share 9.8% 88 C. The watchdog (kills Python at
  95 C) never had to act.
- The 88 C of 512 + sink + Engram every loop was missed by the live watch (it read every 10 s and was off for about a
  minute while re-armed); later watches read every 5 s.
- 26 Nov, about 23:58: a one-second CPU-only Python command ran while a run trained, against the one-Python rule.
- Code changes: `audit/fixes.md`, section 33.
