# The owner's 16-bit packing in place of 4+11 (29 November 2026)

**What was run:** the 3.7% run's design (LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's
rates + per-loop ×1/1.2/1.5/2), with one change: how the 4 loops of each looped weight are stored in 16 bits.

- **4+11 (before):** 1 of 4 base values the loops share, plus 1 of 11 modifiers per loop.
- **The owner's packing (new):** 4 bits pick a base from a fixed list of 16 (0.029 to 0.39, each about ×1.19 the last).
  The base is the one closest to the biggest of the 4 loop values. Each loop then gets 3 bits: a sign and ÷1, ÷2, ÷4
  or ÷8 of the base, whichever is nearest. 4 + 4 × 3 = 16 bits, 65,536 codes. There is no zero.
- **The cap (owner's choice):** the precise copies the training updates are held within ±0.39, the top of the list.

Plan: `run_loop14x476_whole_engloopmatched_dense_ownrates_looprates_pack16_text2qa_s1.json`. Code: `pack16()` and
`Model._pack16` in `nls/mech/loopslot5.py` (turned on by `"pack16": true`; plans without it are unchanged).
CPU check: `tools/check_pack16_cpu.py` (output at the end).

## Results

One seed each. Seed luck on the loss is about 0.0005. The 3.7% run's design got 1.7% facts on its other seed.

| What's measured | Pico (Gen 1), seed 1 (new text) | LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, seed 1 (new text) | LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, owner's 16-bit packing, seed 1 (new text) |
|---|---|---|---|
| **Facts in new words**, nothing in front ↑ | **5.9%** | 3.7% | 0.4% |
| **Facts after other text**, on the same line ↑ | **2.7%** | 0.7% | 0.0% |
| **Question words it practised** (asked about other people) ↑ | **76.3%** | 72.8% | 70.0% |
| **Facts by how often they were seen** (1 / 2 / 4 / 16 / 30 / 100 times, % right) ↑ | 0.2 / 0.2 / 0.8 / 4.2 / 6.0 / 7.4 | 0.1 / 0.1 / 0.1 / 2.0 / 3.8 / 5.4 | 0.0 / 0.0 / 0.0 / 0.2 / 0.5 / 0.5 |
| **The other direction** ("Who wrote ...?") ↑ | 0.0% | 0.0% | 0.0% |
| **Tells its right answers from made-up ones** (50 = can't) ↑ | 87.6 | **92.4** | – |
| **Confidently makes up an answer** about a stranger ↓ | 11.0% | **6.3%** | 11.4% |
| **Holds back on a stranger** (gives no answer) ↑ | 11.0% | 14.8% | **20.7%** |
| **Mixes up similar names** (gives a namesake's facts) ↓ | 1.3% | 0.3% | **0.1%** |
| **Reads an answer written in front** (person never seen) ↑ | −0.2 | 0.1 | 0.1 |
| **Helped by a right passage**, of 100 it didn't know ↑ | 1.8 | 1.2 | 1.8 |
| **A right passage turned a right answer wrong**, of 100 it knew ↓ | **29.0** | 54.0 | – |
| **Still right despite a wrong passage**, of 100 it knew ↑ | **62.4** | 42.5 | – |
| **Follows a wrong passage** ↓ | 1.0% | **0.3%** | 1.3% |
| **Far-back, planted words** (100 / 400 / 900 back, % right) ↑ | 30.8 / 2.7 / 0.0 | 23.2 / 3.4 / 0.0 | 15.9 / 0.8 / 0.0 |
| **Far-back after other text**, planted words (100 / 400 back, % right) ↑ | 32.2 / 3.0 | 21.3 / 3.7 | 15.1 / 1.3 |
| **Far-back, asked in other words** (best of any distance) ↑ | 0.0% | 0.0% | 0.0% |
| **Uses the text further back** (loss gained) ↑ | 0.192 | 0.192 | **0.194** |
| **Repeats itself** when writing freely ↓ | **29.3%** | 30.0% | 29.5% |
| **Brings made-up people into unrelated writing** ↓ | **0.8%** | 1.6% | 3.1% |
| **Real-world facts** (out of 4 choices; guessing = 25%) ↑ | 35.0% | 34.2% | 35.0% |
| **Loss per letter** on held-out ordinary text ↓ | **0.7026** | 0.7168 | 0.7183 |

– = can't be measured: too few right answers to count from (fewer than 30).

**In short:**
- **Loss:** 0.7183, which is 0.0015 worse than 4+11. That is more than seed luck. The gap was 0.005–0.006 mid-run and
  shrank at the end (new minus 4+11 every 800 steps: 0.0039, 0.0049, 0.0052, 0.0052, 0.0045, 0.0039, 0.0036, 0.0037,
  0.0023, 0.0015).
- **Facts:** much worse: 0.4% against 3.7% in new words, and 0.5% against 5.4% for facts seen 100 times.
- **Strangers:** it holds back most often (20.7%), but it also makes up answers more often than 4+11 (11.4% against 6.3%).
- **Far-back:** worse at every distance.

## Measures logged during training (end of each run)

Rounding error = how far the stored weights are from the precise copies, as a share of the weights' size (0 = exact).
Likeness = how alike the 4 loops are (1 = identical).

| | 4+11 (the 3.7% run) | Owner's 16-bit packing |
|---|---|---|
| Rounding error at the end | 0.0046 | 0.0213 |
| Likeness at the end | 0.61 | 0.55 |
| Training minutes | 46.7 | 48.5 |

With the owner's packing the rounding error was 0.0023 while only loop 1 was on, 0.0127 once loop 2 joined, 0.0175
with 3 loops and 0.021 with all 4. The base is shared by all 4 loops of a weight, so the error grows as the loops
drift apart. Likeness by step: 2400 0.909, 3200 0.755, 4000 0.698, 4800 0.653, 5600 0.587, 6400 0.583, 7200 0.532,
8000 0.548.

Laptop GPU, peak memory 3.64 GB, highest heat 89.3 C.

## CPU check before the run (`python -P tools/check_pack16_cpu.py`)

```
OK    16 bases 0.0290 ... 0.3900, each x1.1892; first four rounded [0.029, 0.034, 0.041, 0.049] (doc: 0.029, 0.034, 0.041, 0.049); 16 x 8^4 = 65,536 codes
OK    doc example 0.012, -0.031, 0.004, 0.019 -> [0.0145, -0.029, 0.003625, 0.0145] (base 0.029: 0.0145, -0.029, 0.003625, 0.0145)
OK    240,000 random loop weights: stored values equal trying all 16 bases and all 8 values
OK    plan: same as the 3.7% run's except the name and pack16 = true
OK    3.7% plan, 4+11: every weight and buffer the same as the old code after a rounding step, loss 8.409724 = 8.409724
OK    optimiser groups (rate, decay, switch-on, size) the same as the 3.7% plan's
OK    cap: 18 precise weights were beyond +-0.39, the biggest is now 0.390000; all the others kept bit for bit
OK    all 8,956,416 weights x 4 loops used: the packing of their precise weights (largest gap 9.3e-10); the 4 loops of each weight are +-base, /2, /4, /8 of one base, the closest to their biggest, with the precise weights' signs (0 not; 44 weights sit halfway between two bases within float32 precision, either counts as closest there)
OK    the 16-bit weights the GPU's forward pass uses (w16) are exactly m + d + fix
OK    loss 8.434, finite; the gradient reaches the precise weights of all 12 matrices and all 4 loops
OK    scoring uses exactly the weights training used
OK    probe (the harness's every-5% statistics) runs: {'likeness': 0.4595, 'rounding_error': 0.03019, 'codes_at_end_levels': 0.3834, 'step_in_row_sizes': 0.12}
OK    2 loops on: loops 3-4 copy loop 2, and loops 1-2 are packed the same with or without the copies (gap 4.7e-10)
ALL OK
```
