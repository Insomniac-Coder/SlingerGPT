# The 4+11 looped 500M: design (24 November 2026)

Design only: nothing here has been built or trained at full size. Every choice below was decided by the owner on
24 November, item by item. **Tested** = tried on the 26-layer practice model (20M). **Untested** = not tried yet; the
tests in section 9 run first, on a 50M practice model, before anything is rented.

## 1. Goal

- Answers very close to the planned 492M, for less training time and money.
- Facts and made-up answers matter most (the owner's priorities).
- The file no longer has to fit 246 MB (owner, 24 November): the 492M includes the experts, and the parts outside the
  loops stay 16-bit because 16-bit is what was tested.

## 2. Shape

| Part | Setting |
|---|---|
| Layers | 22, width 1,280, 20 heads of 64 |
| GQA | 10 key/value sets (2 heads share each set; tested ratio) |
| Feed-forward | 16 experts per layer, each 248 wide (3,968 in all); each word uses 4 of them |
| Word pieces | 16,384; the word table is shared with the output |
| Engram | 65,521 slots, 4 hashes, dim 64 (the 492M plan's); where it goes is tested first (section 9) |
| Loop layout | layer 1 = own block; layers 2-21 = 5 stored blocks A-E run 4 times (A B C D E, A B C D E, ...); layer 22 = own block |
| Each layer keeps its own | norms, biases, attention gate, attention sink (if kept), expert picker |

| Layer | Block | Attention | Feed-forward |
|---|---|---|---|
| 1 | own | local | 16 experts |
| 2-5, 7-10, 12-15, 17-20 | A-D, loops 1-4 | local | 16 experts |
| 6, 11, 16, 21 | E, loops 1-4 | **global** | 16 experts |
| 22 | own | **global** | 16 experts |

## 3. Experts (untested)

- Each layer's feed-forward part is cut into 16 experts of 248 wide. For each word a small picker (1,280 x 16 weights)
  chooses 4; only those 4 work on that word. That is 1/4 of the feed-forward work and 1,820 different sets of 4.
- **A picker per loop:** each of the 22 layers has its own picker, so the 4 loops of a block can pick different
  experts for the same word (as Inkling, and the 2026 looped-experts papers).
- **No always-on expert** (OLMoE found no benefit at small size; Inkling and Qwen3 have none).
- **Keeping the picker balanced:** each expert has a small bias used only for picking; after every update the bias of
  over-used experts goes down and of under-used ones up (DeepSeek-V3's method, no extra loss term).
- **In the 4+11 slot:** every expert's weights are 4+11 slots like the rest of the stored blocks (base value shared by
  the 4 loops, one modifier per loop), each expert matrix with its own density lists.
- **Loop growing:** a switched-off loop copies the picker of the loop before it, as it copies the modifiers.
- Why 16 x 4: research puts the best fixed-size balance at experts holding 4-8 times what each word uses; more, smaller
  experts beat fewer, bigger ones for the same work; below about 128 wide the GPU runs them inefficiently.
  Sources: Joint MoE Scaling Laws (arXiv 2502.05172), Scaling Laws for Fine-Grained MoE (2402.07871), MoE under memory
  constraints (2601.08215), MobileMoE (2605.27358), Loop Scaling Laws (2609.40316), Looping Beyond Twice (2610.01153),
  OLMoE.

## 4. Attention

| Part | Setting | Status |
|---|---|---|
| Local / global | 17 local layers look back the last 1,024 pieces; 5 global layers (block E in every loop, and layer 22) see the whole text | untested: test 2 |
| Learned attention sink | one learned "look at nothing" score per head, 440 in all; applied as one small multiply after the attention step | untested: test 2 decides keep or drop |
| GQA | 10 key/value sets | tested |
| Attention gate | one per head, 2 x sigmoid(x W). W starts at 0, so every gate starts at exactly 1 (owner, 24 Nov: `arch.GPT.__init__` now zeroes W after its start-value step, which used to overwrite the zero start with small random values, std 0.02) | the gate was tested with the old random start: facts at 100 exposures 20.2 -> 28.0 (1 run). The exact-1 start itself is untested |
| Score cap | 30 x tanh(score / 30). Applied by the model's `head()` (scoring, the facts quiz, and the loss up to 8,192 word pieces) and, since 25 Nov, inside the sliced loss that takes over above 8,192 word pieces (`research/fused_ce.py`, `cap`), forward and gradient, so the 500M trains and is scored with the same capped scores on every path. Before 25 Nov the sliced loss had no cap | tested at 4,096 word pieces (the `head()` path): no change; guards against instability. The sliced-loss cap is checked against the `head()` path, not yet trained with |

- What local layers see during training: all of each text up to 25B pieces (texts are 1,024 long), half up to 50B,
  1/4 up to 78B, 1/16 in the last 2B (16,384-piece long documents).
- Local layers need an attention routine with a look-back limit (FlexAttention; it is in the laptop's PyTorch 2.11).

## 5. Stored weights and bits

- Looped blocks: every weight is a 16-bit 4+11 slot (1 of 4 base values shared by the 4 loops + 1 of 11 modifiers per
  loop), with density on the weights refit every step and one 16-bit row size per row. Tested.
- First and last layers, word table and Engram: plain 16-bit. Tested for the first and last layers and the word table;
  the Engram was in no practice run.
- **Exact copies of the biggest weights (untested: test 4 decides):** at each training step the 0.07% of weights that
  most want to grow past their slot's reach skip the cap and use their exact values for all 4 loops; the file keeps
  them in a separate list (position + exact value per loop, 96 bits each: 70,533 weights, 0.85 MB); answering adds
  their correction after each multiply. Every practice run so far used the cap instead, with no list.

## 6. Training method (tested on the practice model)

| Part | Setting |
|---|---|
| Loop growing | schedule A: loop 2 on at 25% of the run (20B pieces), loop 3 at 50% (40B), loop 4 at 75% (60B) |
| Copying | a switched-off loop holds a copy of the loop just before it |
| Option 1 | switched-off loops have no say in the base-value pick, and their rounding is skipped |
| Option 2 | loops 2-4 get their own learning-rate schedule for their modifiers |
| Fade-in | 5% of the run per new loop |
| Modifier rate | 2x the base learning rate |
| Weight decay | base 0.15, modifiers 0.075 |
| Optimiser | batched Muon, one batch per group |
| Base learning rate | picked in the full-size test run (0.0015 / 0.002 / 0.003), as the 492M plan says |
| Rate shape | the 492M plan's (2% warm-up, cosine to 10% of the peak). The practice runs ended at 0, so ending at 10% (also for option 2's per-loop schedules) is an untested change |
| Number format | 16-bit (bf16) throughout. No 8-bit (only about 7% faster on H200, and it would need new loop and expert code), no 4-bit / NVFP4 (it would round the 4+11 weights again to a coarser grid) |

## 7. Size

| | Count |
|---|---|
| Weights, counted like the 492M (each slot once per loop) | **500,623,544** (each layer 20,152,320) |
| Weights stored in the file | 198,338,744 |

| File part | MB |
|---|---|
| Looped blocks: 5 x 20,152,320 slots x 16 bits | 201.5 |
| First and last layers, 16-bit | 80.6 |
| Word table, 16-bit | 41.9 |
| Engram, 16-bit | 69.7 |
| Row sizes, density lists, norms, biases, gates, sinks, pickers | 3.3 |
| **File** | **397.1** (397.9 with the exact copies, if test 4 keeps them) |

## 8. Time and memory (estimates)

- Training maths: 34.6% of the plain 492M's (experts 1/4, local layers, GQA, schedule A).
- 8x B300: **about 4.9-5.5 h** (from the plain 492M's 13-14 h estimate, +3-5% for rounding and the optimiser, +7% for
  16-bit instead of 8-bit); about $39-44 at $0.99 per GPU-hour. 8x H200: about 9 h.
- Not included: the time to send words to their experts (copying, smaller multiplies, waiting on busy experts).
  Measured in the 50M tests and in the full-size test run.
- Phone memory while answering, on top of the 397 MB file (the notes the attention part keeps on earlier words):
  97 MB for a 4,096-piece chat (about 6 pages), 254 MB for 16,384 pieces (about 25 pages); all-global layers would need
  231 and 923 MB.
- Answering speed with the slots unpacked in the multiply (way 1, way 2): measured on the practice model only (same
  answers; 2-5% slower than 16-bit weights). Not needed before training.

## 9. Tests before the 500M (50M practice model, laptop, one run at a time, a pause after each run)

The 50M practice model's shape and the run times are worked out and shown to the owner before any run.

| Test | Runs | Measured |
|---|---|---|
| 1. Experts | no experts; experts (16, 4 used) | loss, facts quiz, seen-vs-never, time (including the expert sorting) |
| 2. Exact copies of the biggest weights (on top of test 1; owner, 24 Nov: right after the experts) | without (the cap, as now); with the 0.07% list | loss, facts quiz, seen-vs-never, time |
| 3. Local / global and sink (on top of tests 1-2) | all global; 5 global + local; 5 global + local + sink | loss on words near and far from the text start, a far-back quiz (a fact planted at the start, asked at the end), facts quiz, time |
| 4. Engram (on top of tests 1-3) | none; before layer 2 (once); in layer 2 as part of block A (every loop) | facts quiz, seen-vs-never, loss, time |

- All runs use texts of 1,024 pieces (test 3 needs them) with local layers looking back 256: the same 1/4 as the 500M's 4,096 and 1,024.
- The Engram needs a small change to the loop code first (it does not run the Engram yet), checked on the CPU.
- The sink's maths and starting value are checked on the CPU first.
- The exact copies need new code (picking them each step, skipping their cap, the list in the file, the correction
  in the answering multiplies), checked on the CPU first.
- Chance differences: loss up to about 0.001 between seeds; a smaller gap needs a second seed.
