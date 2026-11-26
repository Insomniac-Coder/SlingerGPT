# Independent verification of the speed fixes (25 November 2026): running log

Checks the work logged in `fixes.md` (same folder). Verifier's own check scripts: `audit/tests/verify_*.py`.
Backups of every file as the verifier found it: session scratchpad `verify_backup/`.
Rule applied: everything must be the same maths as `audit/original/` up to floating-point rounding noise, except the
six owner-approved changes ([9], [11], [16]/[49], [22]/[41], [37], [20]).
GPU rules kept: every GPU script under the memory cap (imports research/lab.py), one GPU job at a time, never
beside a CPU test, temperature read between jobs.

## 0. What was read and how

- Read in full: `fixes.md` (23 sections), `research/slot_round.py`, `grouped_mm.py`, `nls/mech/replicas.py`,
  `nls/mech/loopslot5.py`, `nls/mech/loopslot.py` (run_block), `nls/mech/base.py`, `492m/bench_cloud.py`, and the
  diffs of `arch.py`, `lab.py`, `nls_lab.py`, `facts.py`, `gpu_check.py`, the design doc against `audit/original/`.
- `audit/original/` and the scratchpad's `fixes_backup/` are byte for byte the same (all 12 files compared).
- Side note: `nls/mech/base.py` and `nls/facts.py` now have Windows line endings (CRLF); their originals had Unix
  ones (LF). Content diff is only the intended lines. Harmless; not changed back.

## 1. The worker's CPU tests and the six CPU checks, re-run (GPU hidden, one after another): all OK

| test | result (verifier's run) | worker's log |
|---|---|---|
| test_gate_start_cpu | 26 gate matrices all 0, gates exactly 1; same seed old/new: only the 4 gate matrices of 68 parameters differ | same |
| test_before_step_cpu | A / B / G: 52,173 / 52,010 / 13,534 differences held back = old values; ~14M not held back bit for bit; bug [34] fixed | same |
| test_scoring_round | B and G, 1-4 loops on: 0 weights different from training's routine; B 4 loops 2.693484 = old; G 2.731309 against old 2.731461 | same |
| test_small_cpu | 321,927 documents identical, same random stream, same windows; mixed-in batch identical; FastMuon continued 0.0 | same |
| test_replicas_cpu | 2 replicas 0.0 / 0.0; stop-and-continue 0.0; 4 replicas 0.0 between them, 1.2e-4 from one process | same |
| test_bench_cpu | 2 processes: both segments timed, "replicas still hold the same model: True" | same |
| dry_500m_cpu | 9.28 GB before activations; loss 10.137 | same |
| check_parts5, check_experts, check_masked, check_local, check_engram, check_exact | all end OK | same |

## 2. slot_round.py against the written-out rounding (_round_group)

Read line by line against `_round_group` and the CPU branch of `FastWSnap.__call__`:

- row size: mean over the loops, mean square over the row, sqrt, floor 1e-12: same formula (additions in another order).
- nearest value: `x > midpoint` counted over the 10 midpoints = `searchsorted(midpoints, x)` (right=False): on a tie
  both take the lower value. Shared group: `err < best`, so the first group wins a tie, as in `assign`.
- reach lo / hi: the same expressions (first value - half first gap, last value + half last gap).
- Lloyd sums: `(floor(clamp(x, +-512) * 2^29) + 1) >> 1` is exactly round(x * 2^28) (multiplying by a power of two
  is exact). Worst case |sum| < 2^26 weights x 2^37 = 2^63: fits 64 bits (the `rows * C < 2^26` assert). Counts are
  per table of 4 rows (32-bit is ample) and are added up in 64-bit.
- store: fix = value x size - kept shadow; exact copies: fix 0 and never held back; only `held` differences are
  written ([37]); w16 = (m + d_as_stored + fix) in 16-bit.

New check `tests/verify_round_edges_gpu.py` (GPU, 87 s), OK:

- **Ties**: hand-made rows whose size is exactly 1, weights exactly on midpoints (0.5 -> 0, -0.5 -> -1: the lower
  value), exactly on the reach's edge (not held back, not rewritten), beyond it (held to the edge), an all-zero row,
  two shared groups with identical lists (first wins). GPU = written-out rounding **bit for bit** (differences and
  fixes) for 1, 2, 3 and 4 loops, with and without the clamp.
- **Odd shapes**: 224 cases = 7 shapes (1x1, 3x5, 4x127, 5x128, 9x129, 7x300, 2x1184: not multiples of the routine's
  128-column step or of the 4 rows sharing a table) x 1-4 loops on x clamp on/off x exact copies on/off x refit on/off,
  two matrices each: 0 weights at another value in every case; value lists within 1e-5; exact-copy marks the same;
  w16 = (m + d + fix) in 16-bit bit for bit; loops that are off (shadows, fixes, w16, lists) never written;
  every difference the clamp did not hold back is bit for bit what it was ([37]).
- **Lloyd sums**: on hand-made rows the tables are exactly the expected whole numbers; a weight at 1,024 row sizes
  counts as 512 (the documented limit; such a weight cannot occur with the reach clamp on); table 1 holds rows 0-3,
  table 2 rows 4-5. Full-size matrix (1,158 x 384, 4 loops): every weight counted once; two runs give identical
  tables; total equals round(x * 2^28) summed in 64-bit to 1.1e-4 row sizes over 1.78M weights (x itself differs in
  its last bit, from the row size).

Worker's `tests/test_round_gpu.py` re-run (16 s): OK, same numbers as its log: 3-6 weights of 10.8M-43.4M at another
value without refit (exact ties); w16 exact; exact copies chosen the same (0 different); after 7 steps 1.299% of
weights at another value against 1.225% between two PyTorch runs; rounding error 0.008690 for all three;
before_step 5.69 ms with refit (4 loops), 1.98 ms without; no waits.
One number worth knowing: with 2 loops and a refit, 3,672 of 21.7M weights came out at another value (two PyTorch
runs: 98) and one value list moved by 1.3e-4 row sizes. Cause: 5 tie weights choose another shared group, which
moves them between far-apart values; one of those values has few members, so its average moves, and every weight
on that value then counts as "different" (by 1.3e-4 of a row size). Rounding-noise sized; the 7-step comparison
confirms it does not grow beyond the old code's own run-to-run noise.

**Verdict: OK.**

## 3. The ready-made 16-bit weights (w16, _Stored, _shadow_versions)

**Can a stale w16 be used?** Traced every writer of the shadows (m, d), the fixes and w16:

| what changes m / d / fix | seen by the "is it current" test? | evidence |
|---|---|---|
| the rounding step itself (`slot_round.store`, writes d, fix and w16 together) | writes w16 too, so they stay equal | verify_round_edges_gpu: w16 = (m + d + fix) in 16-bit bit for bit in 224 cases; test_round_gpu at full size |
| FastMuon step, any in-place change (`add_`, `copy_`, `_foreach_copy_`), `load_state_dict`, `replicas.load_training_state`, `_grow_copy` | yes: PyTorch's change count goes up | test_stored_weights_gpu (after a step, after `add_(1e-6)`); `_grow_copy` runs before the count is taken (loopslot5.py before_step) |
| the probe (`snap_all`, per-matrix path) | yes (it copies into fix) | test_stored_weights_gpu |
| scoring (`model.eval()`) | never used in scoring (`self.training` is False); it rewrites fix and w16 together | test_stored_weights_gpu, test_scoring_round gpu: w16 = m + d + fix exactly after a scoring call |
| **a fused AdamW step** | **NO** (PyTorch 2.11's fused AdamW does not raise the change count) | verify_compiled_state_gpu: count unchanged after a fused AdamW step |
| a write through `.data` | no (PyTorch never counts those) | same check; only the CPU rounding paths write that way, and they do not produce w16 |

- **Problem 1 (fixed).** fixes.md says "any optimiser step ... makes them stale". That is false for fused AdamW,
  which the harness uses for every matrix when a plan has no `"muon": true`. With such a plan, a training pass made
  after an optimiser step without a new `before_step` would have used the old 16-bit weights. No current plan or
  harness path does that (all five plans use Muon, and `before_step` precedes every update), so nothing trained so
  far is affected; but the safety net had a hole exactly where the task asked me to look.
  Fix (`loopslot5.Model.make_optimizers`, 2 lines + `_after_step`): every optimiser the model makes gets a
  step hook that marks the 16-bit weights out of date. `_shadow_versions`' description now says what it does not
  see. Shown and checked in `tests/verify_compiled_state_gpu.py`: after a fused AdamW step the 16-bit weights still
  count as current **without** the hook (True) and not with it (False). No waits added (`test_update_gpu B 2`: still
  no step waits for the processor, 0.421 s per update).
- **torch.compile and the guard.** The compiled forward pass is two programs (with / without the ready-made
  weights), chosen by a guard on `model._use_stored`. Checked by what the program computes, not by asking the
  model: shadows changed after a rounding with no new rounding, then the compiled pass: 1.5e-2 from the uncompiled
  pass on the changed shadows; the out-of-date 16-bit weights would have given 1.1 (70 times further). One compile
  the first time the weights are out of date, none on later switches in either direction.
- **Gradient to m and d.** `_Stored.backward` hands the 16-bit gradient, widened to 32-bit, to m and to d: exactly
  what `m + d + fix` gives under autocast (the multiply's weight gradient is 16-bit there too). Re-run of
  test_stored_weights_gpu (before and after my fixes): uncompiled, loss and all 162 (A) / 172 (B) gradients bit for
  bit the same with and without the ready-made weights; compiled, loss gap 0.0 / 9.5e-7.
- Resume / load: `w16_*` are not saved (non-persistent); after a load `_stored_at` no longer matches, so the next
  pass adds m + d + fix until the next rounding. `replicas.training_state` round trip: test_replicas_cpu 0.0.

**Verdict: OK after fix 1.**

## 4. grouped_mm.py

- `_SumK`: forward = the slot-order multiply (16-bit) then the k results of a piece added in 32-bit; backward = the
  per-piece gradient rounded to 16-bit once and read per piece (`at=PIECE`) by both gradient routines.
  New check (`verify_compiled_state_gpu.py sum_k`): 37 pieces x 2 choices = 74 slots (not a full 64-row tile), 4
  experts of which one gets no piece, rows 16 wide of which 10 are used **with NaN in the padding**: output against
  the sums written out in 64-bit 0.0 (exactly equal), input gradient 2.1e-3, matrix gradient 2.5e-3 (one 16-bit
  step is 3.9e-3); everything finite, so the padding is never read; the empty expert's gradient is exactly zero.
- Padding 74 -> 80 and the contiguous down matrix: only the layout changes; `K` stays 74 in every routine's masks.
  The input gradient's padding columns are left unwritten and are cut off again by the padding's own backward step.
- 8-bit sort keys: the same order as the 64-bit stable sort (asserted in the check).
- Autotune cache: the key is (K, N, bias, modes, **SIZE**, argument types), e.g. `(10, 24, False, 0, 2, 7, ...)`;
  the file is `~/.triton/cache/<hash>/_fwd.autotune.json` / `_dw.autotune.json` (57 such files on this laptop). The
  hash covers the routine's source (and the routines it calls, and its line number), Triton's version, the GPU's
  capability and the list of candidates, so a changed routine is timed afresh: a stale choice cannot be applied to
  new code. Not covered: the same routine on another GPU model of the same capability, or a choice timed while the
  GPU was hot or busy; such a choice stays until those two kinds of file are deleted (speed only, never results).
  `tuning()` / `use_tuning()` hand the choices over and back unchanged (checked).
- GPU path against CPU path in `experts_sparse`: test_experts_gpu re-run: widths 74 / 248, output 6.0e-3 / 4.9e-3
  (old code 6.8e-3 / 5.9e-3), every gradient gap smaller than the old code's, same experts picked, same loads;
  gpu_check experts 6.2e-3 / 8.4e-3 and 6.8e-3 / 8.9e-3; scratchpad check_compiled_layer (not re-run by the worker
  at the end; run here under the memory cap, which the script itself does not set): 0 of 8,192 pieces with other
  experts, output gap 3.5e-5.

**Verdict: OK.**

## 5. Attention gate, output layer, picker

- Gate in the qkv multiply (`loopslot.run_block`): the gate's 6 rows are appended to the weight, 6 zeros to the
  bias, the last 6 output columns are the gate scores; `arch.Block.forward` (the two own layers) is unchanged in
  the diff. test_block_gpu re-run: CPU 5.9e-8 / 1.5e-8 output, gradients 2.8e-7 / 4.9e-7; GPU output 0.0,
  gradients within 5.2e-3. Zero start [11]: test_gate_start_cpu (fresh model, after growing's copies, after an
  update). Loading a saved model overwrites the gate with the saved values, as it must.
- Compiled `head_loss` with `out_cap`: test_block_gpu: loss per position 9.5e-7, gradients within 2.9e-3 (16-bit);
  15.5 -> 4.9 ms per chunk, 1,009 -> 369 MB.
- Picker `_scores32`: gradient check of the registered operation in 64-bit passes; compiled, its gradients are
  3.4e-4 from the 64-bit ones (the two gradient multiplies still run in TF32, as before the change: only the
  forward scores were approved to change); the program-wide TF32 switch is still on afterwards. test_picker_gpu
  re-run: uncompiled 3.9e-7 and compiled 4.0e-7 off the 64-bit reference, 0 of 16,384 pieces with other experts;
  the old code 1.9e-4 and 20 pieces.

**Verdict: OK.**

## 6. Whole model, new code against ALL the old code (new check)

The worker's tests swap in one old file at a time. `tests/verify_whole_model_cpu.py` loads the old `arch`,
`grouped_mm`, `base`, `loopslot` and `loopslot5` together and compares with the new code on small models with the
options of all five plans (CPU, 32-bit, all 4 loops on, same weights, every weight moved off its start):

| run | training loss new / old | gradients, largest gap / largest value | scoring hidden states |
|---|---|---|---|
| A (dense) | 8.343599 / 8.343600 | 1.3e-3 (the tied word table only; next largest 8.1e-6) | 2.6e-4 |
| B (experts) | 8.356794 / 8.356794 | 3.7e-6 | 7.5e-5 |
| C (local layers) | 8.355880 / 8.355880 | 6.6e-4 | 3.1e-4 |
| D (local + sink) | 8.377499 / 8.377499 | 1.6e-4 | 1.1e-3 |
| G (exact copies) | 8.356964 / 8.356964 | 4.2e-5 | 1.9e-5 |

The gaps of 1e-4 to 1e-3 sit in the output layer's gradient: the hidden states are rounded to 16-bit before it
(also on the CPU), so a last-bit difference before that rounding becomes one 16-bit step (0.4%) in a few numbers.
The same check covers the document mask (new, no old code): a document inside a window of three gets the hidden
states it gets alone: 2.5e-6 (run B) and 3.2e-7 (run D, local layers + sink); without the mask 0.19 / 0.24.
**Verdict: the same maths.**

## 7. Harness changes

- `lab.Windows.next_cpu()` / `nls_lab.batch_now`: read against the old lines. The random draws come in the same
  order (text windows, then the mix choice, then the facts windows); the old code wrote the mixed-in windows into
  `x` and `y`, two views of one batch, which is the same as writing the whole window into the batch before its one
  copy to the card. test_small_cpu re-run: "the same batch either way: True".
- `facts._deal`: `rare[rng.integers(len(rare))]` for `rng.choice(rare)`. test_small_cpu re-run: 2 deals of 321,927
  documents identical, the same random stream afterwards, the same windows; 18.5 s -> 11.4 s here.
- `FastMuon.state_dict` / `load_state_dict`: momentum saved per parameter by its position in the groups; on load
  each comes back as a stack of one, and `step()`'s existing "set changed" branch puts them back into batches.
  test_small_cpu: 3 updates, saved, 3 more through a loop switch-on: 0.0 from the run never stopped (a fresh
  optimiser instead: 3.0e-2), 42 momentum entries. test_replicas_cpu: stop after update 5 and continue: 0.0.
  The step hook added in section 3 is not part of the saved state.

**Verdict: OK.**

## 8. replicas.py

- `average_gradients`: parameters without a gradient are skipped on every replica alike (loops that are off);
  big gradients one message each, small ones packed into one. `sum_across` adds the picker loads up inside
  `before_step`. `training_state` adds the loads up over the replicas, `load_training_state` gives them to replica
  0 and zero to the others, so the sum the next balance step sees is right. `identical` compares 64-bit sums of
  every saved tensor (a cheap check: it can miss differences that cancel inside one tensor).
- test_replicas_cpu re-run (2 and 4 processes, small run G model, 10 updates through every loop switch-on): 2
  replicas 0.0 between them and 0.0 from one process taking the batch in 2 chunks; stopped and continued 0.0; 4
  replicas 0.0 between them, 1.2e-4 from one process after one update; `identical` turns False when one replica is
  changed by 1e-3.
- Not testable here: NCCL and real multi-GPU runs (this is a one-GPU Windows laptop; the tests use gloo on the CPU).

**Verdict: OK on the CPU; the multi-GPU path itself is unverified.**

## 9. Attention masks built outside the compiled forward pass; text lengths

- Read `_attention_masks` against the old `attend`: a layer gets a mask exactly when it got one before (a local
  layer, or any layer when the model has a sink), keyed by its look-back; a global layer without a sink still
  takes the plain fused routine; with `doc_end` set every layer gets the document mask.
- verify_whole_model_cpu (section 6): runs C (local, no sink) and D (local + sink) equal the old code in training
  and in scoring; the document mask gives a document the hidden states it has alone.
- verify_compiled_state_gpu `masks` (GPU): the compiled pass on a **second batch whose documents end elsewhere** is
  1.2e-3 from the uncompiled pass; the first batch's masks would have given 3.6e-2 (30 times further); nothing is
  compiled again for the second batch. So the compiled program reads each batch's own mask. (The worker's lengths
  test always put the document ends at the same places, so it could not have noticed a mask that was kept.)
  The GPU's own mask routine (scoring path): a document inside a window against the same document alone 9.3e-4
  (without the mask 2.2e-2).
- Worker's `tests/test_lengths_gpu.py` re-run, all 13 parts (16 minutes, one process at a time, peak 1.02 GB): OK,
  same numbers as its log:
  - rotary tables: base 10,000 = the old tables bit for bit; `set_rope_base(1e6)` rewrites them in place; back to
    10,000 = the old again; carried by a saved state;
  - compiled block mask = uncompiled one at 1,024 (look-back 256 and all) and 2,048 (look-back 1,024);
  - attention against the written-out maths at 1,024 / 2,048 / 4,096 with local look-back, sink, document mask:
    outputs within 8.9e-7, gradients within 1.8e-6; at 16,384 (256 sampled positions) outputs within 6.0e-7,
    peak 0.16 GB;
  - sink in 16-bit [20]: new = old to 4 digits compiled (1.750e-4 / 1.219e-4 / 1.007e-4 at 1,024 / 4,096 / 16,384);
    uncompiled 1.864e-4 against the old 1.970e-4;
  - all 4 layouts compile and train, every weight has a gradient;
  - whole model at 1,024 / 2,048 / 4,096 / 16,384: compiles on the 1st / 2nd update [4, 0] each; 16,384 with
    documents and rotary base 1e6: peak 1.02 GB;
  - switch test: one compile per new (length, loops on), none for the rotary base switch, none on coming back.
- Full 50M size, compiled, 6 updates each (`gpu_check.py`; C and D were not run by the worker after the changes):
  see section 11.

**Verdict: OK.**

## 10. The six owner-approved behaviour changes: does each do what is described, and nothing more?

| change | what the code does (file) | evidence | verdict |
|---|---|---|---|
| [9] picker weight in 32-bit in `experts_sparse` | the weight multiplies the SwiGLU result in 32-bit, one rounding to 16-bit, before the down multiply (`arch.experts_sparse`); `experts_masked` untouched in the diff | test_experts_gpu: closer to the CPU 32-bit version than the old code at both widths; verify_whole_model_cpu run B 3.7e-6 | as described. Note: the SwiGLU product itself is now also formed in 32-bit from the 16-bit inputs (one rounding fewer than before); same kind of change, logged by the worker in fixes.md 2 |
| [11] gate starts at exactly 1 | `GPT.__init__` zeroes every `ogate.weight` after the start-value loop | test_gate_start_cpu: only the gate matrices differ from the old code at the same seed | as described |
| [16]/[49] picker scores in true 32-bit | `arch._scores32`: TF32 switched off around the forward multiply only; gradients as before | test_picker_gpu; verify_compiled_state_gpu `picker` | as described |
| [22]/[41] scoring and probe round only the loops that are on | `Model.train(False)` uses training's routine without refit or clamp; `snap_all` / `probe` cover `_loops_rounded()` | test_scoring_round (CPU and GPU) | **did more than described: see problem 2 below; now as described** |
| [37] clamp writes back only what it held back | `slot_round._store`, `_round_group` + `FastWSnap.__call__`, `_wsnap` | verify_round_edges_gpu (bit for bit), test_before_step_cpu, test_round_gpu | as described |
| [20] sink factor in 32-bit, rounded once | `arch.attend`; `masked_attention` with a sink (checks only) | lengths test `sink16`; gpu_check flex gradients | as described |

- **Problem 2 (fixed): scoring also re-chose the exact copies.** With [22]/[41] the worker made `model.eval()` call
  training's rounding routine, and that routine marks the exact copies afresh from the current shadows. The old
  scoring used the marks of the last training step. So with exact copies (run G, and the 500M benchmark plan):
  - final scores moved although all 4 loops were on: small run G model 2.731309 against the old code's 2.731461,
    376 of 1,474,560 weights at another value (verifier's first run of test_scoring_round; fixes.md 16 says so too);
  - a scoring call rewrote the `exc_*` marks, which are saved with the model: scoring changed the saved state.
  Neither is part of "round only the loops that are on".
  Fix (`loopslot5.FastWSnap.__call__` / `_on_gpu`: new argument `mark`, 6 lines; `Model.train(False)` passes
  `mark=False`): scoring keeps the marks of the last training step, as the old code did.
  Check (test_scoring_round, updated: its reference routine keeps the marks too; new assert that a scoring call
  leaves every saved tensor except the fixes unchanged; tighter limit on the old-code comparison): run G with 4
  loops on now 2.731461 = the old code's 2.731461, 0 weights at another value; runs B and G at 1-3 loops still
  bit for bit training's routine; training with and without scoring calls in between still 0.0 apart.
  GPU (run B, full size): 0 of 10.8M-43.4M weights differ from training's routine; rounding at a scoring call
  126.3 ms -> 1.7 ms. If the owner prefers fresh marks at scoring, it is one argument (`mark=False` -> default).
- **One more behaviour change exists that is not among the six: bug [34]** (fixes.md 1): with `round_from > 0`
  together with loop growing and `round_on_only`, loops that are off are now kept as copies during the precise
  phase too. No run plan uses `round_from > 0`, so no current number changes (test_before_step_cpu part 2 shows
  old and new differ only there). Left in place; for the owner to know.
- Theoretical only: in the Lloyd refit a weight more than 512 row sizes from zero counts as 512 (section 2).

## 11. bench_cloud.py, and the timings re-measured

Read against `nls_lab.one` and `replicas.py`:

- **Timing**: per segment: `before_step` on all replicas, the first pass (compiling, tile timing) through
  `replicas.same_tuning`, the warm-up updates, then `torch.cuda.synchronize` + a barrier, the peak-memory counter
  reset, the timed updates, synchronize + barrier again, and only then the clock is read. Compiling is outside the
  timed part as long as there is at least one warm-up update (the default is 3). An update is the real one:
  rounding with refit, compiled chunks, gradient averaging, clipping, FastMuon + AdamW.
- **Projection**: hours of a segment = its share of the run's pieces / measured pieces per second; the run = the sum
  over the segments. Re-computed the worker's table by hand: 23.1 + 10.1 + 31.6 + 31.3 + 37.3 + 89.6 + 10.9 = 233.9 h.
  The loop count the plan's growing gives at each segment's midpoint is asserted against the schedule.
- **Cost**: hours x GPUs x price per GPU-hour. Updates only (no scoring, saving, reading text), as the output says.
- **torchrun**: RANK / LOCAL_RANK / WORLD_SIZE as torchrun sets them; NCCL on GPUs, gloo on the CPU; one device and
  one memory cap per process; the recompile limit is raised to 32 and a hit stops the run. test_bench_cpu (2
  processes, started the way torchrun starts them): OK.
- **Problem 3 (fixed): the TFLOP/s of a masked segment was overstated.** The count took every piece as looking
  back over the whole window; with documents of about 3,000 pieces in a 16,384 window most of that attention work
  does not happen. The worker said so in fixes.md 15. How much: the old count is 2.55 times too high for the 50M
  run B model (56.6 TFLOP/s was really 22.2) and 1.30 times for the 500M plan. Run today on the laptop, the worker's
  own copy of the benchmark printed **65.19 TFLOP/s = 115% of the GPU's best multiply speed**, which cannot be.
  Fix (`bench_cloud.py`: new `pieces_behind`, 8 lines; `maths_per_piece` takes it instead of the window): attention
  is counted over the pieces each piece of the benchmark's own batch may really look at (its look-back, and with
  documents masked its own document). Check `tests/verify_bench_count_cpu.py`: without masks the count equals the
  closed form it replaced exactly (both plans, 4 windows, 1-4 loops: gap 0.0); on hand-made documents the pieces
  counted are exactly the pieces `arch.document_mask` allows. On the GPU, segment 7 now prints 22.87 TFLOP/s (38%).
  Pieces per second, memory and the projected hours never depended on the count.
- **Problem 4 (fixed, small): an update whose last chunk is smaller.** `first_pass` prepared only the full chunk
  size. With windows per GPU not a multiple of the chunk (not the default 8-GPU plan, but e.g. 6 GPUs), the smaller
  last chunk would have been compiled, and its tile sizes timed, inside the warm-up updates by every GPU on its
  own: GPUs could then settle on different routines, and the run would end at "the replicas have drifted apart".
  Fix: `first_pass` runs every chunk size an update has (3 lines). test_bench_cpu now uses 5 windows in chunks of 2
  (3 passes): OK, "all 2 replicas still hold the same model: True".

**Timings (laptop RTX 5070 Ti, all jobs alone on the GPU, 52-59 C)**

| what | worker's log | verifier's run |
|---|---|---|
| audit_phases, run B, 2 chunks, all 4 loops, one update | 0.433 s (later 0.447, 0.448, 0.429) | **0.440 s**, peak 6.8 GB |
| its parts: rounding / forward + backward / clipping / optimisers | 6.7 / 384.6 / 3.7 / 25.1 ms | 6.6 / 392.1 / 3.2 / 25.2 ms (+ batch 12.4 ms) |
| test_update_gpu B 2 (no waits between parts) | 0.400 - 0.424 s, 6.8 GB | 0.421 s, 6.8 GB, no waits |
| test_round_gpu: before_step with refit / without (4 loops) | 5.74 / 2.00 ms | 5.69 / 1.98 ms |
| rounding at a scoring call (4 loops), old -> new | 111.6 -> 1.5 ms | 126.3 -> 1.7 ms |
| head + loss per chunk, uncompiled -> compiled | 18.6 -> 5.6 ms, 1,009 -> 369 MB | 15.5 -> 4.9 ms, 1,009 -> 369 MB |
| one experts layer, uncompiled, old -> new | 4.00 -> 3.88 ms, 161 -> 136 MB | 3.84 -> 2.94 ms, 161 -> 136 MB |
| gpu_check 6 compiled steps: A / B / G | 0.474 / 0.428 / 0.417 s (audit_phases) | 0.49 / 0.43 / 0.44 s |
| gpu_check C / D (full 50M size; not run by the worker after its changes) | - | 0.40 / 0.38 s, 3.9 GB each, OK |
| check_round_compiled: 7 steps, eager vs fast path | 0.48% differ (0.91% eager vs eager), error 0.007045 | 0.55% (0.59% eager vs eager), error 0.007045 for all three |
| bench_cloud segment 2 (1,024, 2 loops) | 0.239 - 0.245 s, 133,671 - 137,382 pieces/s, 4.13 GB, 14.9 TFLOP/s | 0.217 s, 151,201 pieces/s, 4.13 GB, 16.38 TFLOP/s |
| bench_cloud segment 7 (16,384, documents masked) | 0.644 s, 50,868 pieces/s, 6.08 GB, "56.6 TFLOP/s" | 0.557 s, 58,816 pieces/s, **6.69 GB**, 22.87 TFLOP/s |

- Speeds agree with the log to within this laptop's run-to-run noise where the same script was run; the two
  benchmark segments came out 10-14% faster than logged (a cooler GPU, or the worker's later changes; not looked into).
- **One gap not explained: segment 7's peak memory is 6.69 GB here against 6.08 GB in the log.** It is the same in
  three runs here: with the benchmark as I changed it, with the worker's own copy of the benchmark, and with the
  picker's scores put back to the old plain multiply. So it comes neither from my edits nor from the picker change.
  The logged figure was taken earlier in the worker's session (fixes.md 15 says before the picker change); which
  later change added 0.6 GB at 16,384 pieces I did not find. The laptop cap is 10.3 GB, so it fits either way.

## 12. Code quality

- Leftovers: no debug prints, breakpoints or to-do marks in the changed files; the removed names (`_ROUND_COMPILED`,
  the `gmm3` operations, `return_lse`) are referenced nowhere outside `audit/original/`.
- Comments against code: read every changed docstring and comment. Two did not match:
  - `loopslot5._shadow_versions` said an optimiser step always raises the count (fixed with problem 1);
  - `arch.py`, above `_scores32`: "a fused multiply-and-add ... cost 27 ms per update". fixes.md 19 measured the
    two fused forms at +70 ms (scores and gradients) and +15 ms (scores only); 27 ms appears nowhere in the log.
    Reworded to cite the logged figures (comment only).
- fixes.md's time labels for its last sections ("about 01:00", "about 01:30") are later than the time the file was
  last saved (25 Nov 00:38): approximate labels, nothing more.
- `scratchpad/check_compiled_layer.py` sets no GPU memory cap (it imports only `arch`). I ran it through a small
  wrapper that imports `research/lab.py` first. Anyone re-running it should do the same.
- Nothing else needed changing: the new code is short, commented in plain words, and has no unused branches that I
  could find (`grouped_mm`'s `scatter=True` is still used, by `_SumK`).

## 13. For the owner to decide (nothing changed here)

1. **The score cap is missing from the training loss of any model with more than 8,192 word pieces** (so: the 500M
   plan, 16,384 pieces; not the 50M runs, 4,096 pieces). `base.Model.loss` (base.py, the `fused_linear_ce` line)
   takes the sliced-loss path on the GPU for such vocabularies, and that path does not go through `head()`, where
   `out_cap` is applied. Held-out scoring uses the same path; the facts quiz (`token_logprobs`) does apply the cap.
   The design doc's row says the cap is "also inside the sliced loss"; `research/fused_ce.py` has no cap. This is
   older than the worker's changes (the same line is in `audit/original/`), and fixing it changes numbers, so it is
   not touched. Two side effects for the cloud benchmark: the compiled output layer (fix 4, 18.8 -> 5.7 ms per
   chunk) does not apply at 16,384 pieces, and the benchmark's 500M timing runs the sliced loss, which no test on
   this laptop has run with the new code.
2. **Bug [34]** is a seventh behaviour change, for an option combination no plan uses (section 10).
3. **A future 500M trainer must raise PyTorch's limit on compiled copies**, as `bench_cloud.py` does (32, and
   stop with an error when it is reached). `nls_lab.py` leaves the default of 8; the 500M schedule needs 7 forward
   programs and 8 mask programs in one process. Past the limit PyTorch quietly runs uncompiled, and the uncompiled
   mask builder at 16,384 pieces is what filled the memory on 24 Nov.
4. The experts' tile choices now stay on disk until the routine's code changes. A choice timed on a hot or busy GPU
   stays too. To time them again: delete `~/.triton/cache/*/_fwd.autotune.json` and `_dw.autotune.json`.

## 14. Still unverified

- **Anything on more than one GPU**: NCCL, `torchrun` on 8 GPUs, replicas on real cards. Checked only with 2 and 4
  CPU processes (gloo).
- **The 500M model on a GPU**: it does not fit this laptop (9.28 GB before activations, cap 10.3 GB). Its forward
  pass has run once, on the CPU. On a GPU it takes the sliced-loss path (section 13, point 1), which no test here ran.
- **Cloud speeds and the projection for the real run**: the benchmark's arithmetic is checked, its numbers on an
  H200 are not.
- **Quality**: no training run was made (by instruction). Whether the six approved changes, or anything else, moves
  a trained model's scores is untested; the checks here show that the maths is the same, not what a run scores.
- **Long runs**: the longest thing run here is 14 updates on the CPU and 8 on the GPU. Heat and memory behaviour
  over hours is untested with the new code.
- **Linux**: everything ran on Windows.
- CUDA graphs: not added by the worker, so nothing to verify (scratchpad check_cg_same.py not run).

## 15. What the verifier changed

Backups of every file as found: session scratchpad `verify_backup/`.

| file | change | why | checked by |
|---|---|---|---|
| `research/nls/mech/loopslot5.py` | `make_optimizers`: a step hook on every optimiser (`_after_step`) marks the 16-bit weights out of date; `_shadow_versions`' description corrected | problem 1: a fused AdamW step does not raise PyTorch's change count | verify_compiled_state_gpu `stored`; test_stored_weights_gpu; test_update_gpu B 2 (no waits) |
| `research/nls/mech/loopslot5.py` | `FastWSnap.__call__` / `_on_gpu`: argument `mark`; `Model.train(False)` passes `mark=False` | problem 2: scoring re-chose the exact copies (moved run G's final score, changed the saved state) | test_scoring_round (CPU and GPU), test_before_step_cpu, check_exact, test_round_gpu, verify_round_edges_gpu |
| `research/492m/bench_cloud.py` | `pieces_behind` + `maths_per_piece(…, behind)`; `first_pass` over every chunk size; docstring | problems 3 and 4 | verify_bench_count_cpu; test_bench_cpu; segments 2 and 7 on the GPU |
| `research/arch.py` | one comment (the cost of the dropped picker forms) | did not match fixes.md | - |
| `audit/tests/test_scoring_round.py` | its reference routine keeps the marks; asserts that scoring leaves the saved state alone; tighter old-code limit | follows the fix of problem 2 | re-run, CPU and GPU |
| `audit/tests/test_bench_cpu.py` | 5 windows per process in chunks of 2 | exercises the fix of problem 4 | re-run |
| new: `audit/tests/verify_round_edges_gpu.py`, `verify_compiled_state_gpu.py`, `verify_whole_model_cpu.py`, `verify_bench_count_cpu.py` | the verifier's checks (sections 2, 3, 4, 5, 6, 9, 11) | | all end OK |
| new: `audit/verify.md` | this log | | |

None of these changes any number of a training run: the step hook and `mark` only decide which already-computed
values are used or kept (and `mark=False` puts run G's scoring back to the old code's numbers), the benchmark
changes touch a printed figure and the preparation before the clock, the rest is tests and a comment.

Re-run after the verifier's code changes, all OK: on the CPU test_bench_cpu, test_small_cpu, test_replicas_cpu,
test_gate_start_cpu, test_scoring_round, test_before_step_cpu, check_parts5, check_experts, check_masked,
check_local, check_engram, check_exact, verify_whole_model_cpu, verify_bench_count_cpu; on the GPU test_round_gpu,
test_stored_weights_gpu, test_update_gpu B 2, test_scoring_round gpu, test_lengths_gpu (13 parts), test_experts_gpu,
test_block_gpu, test_picker_gpu, gpu_check A B C D G, verify_round_edges_gpu, verify_compiled_state_gpu,
bench_cloud segments 2 and 7. (test_stored_weights_gpu, test_update_gpu, test_scoring_round gpu, gpu_check A B G
and the lengths test ran after the loopslot5 change, the only verifier change they exercise, but before the
one-comment edit of arch.py.)
Addendum to section 3: after a new rounding the compiled pass reads the new 16-bit weights (1.1e-2 from the
uncompiled pass; the first rounding's weights would give 1.1).

No training run was started. `research/nls/STOP` was not touched. Nothing was installed. No GPU job hung or
crashed; GPU jobs ran one at a time under the memory cap, 52-64 C throughout. No Python process is left running.
