# Speed fixes, 24 November 2026: running log

Implements research/492m/test50m/audit/report.md. Numbers in [brackets] are the report's finding numbers.
Originals of every changed file: `audit/original/` (and the session scratchpad's `fixes_backup/`).
Tests: `audit/tests/` (each is a script: `python -P test_<name>.py`, ends with "... OK").
Times: scratchpad `audit_phases.py` (one update, all 4 loops on, laptop RTX 5070 Ti), unless stated.

Baseline before any change (measured again at the start): model B, 2 chunks: 0.512 s per update
(rounding 42.6 ms, forward + backward 439.0 ms, clipping 3.4 ms, optimisers 25.9 ms), peak 8.6 GB.

## 1. The 4+11 rounding rewritten as GPU routines: [21] [38] [23] [24] [27], bug [34], [26] [29] [30]

**What changed**

- New file `research/slot_round.py`: the rounding as three Triton routines (`lloyd_sums`, `overshoot`, `store`), one
  GPU program per matrix row. They read the shadow weights where they are and write the clamped shadows, the fixes and
  the 16-bit weights where they are used. No stacking, no 64-bit code tables, no copies.
- `research/nls/mech/loopslot5.py`
  - `FastWSnap.__call__` / `_on_gpu`: on the GPU the rounding calls those routines. The compiled PyTorch version
    (`torch.compile(_round_group)`) is gone, and with it bug **[21]/[38]**: there is no PyTorch compile limit to run
    out of, Triton keeps one compiled routine per setting (loops on 1-4, clamp, exact) on disk. `_round_group` is
    unchanged and remains what the CPU runs and what the GPU routines are tested against.
  - **[23]/[24]**: the nearest value is found by comparing with the 10 midpoints in registers (same codes as
    searchsorted); nothing full-size is returned or copied.
  - Lloyd refit: the sums are added up as whole numbers (x in units of 2^-28 of a row size, 64-bit). Whole-number
    adds give the same total in any order, so the refit is now **the same bit for bit on every run and every GPU**
    (it used float adds in random order, [31]). The average is the same maths, more exactly summed. One theoretical
    difference: a weight more than 512 row sizes from zero counts as 512 in the average (keeps the sum inside 64
    bits); no real weight is anywhere near that (the reach clamp holds them within a few row sizes).
  - **[27]**: the `store` routine also writes each loop's weight exactly as the forward pass would add it
    (m + d + fix, rounded to 16-bit) into new `w16_*` buffers (not saved in model files). `Model.weight` hands these
    to the forward pass through `_Stored` (gradient to m and d unchanged) instead of adding three 32-bit matrices per
    layer per chunk. Safety: used only in training and only while current. `feats()` compares a change count of all
    shadows and fixes (`_shadow_versions`) with the count taken when the rounding wrote them; any optimiser step or
    in-place change makes them stale and the forward pass adds m + d + fix as before. Scoring never uses them.
  - **[26]**: picker balance for all layers in one batch: no `if load.sum() > 0` (it made the processor wait for
    the GPU 26 times per update; a layer with no load gets sign(0) = no change, so the result is identical).
  - **[30]**: `grow_fade` written with `fill_` (no wait), same numbers.
  - **[29]**: `_grow_copy` collects all copies and makes one `torch._foreach_copy_` call (same copies).
  - Bug **[34]**: with `round_from > 0` + growing + `round_on_only`, loops that are off are now copied during the
    precise phase too. Runs with `round_from = 0` (all current plans) are unchanged.

**Checks**

- `tests/test_round_gpu.py` (GPU, run B's and run G's full-size weights), against `_round_group`:
  - no refit, 1/2/3/4 loops on, clamp on/off: 3-6 of 10.8M-43.4M weights at a different value (exact ties, from the
    row size being added up in a different order); the other shadows agree to 1.5e-8; loops that are off and the value
    lists untouched; `w16 == (m + d + fix).bfloat16()` bit for bit.
  - Lloyd sums against sums made in 64-bit from PyTorch's assignment: counts differ by 3-6 weights in all (the same
    ties), every weight counted exactly once; two runs of the routine give identical sums (deterministic).
  - with refit: value lists within 1.3e-4 (two PyTorch runs: 6e-6 to 3e-5; the larger gap is one tie moving between
    two rarely used values).
  - exact copies (run G): 0 slots chosen differently, used unrounded and not held back.
  - 7 training-like steps: weights at a different value 1.18% (two runs of the old PyTorch code: 1.24%); rounding
    error 0.008690 for all three.
  - `before_step` at 10/30/60/80/95% of the run under `set_sync_debug_mode("error")`: no waits.
- `tests/test_stored_weights_gpu.py` (GPU, small A and B models): with and without the ready-made weights the loss
  and all 162 / 172 gradients are bit for bit the same uncompiled; compiled, the two differ less than either differs
  from the uncompiled pass (two compiled programs round 16-bit in-between results at different places); the weights
  are used only in training and only while current (after an optimiser step, an in-place change, in scoring, or a
  direct `features()` call they are not).
- `tests/test_before_step_cpu.py` (CPU, small A, B, G): 14 updates through loop growing with the old and the new
  `loopslot5`: every parameter and buffer identical after every `before_step` and every update. Bug [34]: new code
  copies in the precise phase, old code did not.
- Existing CPU checks check_parts5, check_experts, check_masked, check_local, check_engram, check_exact: all OK.
- scratchpad check_round_compiled.py (eager against the fast path, 7 steps): differing values 0.48% against 0.91%
  between two eager runs; rounding error 0.007045 for all.

**Times**

| | before | after |
|---|---|---|
| rounding step alone, 4 loops, with refit (test_round_gpu) | 31.7 ms | 5.4 ms |
| rounding step alone, 4 loops, no refit (last 10% of a run) | 22.5 ms | 1.75 ms |
| model B, 2 chunks, before_step | 42.6 ms | 6.4 ms |
| model B, 2 chunks, forward + backward | 439.0 ms | 435.2 ms |
| model B, 2 chunks, whole update | 0.512 s | 0.472 s |

Because of bug [21]/[38] the old rounding cost about 105 ms (uncompiled) in the last quarter of every growing run;
that is now 5.4 ms (1.75 ms after 90%).

---

**Status note, 24 Nov about 22:35.** The laptop hung (hard restart at 22:24) while `tests/test_lengths_gpu.py` was
running. All files were checked after the restart: every changed file compiles and is complete. Sections 2-9 below
log everything changed after fix 1, with what is verified and what is not yet. From here on: every GPU test sets the
per-process memory cap (as research/lab.py), GPU jobs run one at a time with nothing else beside them, and the
lengths test is split into parts that write a progress file.

## 2. Experts: [0] [12] [1] [8] [15], autotune [7] [50]

**What changed**

- `research/grouped_mm.py` (operations renamed `slinger::gmm4`, `gmm4_bwd`)
  - **[0]/[12]** `grouped_mm(..., sum_k=True)`: new `_SumK` autograd function. Forward: the slot-order result
    (16-bit, as before) and its sum per piece in 32-bit, which torch.compile merges with the following steps.
    Backward: the per-piece gradient (rounded to 16-bit once) is read where it is by the gradient routines
    (`_gmm_bwd(..., at=PIECE)`); no (pieces x 4, width) result is kept for the backward pass and no per-slot copy of
    the gradient is made.
  - **[1]** measured, not assumed (scratchpad `exp/bench_align.py`, each layout tuned on its own, 16,384 pieces):
    padding the 74-wide SwiGLU result to 80 and making the down matrix contiguous makes the three down routines
    17-36% faster (forward 0.179 -> 0.148 ms, input gradient 0.192 -> 0.122 ms, weight gradient 0.173 -> 0.132 ms).
    Padding the 148-wide up result made the up forward **slower** (0.173 -> 0.238 ms) and a strided weight gradient
    was slower too, so those are left as they were. `x` may now be wider than K.
  - **[7]/[50]** `@triton.autotune(..., cache_results=True)`: the chosen tile sizes are kept on disk, so later runs
    use the same routines and skip the timing runs. New key part `SIZE` (rows, as a power of two): without it a
    choice timed on a small test was reused for training-size multiplies (seen: up forward 27% slower). `tuning()` /
    `use_tuning()` hand one process's choices to others (multi-GPU: all GPUs must run the same routines).
  - Not done: [3] (tile shapes / BM tunable), [5] (grid order), [6] (SwiGLU in the kernel), [10] (split-K). See the
    final report.
- `research/arch.py` `experts_sparse`: the picker weight goes on the SwiGLU result in 32-bit, the product is rounded
  to 16-bit once (the down multiply's input); SwiGLU computed from the 16-bit pre-activations in 32-bit;
  **[8]/[15]** sort keys as 8-bit (`assert experts <= 256`); the CPU branch does the same maths.
  Behaviour item [9] untouched otherwise: `experts_masked` still rounds its weights to 16-bit as before.

**Checks**

- `tests/test_experts_gpu.py`: against the CPU one-expert-at-a-time 32-bit version, expert widths 74 and 248: output
  gap new 6.0e-3 / 4.9e-3 (old code 6.8e-3 / 5.9e-3), every gradient gap smaller than the old code's; the same
  experts picked and the same loads counted as the old code; masked against sparse on the GPU within 1.5e-2;
  compiled against uncompiled 0 pieces with other experts; no waits. One layer uncompiled 4.00 -> 3.88 ms, 161 -> 136 MB.
- CPU: check_experts (against the one-piece-at-a-time reference, 64-bit) and check_masked: OK.
- Not yet re-run after this change: gpu_check.py A B G, check_compiled_layer.py.

## 3. Attention gate in the qkv multiply [14]

- `research/nls/mech/loopslot.py` `run_block`: the gate's 6 rows are appended to the qkv matrix (and 6 zeros to
  its bias), one multiply, the last 6 columns are the gate scores. Only in the 24 stored layers; the two own layers
  (`arch.Block.forward`) are unchanged.
- `tests/test_block_gpu.py`: against the old `run_block`: CPU 32-bit output 1.5e-8, gradients 4.9e-7; GPU 16-bit
  output identical (0.0), gradients within 5.2e-3 (one 16-bit step is 3.9e-3).

## 4. Output layer + score cap + loss compiled [25] [44]

- `research/nls/mech/base.py`: new `Model.head_loss(h, y)` (the same lines as before); `compile_head` class switch
  (False in base, True in `loopslot5.Model`): whenever training runs the compiled `features()`, `head_loss` is
  compiled too. Other mechanisms are unchanged.
- `tests/test_block_gpu.py`: compiled against uncompiled at run B's shapes: loss per position 9.5e-7; gradients
  within 2.9e-3 (they come out of 16-bit multiplies; one step is 3.9e-3); no waits;
  **18.8 -> 5.7 ms per chunk**, peak memory 1,009 -> 369 MB.

**Time after 2-4 together** (model B, 2 chunks): 0.472 -> **0.438 s** per update (forward + backward 435.2 ->
399.8 ms), peak 8.6 -> **6.8 GB**. Not yet measured: A, G, 4 chunks.

## 5. Harness waits and facts source [39] [46]

- `research/lab.py`: `Windows.next_cpu()` (the windows in pinned memory before the copy); `next()` calls it.
- `research/nls/nls_lab.py` `batch_now`: mixed-in fact windows are written into the batch before its one copy to
  the card (two copies of their own made the processor wait for the GPU every update).
- `research/nls/facts.py` `_deal`: filler words drawn by index, `rare[rng.integers(len(rare))]`: the same draws as
  `rng.choice(rare)` (checked: same values and same generator state over 400k interleaved draws), 11x faster per draw.
- `tests/test_small_cpu.py`: written; its first run failed for a reason in the test itself (the old facts file looks
  for the tokenizer relative to its own folder). **Not verified yet.**

## 6. FastMuon momentum saved [32]

- `loopslot5.FastMuon.state_dict` / `load_state_dict`: every parameter's momentum, by its position in the groups.
  Maths unchanged. [28] (fewer passes) not done.
- Test in `tests/test_small_cpu.py` (part 3) and `tests/test_replicas_cpu.py` (stop and continue): **not verified yet.**

## 7. Multi-GPU (replicas) [31]

- New `research/nls/mech/replicas.py`: `count`, `sum_across`, `average_gradients` (no DistributedDataParallel: loops
  that are off have no gradient on any replica and are skipped on all alike), `same_tuning`, `training_state` /
  `load_training_state` (model state, rotary base, picker loads, optimiser states).
- `loopslot5.Model.before_step`: the picker loads are added up over the replicas before the balance step.
- The Lloyd refit is whole-number sums (fix 1), so it is the same on every GPU.
- `tests/test_replicas_cpu.py` (gloo, 2 and 4 processes, stop and continue): first run **failed an assert**; cause
  not yet looked at. **Not verified.**

## 8. Text lengths, rotary base, document mask

- `research/arch.py`: `Cfg.rope_base`; `GPT.set_rope_base()` rewrites the rotary tables in place;
  `document_mask(idx, window, eot)`; `masked_attention(..., allowed)`; `attend` uses a given mask.
- `loopslot5.Model.doc_end` and `_grow_features`: masks built once per look-back ([18]); document masks when
  `doc_end` is set.
- `tests/test_lengths_gpu.py`: **the laptop hung while this test ran.** Nothing in it is verified. Suspected: the
  block mask for 16,384 pieces is built as a full (t, t) table with 64-bit index tables (several GB), with no memory
  cap in the test.

## 9. Cloud benchmark

- New `research/492m/bench_cloud.py` and `research/492m/bench_500m.json`. **Not run yet.**

## 10. After the restart (from 22:35): results so far

Safeguards in place: `tests/common.py` imports research/lab.py (memory cap: 86% of the card for the process);
`bench_cloud.py` sets the same cap; GPU jobs one at a time, nothing beside them; `tests/test_lengths_gpu.py` is in
parts, each in its own process, with a progress file `tests/lengths_progress.log` written before and after every step.

- CPU, all OK: `test_small_cpu.py` (facts source: 321,927 documents identical over 2 deals, same random stream, 2
  deals 23.5 -> 13.9 s; mixed-in windows: same batch; FastMuon continued from its saved state: difference 0.0, a fresh
  optimiser 3.0e-2), `test_before_step_cpu.py`, check_parts5, check_experts, check_masked, check_local, check_engram,
  check_exact.
- CPU, OK after a fix: `test_replicas_cpu.py`. The first run showed a real flaw: each replica's picker loads are its
  own counts, so a state saved from one replica held only its share. Fixed in `replicas.training_state` (adds the
  loads up over the replicas; `load_training_state` gives them to replica 0 and zero to the others). Results:
  2 replicas, 10 updates through all loop switch-ons: replicas bit for bit the same (0.0) and the same as one
  process taking the batch in 2 chunks (0.0); stopped after update 5 and continued: 0.0 from the run never stopped;
  4 replicas: bit for bit the same as each other (0.0); from one process with 4 chunks 1.5e-4 after one update (the
  message library adds 4 gradients in its own order; the last-bit difference goes through Muon's 16-bit
  orthogonalising).
- Cause of the hang, very likely: `arch.block_mask` built the mask for 16,384 pieces as a full (t, t) table with
  64-bit position tables (several GB), in a test without a memory cap. Fixed: on the GPU the masks are made by a
  compiled `create_block_mask`, which works block by block (`arch._make_mask`). Checked: compiled mask = uncompiled
  mask at 1,024 (look-back 256 and all) and 2,048 (look-back 1,024).
- Extra, found by the lengths test: with a sink, torch.compile built the whole forward pass twice (the deprecated
  `return_lse=True` shows a one-time warning whose "shown" flag was guarded). `arch.attend` now uses
  `return_aux=AuxRequest(lse=True)`: same lse, one compile ([17], first half).
- `test_lengths_gpu.py` parts done so far: rotary tables OK (base 10,000 = the old tables bit for bit; set_rope_base
  in place; carried by a saved state); attention against the written-out maths at 1,024 / 2,048 / 4,096 with local
  look-back, sink and document mask: outputs within 8.9e-7, gradients within 1.8e-6; whole model at 1,024 (compiled
  against uncompiled loss 5.1e-5, no compile on the 2nd update) and 2,048. Still to run: 4,096, the switch test,
  16,384.
- `test_lengths_gpu.py`, all 11 parts now done, all OK (23:01):
  - attention at 16,384 (256 sampled positions against the written-out maths, local look-back / sink / document
    mask): outputs within 6.0e-7; peak memory 0.16 GB (the compiled mask writes no big table);
  - whole small model, compiled, 2 updates each: 1,024 / 2,048 / 4,096 / 16,384 (16,384 with document mask and rotary
    base 1e6: peak 1.03 GB), one compile on the first update, none on the second;
  - switch test through the schedule (1,024 x 1 and 2 loops, 2,048 x 2 and 3, 4,096 x 3 and 4, then rotary base 1e6,
    then back to 2,048 x 3): one compile per new (length, loops on); **none** for the rotary base switch and none
    when a segment comes back.

## 11. Final checks and times (23:05-23:45, after all changes)

**Existing checks, all OK**

- `gpu_check.py A B G`: flex gradients against the written-out maths within 7.0e-7 (look-back 256, sink), experts
  against the CPU 32-bit version: output 6.2e-3 / 6.8e-3, gradients 8.4e-3 / 8.9e-3 (limits 3e-2 / 5e-2), experts
  never wait for the processor, 6 compiled steps of A, B and G OK (G: exact copies 7,584 of 10,838,016 = 0.070%).
- CPU: check_parts5, check_experts, check_masked, check_local, check_engram, check_exact: OK.
- `tests/test_update_gpu.py B 2`: after warm-up **no step of a whole training update waits for the processor**
  (rounding, 2 compiled chunks, clipping, FastMuon + AdamW); peak 6.8 GB against a 10.3 GB cap.
- Not re-run after the restart (their code did not change after their last OK run): `tests/test_round_gpu.py`,
  `tests/test_stored_weights_gpu.py` (ran OK before the gate/head change; the stored-weight path itself is unchanged),
  scratchpad check_compiled_layer.py, check_round_compiled.py, check_cg_same.py (CUDA graphs were not added).

**Time per update, all 4 loops on** (scratchpad audit_phases.py, which waits for the GPU after each part; laptop
RTX 5070 Ti; best 16-bit multiply 61.5 TFLOP/s)

| model, chunks | before | after | faster | peak memory before -> after | useful maths per second |
|---|---|---|---|---|---|
| A (dense), 2 | 0.541 s | 0.488 s | 1.11x | - -> 8.2 GB | 21.3 -> 23.7 TFLOP/s |
| A (dense), 4 | 0.550 s | 0.474 s | 1.16x | - -> 4.7 GB | 21.0 -> 24.4 |
| B (experts), 2 | 0.518 s | 0.433 s | 1.20x | 8.6 -> 6.8 GB | 12.2 -> 14.6 |
| B (experts), 4 | 0.540 s | 0.428 s | 1.26x | - -> 3.9 GB | 11.7 -> 14.8 |
| G (experts + exact), 2 | 0.519 s | 0.417 s | 1.24x | 8.6 -> 6.8 GB | 12.2 -> 15.2 |
| G (experts + exact), 4 | not measured | 0.474 s | | 3.9 GB | 13.3 |

Parts, model B, 2 chunks: rounding 42.6 -> 6.7 ms; forward + backward 439.0 -> 384.6 ms; clipping 3.4 -> 3.7 ms;
optimisers 25.9 -> 25.1 ms. Without the waits audit_phases adds between the parts, the same update takes 0.400 s
(`test_update_gpu.py`). Run-to-run noise on this laptop is a few percent (G at 4 chunks came out slower than at 2 in
one run each; the GPU was at 59 C by then).

On top of the per-update times: in the last quarter of every loop-growing run the old rounding ran uncompiled (bug
[21]/[38], about +60 ms per update there); that is gone.

Per-run scoring (held-out 2.9 s x 20, probe 0.2 s x 20, facts quiz 136 s): **not changed and not re-measured**
([40], [45], [48] not done). The facts source's mid-run stall ([46]) goes from about 12 s to about 7 s per deal.

## 12. Owner-approved behaviour change: the attention gate starts at exactly 1 [11]

- `research/arch.py` `GPT.__init__`: after the start-value loop (which gave the gate matrices random values, std 0.02,
  so gates started between about 0.8 and 1.2), every `ogate.weight` is set to 0 again. Zeroed after the loop and not
  skipped inside it, so every other weight gets exactly the same starting value from the same seed as before.
- Nothing else re-randomises the gate: `loopslot.Model.__init__` touches only qkv/o/up/down; `loopslot5` only gives
  `loop_d` random starts; `_grow_copy` copies a loop's gate from the loop it copies (zeros at the start); the harness
  and model loading do not initialise anything.
- `research/492m/LOOPED_4P11_DESIGN.md`, gate row: now says the gate starts at exactly 1, and that the facts gain
  (20.2 -> 28.0) was measured with the old random start, so the exact-1 start itself is untested.
- `tests/test_gate_start_cpu.py`, OK: run B's full-size model, fresh: 26 gate matrices all 0, every gate exactly 1;
  same seed in old and new code: of 68 parameters only the 4 gate matrices differ; a small run-B model: gates still 0
  after loop growing's copies; one update: smallest gate gradient 2.1e-3, every gate matrix moved (gates then between
  0.981 and 1.019).
- **Results change**: new runs start with gates at 1. Runs A-G trained so far used the random start.

## 13. Owner-approved behaviour change: the picker's scores in true 32-bit [16] [49]

- `research/arch.py` `expert_choice`: compiled (training, and CUDA graphs if ever used) the scores are one fused
  multiply-and-add pass in 32-bit, `(x.unsqueeze(1) * W).sum(-1)`: no matrix-multiply routine, so TF32 cannot apply
  whatever the program-wide switch says. Uncompiled (held-out scoring, facts quiz, checks) the multiply routine runs
  with TF32 switched off around it (`_no_tf32`, which puts the switch back). TF32 is unchanged everywhere else.
- `research/492m/test50m/gpu_check.py` `experts_check`: no longer switches TF32 off for the check; comment updated.
- `tests/test_picker_gpu.py` (TF32 on, as in training; 16,384 pieces; 64-bit reference), OK:

  | | chosen experts' weights off the 64-bit reference | pieces with other experts than the 64-bit picks |
  |---|---|---|
  | uncompiled | 3.9e-7 | 0 of 16,384 |
  | compiled | 2.9e-7 | 0 of 16,384 |
  | code before the change (TF32) | 1.9e-4 | 20 of 16,384 (64-bit margins up to 6.3e-5) |

- **Results change**: run B (and G) were trained with TF32 picker scores; the 32-bit version is untested for quality.
- Time per update before / after: see section 14.

## 14. Attention masks built outside the compiled forward pass (extra; [18])

- Found by the benchmark's 16,384 segment on run B's model: with document masks on layers without a sink the
  compiled forward pass failed ("AOTAutograd does not support tracing graphs that mutate the autocast state"). The
  same failure hit local layers without a sink and no documents, which is run C's layout (scratchpad
  `exp/diag_doc.py`: 3 of 4 layouts failed). Cause: the masks were built by a do-not-compile call inside the
  compiled forward pass, inside its 16-bit (autocast) block, which cut the compiled program in two there.
- `loopslot5.Model.feats` now builds the masks first (`_attention_masks`), outside the compiled part; the compiled
  forward pass only reads them. A direct `features()` call (scoring) builds them itself as before.
- After the change all 4 layouts compile and train (sink + documents; local, no sink; local, no sink, documents;
  no sink, no local, documents). Now part `layouts` of `tests/test_lengths_gpu.py`.
- I could not tell whether run C's layout already failed before today's changes (its 24 Nov gpu_check passed with the
  old code, so my restructuring of the mask lines may have exposed it). It works now.

## 15. Cloud benchmark on the laptop (50M run B's model, 1 GPU, 32,768 pieces per update, 3 timed updates each)

`python -P research/492m/bench_cloud.py --config research/492m/test50m/run_B.json --pieces-per-update 32768
--chunk-pieces 16384 --updates 3 --warmup 2 --segments N` (one segment per process here, to keep GPU jobs short):

| segment | window | loops | s per update | pieces/s | peak GB | TFLOP/s (share of 61.5) |
|---|---|---|---|---|---|---|
| 0-20B | 1,024 | 1 | (not kept) | about 240,000 | | |
| 20-25B | 1,024 | 2 | 0.239 | 137,382 | 4.13 | 14.9 (25%) |
| 25-40B | 2,048 | 2 | 0.249 | 131,731 | 4.13 | 18.6 (32%) |
| 40-50B | 2,048 | 3 | 0.369 | 88,780 | 5.47 | 17.6 (32%) |
| 50-60B | 4,096 | 3 | 0.440 | 74,476 | 5.47 | 21.8 (37%) |
| 60-78B | 4,096 | 4 | 0.587 | 55,781 | 6.81 | 21.0 (35%) |

(Measured before the picker change of section 13. The 16,384 segment first failed: section 14.)
| 78-80B | 16,384, documents masked, rotary base 1e6 | 4 | 0.644 | 50,868 | 6.08 | 56.6 (the count ignores the mask, see note) |

Note on the last row: the useful-maths count takes every piece as looking back over the whole window; with documents
of about 3,000 pieces the masked attention skips most of that work, so the TFLOP/s figure of a masked segment is
overstated. Pieces per second, memory and the projected hours are measured and are right.
Every run ended with "all 1 replicas still hold the same model: True". Whole-run projection for this 50M model on
this laptop (sum of the segments): 23.1 + 10.1 + 31.6 + 31.3 + 37.3 + 89.6 + 10.9 = about 234 hours for 80B pieces
(a figure only to show the arithmetic works; the 50M runs train on far fewer pieces).

## 16. Owner-approved behaviour change: scoring rounds as training does [22] [41]

- `loopslot5.Model.train(False)`: with loop growing and `round_on_only`, the scoring rounding is now training's own
  routine (`FastWSnap(fit=False, clamp=False)`), which rounds the loops that are on only. Other configurations keep
  the per-matrix `snap_all` as before. With exact copies the routine marks them afresh from the current shadows
  (the old scoring used the marks of the last training step); the next `before_step` marks them again anyway.
- `snap_all` / `_wsnap` (the per-matrix path with statistics, used by `probe()`): cover `_loops_rounded()` loops
  (the loops that are on with `round_on_only`, else all); `probe()`'s likeness and rounding error are over those
  loops (one loop on: likeness 1, there is nothing to compare).
- `tests/test_scoring_round.py` (CPU, small models with run B's and run G's options), OK:
  - at 1, 2, 3, 4 loops on, after real updates: the weights scoring uses are bit for bit what training's routine
    gives (0 different); in 16-bit also 0 different from training's routine with its clamp on; in the old code's
    scoring nearly every weight was at another value with 2 or 3 loops on (run G, 3 loops: 1,099,733 of 1,105,920;
    score 3.92072 now, 3.91712 the old way);
  - all 4 loops on: run B's score identical to the old code's (2.693484); run G 2.731309 against 2.731461 (the
    exact-copy marks are now the current ones, 376 of 1,474,560 weights differ);
  - training unaffected: 5 updates with scoring and probe calls in between against without: difference 0.0 (B and G);
  - probe: 1 loop on: likeness 1.0; 2 loops on: likeness and rounding error equal to those worked out from the 2
    loops directly.
- **Results change**: held-out curve points and probe numbers between 25% and 75% of a run. Those of runs A and B
  were measured the old way. Final scores of runs without exact copies are unchanged; with exact copies (run G)
  they move slightly (marks from the current shadows).

## 17. Owner-approved behaviour change: the clamp writes back only what it held back [37]

- `research/slot_round.py` `_store` (GPU): a difference d_p is rewritten only if its weight lay beyond its value
  list's reach (`held`); all others are left bit for bit, and their fix and 16-bit weight are computed from the
  untouched shadow. Exact copies are never held back, as before, and are now not rewritten either.
- `loopslot5._round_group` + `FastWSnap.__call__` (CPU / reference) and `_wsnap` (per-matrix path): the same rule.
  The old non-density `FastSnap` path is unchanged (not used by any current plan).
- Checks: `tests/test_before_step_cpu.py` against the old code (CPU, small A / B / G, 14 updates): differences held
  back (52,173 / 52,010 / 13,534) have exactly the old code's values; those not held back (about 14M each) are bit
  for bit unchanged, where the old code moved them by up to 7.5e-9 / 1.5e-8; everything else bit for bit the same.
  `loopslot5._check_wfast(double=True)`: fast against per-matrix path in 64-bit after 6 refits with clamp: 0.0.
  check_exact, check_parts5, check_experts OK. GPU: see section 19.

## 18. Owner-approved behaviour change: the sink's factor in 32-bit, rounded once [20]

- `research/arch.py` `attend`: `(a.float() * sigmoid(lse - sink)).to(a.dtype)`; `masked_attention` with a sink:
  the weights stay in 32-bit and the result is rounded once (in 32-bit and 64-bit checks this is the same as before).
- Only runs with `attn_sink` (run D) are affected. check_local (CPU, sink against the extra-key maths) OK.
  GPU checks: section 19.

## 19. GPU checks after the owner-approved changes (25 Nov, 00:00-00:45)

- **Picker, final form** (replaces the description in section 13): `arch._scores32`, a registered operation that
  switches TF32 off around the multiply when it runs, used compiled and uncompiled alike; its gradients are the two
  usual matrix multiplies as before. Two earlier forms were measured and dropped: a fused multiply-and-add for scores
  and gradients (model B, 2 chunks: 0.503 s per update, +70 ms) and the same for the scores only (0.448 s).
  `tests/test_picker_gpu.py`: uncompiled 3.9e-7 and compiled 4.0e-7 off the 64-bit reference, 0 of 16,384 pieces
  with other experts; the old code 1.9e-4 and 20 pieces. `gpu_check.py B` with TF32 left on: experts against the CPU
  32-bit version 6.2e-3 / 8.4e-3 (width 74), 6.8e-3 / 8.9e-3 (width 248): as before.
- **Time, model B, 2 chunks** (audit_phases): before the picker change 0.433 s; after, three runs: 0.447, 0.448
  (fused scores), 0.429 s; model A (no picker) drifted from 0.488 to 0.504 s in the same hour. So the picker change
  is inside this laptop's run-to-run noise of about 4%. `tests/test_update_gpu.py B 2`: still no waits; 0.424 s.
- **Clamp [37]**, `tests/test_round_gpu.py` (now under the memory cap; it frees its model copies with the collector):
  GPU and PyTorch roundings rewrite the same differences (0-4 of up to 43M differ, exact ties) and leave all others
  bit for bit; exact copies are left untouched; w16 = m + d + fix exactly; 7 steps: 1.43% of weights at another
  value against 1.62% between two PyTorch runs, rounding error 0.008690 for all; `before_step` 5.74 ms with refit,
  2.00 ms without (unchanged), no waits.
- **Scoring [22]/[41]**, `tests/test_scoring_round.py gpu` (run B's full-size model): at 1/2/3/4 loops on, 0 of
  10.8M-43.4M weights differ from training's routine (0-3 in 16-bit once training's clamp is applied); the old code's
  scoring had nearly every weight at another value with 1-3 loops on (score at 2 loops 7.2195 now, 7.2132 the old
  way) and 12 of 43.4M with 4 loops on (6.759697 against 6.759802). The rounding at a scoring call: **111.6 ms ->
  1.5 ms**. After a scoring call w16 = m + d + fix exactly.
- **Sink [20]**, `tests/test_lengths_gpu.py sink16` (16-bit, as training): average gap to the 32-bit written-out
  maths, new / old code: 1.750e-4 / 1.750e-4 at 1,024, 1.219e-4 / 1.219e-4 at 4,096, 1.007e-4 / 1.007e-4 at 16,384
  (compiled code already kept the factor in 32-bit inside its merged step, so compiled training is unchanged);
  uncompiled (scoring) 1.864e-4 against 1.970e-4: slightly closer. Time per call 0.05 / 0.09 / 0.22 ms, the same as
  the old code. Model at 1,024: 4 compiles on the first update, 0 on the second (no new recompiles). gpu_check
  flex gradients with sink: 7.0e-7 / 6.3e-7.
- **Lengths**, after the mask change: `layouts` all 4 OK; model at 16,384 with documents OK (peak 0.94 GB);
  benchmark segment 7 OK.
- Extra observation, not changed: a loop model and its rounding helper (`_wfast`) point at each other, so a model
  that is dropped is only freed when Python's collector runs. gpu_check.py's `del model` between runs therefore does
  not free it at once. Harmless for training (one model per process).

## 20. Not done, and why

- **CUDA graphs** ([33] [42] [43]): not added. Making them safe needs long test runs across loop switch-ons with
  memory near the cap, on a laptop that hung once tonight; and the largest thing they would have hidden (the
  uncompiled head, 13 ms per chunk) is now compiled. The risks stand as written in the report.
- **[2]** (triton_op / wrap_triton), **[3]** (tile shapes), **[5]** (grid order), **[6]** (SwiGLU inside the
  multiply), **[10]** (split weight-gradient): not done. [1] was measured before being applied and half of it made
  things slower, so each of these needs its own measurement; together the review put them at 5-15 ms.
- **[13]** (GQA without copying keys and values): not done; it first needs a check that cuDNN accepts it on this
  Windows build, else attention silently falls to a slow routine.
- **[28]** (FastMuon in fewer passes): not done (about 3 ms; bit-exactness against the old optimiser would be lost).
- **[40] [45] [48] [47]** and the second half of **[17]** (per-run scoring: facts quiz, compiled held-out scoring,
  far-back quiz batching, compiling later loop counts before the clock): not done. Per-run scoring times are as
  before, except that the rounding at each scoring call is 110 ms shorter (section 19).
- **[36]** (exact copies' top-k per matrix): unchanged; run G's rounding step is 12-14 ms against B's 6.7 ms.
- **[51]** (facts quiz prefix check switched off): unchanged.
- **Sharding the rounding or FastMuon across GPUs**: not done. The rounding is now the same on every GPU without
  any message (whole-number sums), and its Lloyd sums could be shared out exactly (they are whole numbers), but that
  path cannot be tested here. FastMuon's results would have to be sent to every GPU each update (about 2 bytes per
  trained number, several GB at 500M), which costs more than the orthogonalising it saves.

## 21. Last CPU round (25 Nov, about 01:00), after every change

All OK: `test_gate_start_cpu`, `test_before_step_cpu`, `test_scoring_round`, `test_small_cpu`, `test_replicas_cpu`
(2 replicas: 0.0 between them and from one process; stop and continue: 0.0; 4 replicas: 0.0 between them, 1.2e-4
from one process after one update; `replicas.identical` is True and turns False when one replica is changed),
check_parts5, check_experts, check_masked, check_local, check_engram, check_exact.

- `tests/test_bench_cpu.py` (2 processes, gloo, started as torchrun starts them): its first run **hung**: the
  benchmark's solo first pass on replica 0 called `before_step`, which adds the picker loads up over the replicas, so
  replica 0 waited for a message the other never sent. Fixed in `bench_cloud.py` (`before_step` runs on all replicas
  together, then `replicas.same_tuning` with a pass that sends nothing) and written into `same_tuning`'s
  description. Second run OK: both segments timed, "all 2 replicas still hold the same model: True", projection and
  cost printed, results file written.
- `tests/dry_500m_cpu.py`: the 500M looped configuration (`research/492m/bench_500m.json`) builds: 601.4M trained
  32-bit numbers (the shared and the 4 loops' shadows, own layers, tables), 100.8M stored 4+11 slots x 4 loops,
  rotary tables for 16,384 pieces; one rounding step and one forward pass run on the CPU (loss 10.137, 4 loops on).
  Memory one GPU needs before any activations: trained numbers 2.24 GB, their gradients 2.24 GB, FastMuon momentum
  2.03 GB, AdamW 0.41 GB, fixes 1.50 GB, 16-bit weights 0.75 GB, exact-copy marks 0.09 GB: **9.28 GB**. That does
  not leave room for a training update under this laptop's 10.3 GB cap, so no GPU dry run of the 500M was tried.

## 22. Files

Changed: `research/arch.py`, `research/grouped_mm.py`, `research/lab.py`, `research/nls/nls_lab.py`,
`research/nls/facts.py`, `research/nls/mech/base.py`, `research/nls/mech/loopslot.py`,
`research/nls/mech/loopslot5.py`, `research/492m/test50m/gpu_check.py`, `research/492m/LOOPED_4P11_DESIGN.md`
(the gate row only).
New: `research/slot_round.py`, `research/nls/mech/replicas.py`, `research/492m/bench_cloud.py`,
`research/492m/bench_500m.json`, `research/492m/test50m/audit/fixes.md`, `research/492m/test50m/audit/tests/`
(common.py, 13 test scripts, dry_500m_cpu.py, lengths_progress.log).
Not changed: the run plans, `research/492m/test50m/evals.py`, `research/fused_ce.py`.
Originals: `research/492m/test50m/audit/original/` and the session scratchpad's `fixes_backup/`.

## 23. Last GPU round (25 Nov, about 01:30), after every change: all OK

- `bench_cloud.py`, segment 20-25B again after its fix (section 21): 0.245 s per update, 133,671 pieces/s, 4.13 GB.
- `tests/test_experts_gpu.py`: as in section 2 (new gaps to the CPU 32-bit version smaller than the old code's at
  both widths; same experts picked, same loads; compiled against uncompiled 0 pieces with other experts).
- `tests/test_block_gpu.py`: as in sections 3 and 4 (head + loss 18.6 -> 5.6 ms per chunk, 1,009 -> 369 MB).
- `tests/test_stored_weights_gpu.py` (small A and B): uncompiled, with and without the ready-made weights bit for bit
  the same; compiled, loss gap 0.0 / 9.5e-7 and gradients closer to each other than to the uncompiled pass. The
  test's rule for "current" was brought in line with section 16: after a scoring call the 16-bit weights are current
  again (scoring now rounds with training's routine, which writes them; checked equal to m + d + fix exactly); after
  a probe (per-matrix path) they are not used.
- No training run was started at any point; `research/nls/STOP` was neither created nor removed.

---

# 25 November, second round (after the verifier's pass, see verify.md)

Snapshot of the files as they were before this round: scratchpad `fixes_backup/before_cap_rope_limit/`.

## 24. Owner-approved behaviour change: the score cap inside the sliced loss

- The problem: above 8,192 word pieces (the 500M: 16,384) `base.Model.loss` uses the sliced loss
  (`research/fused_ce.py`), which never calls `head()`, where the cap (cap x tanh(score / cap)) is applied. The 500M
  would have trained and been held-out-scored without its cap, while the facts quiz (through `head()`) had it.
- `research/fused_ce.py`: `fused_linear_ce(hidden, weight, targets, bias=None, cap=None)`. With a cap each slice's
  scores are capped in 32-bit exactly as `head()` does it, and the gradient is multiplied by the tanh's slope
  (1 - tanh^2). With no cap (None or 0) nothing differs from before.
- `research/nls/mech/base.py`: class attribute `out_cap = None`; `loss()` passes `self.out_cap` to the sliced loss
  (`loopslot5.Model` sets it from its `out_cap` option). Held-out scoring calls the same `loss()`.
- `research/492m/LOOPED_4P11_DESIGN.md`, score cap row: now says where the cap is applied and that the sliced-loss
  cap is checked against the `head()` path but not yet trained with.
- `tests/test_cap_gpu.py` (GPU, 16,384 word pieces), OK:
  1. synthetic scores with 6% beyond +-30: sliced loss with the cap 32.52594, written out 32.52594 (64.061 without
     the cap); gradients against the written-out maths: hidden states 2.9e-3, output matrix 2.3e-3, bias 1.4e-3
     (they go through 16-bit multiplies; the sliced loss's own self-check allows 1e-2);
  2. no cap (None, 0, and without a bias): loss and all three gradients **bit for bit** the old sliced loss;
  3. a small loop model with 16,384 word pieces and out_cap 30, compiled forward: training loss (sliced) 31.64223,
     unsliced `head_loss` 31.64223; all 172 gradients within 1.6e-3; held-out scoring 31.64105 and the facts quiz's
     route 31.64105 (153.283 with no cap);
  4. one chunk (16 texts of 1,024 pieces, width 1,280, 16,384 word pieces), forward + backward, on the laptop:
     old sliced loss 79-88 ms, new without a cap 88 ms, **new with the cap 120 ms** (131 ms before two passes were
     trimmed); peak memory 384 MB, with the cap 448 MB.
- **Results change**: only models with more than 8,192 word pieces and an `out_cap` (the 500M). The 50M runs
  (4,096 word pieces) do not use the sliced loss and are unchanged.
- Cost to know about: the cap adds about 32-41 ms per 16,384 positions here (7 more passes over each slice's score
  table would have been 43 ms; 5 are left). A compiled slice would merge them; not done (it would change the other
  users of the sliced loss, lab.py's 124M runs, at rounding level).

## 25. Owner-approved behaviour change: rotary tables worked out in 64-bit

- `research/arch.py` `GPT.set_rope_base` (the only place the tables are built, at the start and at a base switch):
  angles and their cos / sin in 64-bit, then stored in the tables' own 32-bit.
- `tests/test_lengths_gpu.py tables` (CPU), OK: largest error at any position 0-16,383 against a 64-bit reference:
  base 10,000: now 3.0e-8, before (32-bit angles) 6.0e-4 (worst at position 15,641); base 1,000,000: now 3.0e-8,
  before 5.7e-4 (worst at 15,706). Building the tables takes 0.6-0.9 ms. Rewritten in place; the base is carried by
  a saved state.
- `tests/test_lengths_gpu.py rope` (GPU, window 1,024, 4 loops on): after switching the base from 1e4 to 1e6
  mid-run: 0 compiles on the next updates; time per update 51.5 ms before, 53.1 ms after (the same within noise).
- **Results change**: every model's tables. For the 50M runs' window (positions 0-1,023) the largest change against
  the old table is 3.6e-5, more than a last bit: the old 32-bit angles were already that far off near position
  1,000. Runs made before and after this change differ from the first update on.

## 26. Compile limit 10 in the benchmark

- `research/492m/bench_cloud.py`: `torch._dynamo.config.recompile_limit = 10` (was 32), with the count in a comment;
  `tests/test_lengths_gpu.py` uses 10 as well. `nls_lab.py` is untouched (PyTorch's default of 8).
- The count, measured (`tests/test_bench_versions_gpu.py`, GPU, 13 minutes): the benchmark's own `main()` over all 7
  segments in one process, with the 500M configuration made 128 wide (same layers, local / global layout, sink,
  experts, exact copies, Engram, 16,384 word pieces) and windows per update and per pass in the real proportions
  (64 / 32 / 16 / 4 windows per GPU, 2 passes each). With the limit at 10 and "stop if a function needs more" on, it
  ran through. Compiled versions per function:

  | function | versions | what they are |
  |---|---|---|
  | the forward pass (`Model.features`) | **7** | one per segment (window x loops on) |
  | the mask builder (`create_block_mask`) | **6** | look-back 1,024 and whole window at 1,024; the same two again at 2,048, which PyTorch then compiles for any length, so 4,096 needs none; the two document masks at 16,384 |
  | head + loss (`head_loss`) | 0 | not used above 8,192 word pieces (the sliced loss is not compiled) |

  13 compiled programs in all, nothing else. **10 covers them, with 3 to spare** (the mask builder needs 6, not the
  8 expected).
- The one case that can need more: if the windows per GPU are not a multiple of the windows per pass, the last pass
  of an update is smaller and (as the verifier's warm-up of every chunk size shows) the forward pass is compiled
  for it too. With the default options on 8 GPUs (1,048,576 pieces, 32,768 per pass: 128 / 64 / 32 / 8 windows, all
  multiples) this does not happen. With, say, 6 GPUs it would, up to 14 forward versions; the benchmark then stops
  with PyTorch's "recompile limit" error. Not raised: for the owner to decide.
- Seen while counting: after the first change of length, PyTorch compiles the forward pass for flexible sizes
  (its automatic choice). A trainer compiled the same way behaves the same; not changed.
- The test's two expected numbers (6 and 13) were set from this run; it was not run a second time after that edit.

## 27. Second round: other checks, all OK

- CPU: `test_bench_cpu` (2 processes, limit 10), `test_gate_start_cpu`, `test_before_step_cpu`,
  `test_replicas_cpu`, `test_lengths_gpu.py tables`, check_parts5, check_experts, check_masked, check_local,
  check_engram, check_exact.
- GPU: `test_cap_gpu.py`, `test_lengths_gpu.py rope`, `test_bench_versions_gpu.py` (see above),
  `test_update_gpu.py B 2`: no step waits for the processor, 0.415 s per update, peak 6.8 GB.
- Files changed in this round: `research/fused_ce.py`, `research/nls/mech/base.py`, `research/arch.py`,
  `research/492m/bench_cloud.py`, `research/492m/LOOPED_4P11_DESIGN.md` (score cap row),
  `tests/test_lengths_gpu.py`; new `tests/test_cap_gpu.py`, `tests/test_bench_versions_gpu.py`.
- No training run; no process left running; no hang (GPU 53-62 C throughout).

---

# 25 November, third round: scoring compiled

Snapshot of the files as they were before this round: scratchpad `fixes_backup/before_compiled_scoring/`, and (kept,
because a test runs the old model code from there) `audit/original/before_compiled_scoring/`.

## 28. Scoring runs compiled: [17] second half, [40], [45], [48]

**Why.** Run C (local layers) spent 420 s outside training against run B2's 215 s. Scoring ran uncompiled: every
small step of the 26 layers launched one by one, and FlexAttention, uncompiled, builds the full (pieces x pieces)
score table in every local layer. Measured on the saved models: one held-out scoring took 1.93 s on B2 and 8.07 s on
C; the facts quiz 115.5 s and 198.0 s.

**What changed**

- `research/nls/mech/base.py`: a Model may set `compile_scoring = True` (`loopslot5.Model` does). Then, once the
  harness has compiled `features()` for training, scoring (eval mode) runs through two compiled programs of its own:
  `score_features` (the forward pass) and `score_loss` (output layer, score cap, loss per piece). They are the same
  functions under names of their own, because PyTorch counts compiled versions per function: scoring's versions do
  not count against training's. They are compiled for fixed shapes only (`dynamic=False`), so the count is exact:
  one version per shape of text. Their inputs are made contiguous first: a slice of a batch (the harness's
  `chunk[:, :-1]`) otherwise gets a version of its own for the same shape (checked on the CPU).
  New `next_logprobs(idx, nxt)`: the log-probability of the next piece at every position (= minus `head_loss`), for
  the facts quiz. `token_logprobs` is unchanged; a mechanism with its own `token_logprobs` cannot switch
  `compile_scoring` on (an assert says so).
- `research/nls/mech/loopslot5.py` (`feats`): compiled scoring always runs all 4 loops. A loop that is not on yet has
  fade 0, and x + 0 * (y - x) = x exactly, so it adds nothing; in exchange held-out scoring needs **one** compiled
  program for the whole run, not one per number of loops on (each takes 35-45 s to build the first time). Checked
  bit for bit, see below. Training still skips the loops that are off.
- `research/nls/facts.py`: for a model that scores compiled, the quiz's 496,000 sequences go in batches of one
  fixed shape (1,024 sequences, each filled up to the longest one's 31 pieces), with the scores summed per row on
  the GPU and fetched once at the end (`_scores_fixed`). The filling comes after every scored piece, and a piece
  never sees what comes after it. Two shapes (short / long sequences) would save 10 s of scoring and cost a second
  program (35-45 s), so one. For every other model the old loop runs as it was (`_scores`, the same lines moved).
  For all models: prompts and candidates are tokenised in two calls, not 62,000 (5.2 s -> 2.1 s, identical pieces;
  the line `assert ... or True`, which checked nothing, went with the loop).
- `research/492m/test50m/evals.py`: the model is loaded with the harness's compile switch, so scoring runs compiled.
  Near/far loss takes the loss per piece from `model.loss` (the same maths, now through the compiled programs). The
  far-back quiz runs 16 questions per pass, not one, and scores only the last piece. Compiled, the questions are
  rows of whole 1,024-piece windows (the question, then filling), so the whole file needs one compiled program, the
  same one near/far uses; uncompiled (CPU smoke test) they keep their own length. The questions are drawn in the
  old order, so they are the same questions.
- `research/arch.py` (`attend`): FlexAttention is now always asked for its standard routine
  (`kernel_options={"BACKEND": "TRITON"}`). **A bug found on the way (extra):** for texts shorter than 128 pieces
  PyTorch picks another routine ("decoding"), and the installed Triton cannot build it ("Block pointers have been
  removed"), so a compiled forward pass with a local layer or a sink could not run on a short text at all. The
  quiz's 30-piece texts hit this as soon as scoring was compiled. From 128 pieces on, PyTorch chose the standard
  routine anyway, so training is not affected (checked below).
- `research/nls/nls_lab.py`: one line of its help text. No code changed; the compile limit stays at PyTorch's 8.
- Not changed: the probe. It is no forward pass (it rounds the weights once more and compares the loops), and takes
  0.03 s (1 loop on) to 0.14 s (4 loops) per call, about 2 s per run.

**Compiled versions over a whole run** (`tests/test_scoring_compiled_gpu.py run C2` / `run D`: the harness's steps
at every stage of an 8,000-update run - updates with 1, 2, 3 and 4 loops on, held-out scoring and the probe after
each, the facts quiz at the end, then evals.py's two scores; with PyTorch set to stop if any function passes its
limit). Limit 8 per function, untouched:

| function | run C2 | run D (sink) | what they are |
|---|---|---|---|
| training forward (`features`) | 4 | 4 | one per number of loops on |
| training head + loss (`head_loss`) | 1 | 1 | |
| scoring forward (`score_features`) | **2** | **2** | held-out batches (16 x 1,024); the quiz's batches (1,024 x 30) |
| scoring head + loss (`score_loss`) | **2** | **2** | the same two shapes |
| mask builder (`create_block_mask`) | 2 | 4 | per look-back and length (C2: 512 at 1,024 and at 30; D: 256 and whole window at both) |

evals.py added none there (it has the held-out shape). In its own process it needs 1 + 1, and up to 2 masks.

**Same results?** Saved models `t50_B2_new` (all global) and `t50_C_local` (look-back 256), each scored the old way
(nothing compiled, the old quiz loop, evals.py as it was) and compiled, in separate processes
(`test_scoring_compiled_gpu.py old NAME`, then `new NAME`):

| | B2 old way | B2 compiled | C old way | C compiled |
|---|---|---|---|---|
| held-out loss (16 batches) | 2.443129 | 2.443102 (-2.7e-5) | 2.430411 | 2.430360 (-5.1e-5) |
| near loss / far loss | 2.5481 / 2.4074 | 2.5481 / 2.4074 | 2.5379 / 2.3942 | 2.5378 / 2.3941 |
| probe | | identical | | identical |
| far-back, right at 100 / 400 / 900 | 0.7233 / 0.2000 / 0.0433 | 0.7267 / 0.2067 / 0.0433 | 0.7500 / 0.2867 / 0.0500 | 0.7500 / 0.2867 / 0.0467 |
| far-back, picks changed of 300 | | 2 / 4 / 0 | | 0 / 4 / 2 |
| facts quiz, right over all 31,000 items | 0.1218 | 0.1225 | 0.1132 | 0.1128 |
| facts quiz, answers changed | | 138 (79 to right, 59 to wrong) | | 117 (52 to right, 65 to wrong) |
| facts quiz, summary numbers that differ, of 102 | | 58, by at most 0.0134 | | 46, by at most 0.0134 |

- The losses agree to 1e-4 or better. A compiled scoring repeats exactly from run to run (B2 scored twice: the same
  numbers to the last digit shown).
- **The two quizzes do not give identical picks, and no faster scoring can.** They pick the best of 16 candidates,
  and where two candidates are close, the pick turns on the last rounding. Measured (`noise NAME`, on every 15th
  quiz item, all against the old loop uncompiled in batches of 256):

  | what was changed | B2: a score moves by | B2: answers changed | C: a score moves by | C: answers changed |
  |---|---|---|---|---|
  | old loop, batches of 64 instead of 256 (still uncompiled) | 0.023 | 4 of 2,068 | 0.026 | 5 of 2,068 |
  | old loop, input table nudged by 0.1% | 0.063 | 8 | 0.066 | 10 |
  | compiled | 0.053 | 6 | 0.062 | 14 |
  | far-back at 100: uncompiled, 16 questions per pass | 0.012 | 1 of 300 picks | 0.010 | 1 of 300 |
  | far-back at 100: compiled | 0.020 | 2 | 0.021 | 0 |

  So the old code's own answers move as soon as its batch size does, and compiled scoring moves a score about as
  much as changing the input by 0.1% does (rounding a number to 16-bit moves it by 0.2% on average). The model
  amplifies such changes: a piece whose 4th and 5th expert score nearly alike switches expert. In the full quiz,
  half of the changed answers had the right candidate within 0.04 of the best wrong one the old way (in
  log-probability; a candidate's score is a sum over a few pieces); the widest were 1.24 (B2) and 3.71 (C), the rare
  pieces that switch expert. Exact ties for first place: 11 (B2) and 5 (C) the old way, 8 and 4 compiled. Changes go
  both ways: overall accuracy moves by +0.0007 and -0.0004, a summary number (150-450 items each) by at most 2
  items. The same shows in the record: the far-back line written for `t50_C_local` on 24 Nov (0.7533 / 0.2833)
  already differs by one pick each from the old code today (0.7500 / 0.2867), after the rotary tables went to
  64-bit. **Numbers scored compiled and uncompiled should not be compared more closely than this.**
- Scoring while loops are still off (`loops NAME`: 1, 2, 3 and 4 loops on, uncompiled against compiled on 2
  held-out batches): gaps -1.6e-4 / -1.6e-5 / -1.5e-4 / -4.4e-5 on C and +1.9e-4 / +4.8e-5 / -7.3e-5 / -9.3e-5 on
  B2 (rounding averages to about 1e-4 over 2 batches, a third of that over 16); one compiled program for all four;
  and with the loops that are off given other weights (3 times as large, all layer weights + 0.5) the result is the
  same **bit for bit**.

**Times** (seconds; "building" = making a compiled program, paid once per run and shape)

| part | B2 old | B2 compiled | C old | C compiled |
|---|---|---|---|---|
| held-out scoring, each (20 per run) | 1.93 | 0.86 | 8.07 | 0.80 |
| facts quiz (scoring alone) | 115.5 | 55.3 | 198.0 | 53.2 |
| evals.py near/far loss | 2.19 | 0.90 | 8.27 | 0.79 |
| evals.py far-back quiz | 48.1 | 3.0 | 90.4 | 2.9 |

Building, per compiled program: 44.5 s the very first time on this machine (both models); 33.9 / 34.9 s (held-out)
and 33.3 / 32.6 s (quiz) in the first run of a new configuration (C2 / D, measured in the `run` tests); 7-10 s when
a run of the same configuration has been made before (PyTorch keeps compiled programs on disk).

Per run of 8,000 updates (20 held-out scorings, the quiz, the probes), from the numbers above:

| | old | compiled, first run of a configuration | compiled, same configuration again |
|---|---|---|---|
| local layers (C, C2, D) | about 360 s | about 140 s (C2 measured: 34 + 20 x 0.9 + 85 + 2) | about 90 s |
| all global (B2) | about 155 s | about 140-165 s | about 90 s |

So: a large gain for the runs with local layers (the reason for this change). For an all-global model the first run
of a configuration gains nothing (building the two programs costs what the faster scoring saves); a later run of
the same configuration does.
evals.py per model: 50 s (B2) / 99 s (C) -> 4 s plus one building (about 10 s after a run of that configuration,
up to 45 s otherwise).

**Training unchanged** (`test_scoring_compiled_gpu.py train PLAN before`, twice, then `train PLAN`; plans C2 and D;
2 updates as the harness makes them, 4 loops on, from the same start on the same batch, in separate processes, the
old model code read from `audit/original/before_compiled_scoring/`):

- Forward pass: every piece's loss of the first update (4 chunks, 32,768 pieces) **the same bits**, old code against
  today's, both plans.
- Gradients of the first update: the same bits for 443 of 444 tensors (C2) and 469 of 470 (D). The one that differs
  is the piece table's, and it differs just the same between two runs of the old code (the GPU adds that gradient
  up in whatever order it arrives). After 2 updates the weights are 2.5e-3 (C2) and 2.4e-3 (D) of their size apart;
  two runs of the old code: 2.5e-3 and 2.3e-3.
- One of the three second runs of the old code (C2) repeated only 14 of 444 gradients, with no code changed between
  the runs. I did not find the cause; it is a property of the code before this round.
- What was touched in the training path, in full: the option on the FlexAttention call (the same routine as before
  from 128 pieces on); `loopslot5.feats` remembers and puts back the number of loops on (it changes it only while
  scoring compiled); in `base.Model.loss` the uncompiled branch goes through a helper that is the old call while
  training. The update code (rounding, optimisers, harness) is not touched.
- `tests/test_update_gpu.py B 2`: 0.409 s per update (0.415 before), no step waits for the processor, peak 6.8 GB;
  `C 4`: 0.397 s, peak 3.9 GB. `gpu_check.py B C D`: 0.44 / 0.42 / 0.40 s per update, flex gradients against the
  written-out maths within 1.5e-6.

**Other checks, all OK.** GPU, one at a time: `test_cap_gpu`, `test_scoring_round.py gpu`,
`test_stored_weights_gpu`, `test_lengths_gpu.py attention 1024 / sink16 / layouts / model 1024`,
`verify_compiled_state_gpu` (the verifier's), scratchpad check_compiled_layer and check_round_compiled (both run
through `lab` for the memory cap). check_cg_same not run (CUDA graphs were never added). CPU (GPU hidden):
`base.py` (now also checks `next_logprobs` against `token_logprobs`), `facts.py check`, `test_small_cpu` (new part
4: for a model that does not score compiled, the quiz's summary equals the original file's), `test_scoring_round`,
`test_before_step_cpu`, `test_gate_start_cpu`, `test_replicas_cpu`, `test_bench_cpu`, `test_lengths_gpu.py tables`,
check_parts5, check_experts, check_masked, check_local, check_engram, check_exact.

**Not done / to know**

- Held-out scoring compiled does not pay by itself on an all-global model in a 50M-size run: 20 scorings save
  about 21 s, building costs 35-45 s the first time. It is on for all loop models all the same: one rule, and it
  is what a longer run (the 500M) wants.
- Sharing the prompt between a quiz item's 16 candidates (about 3 times fewer pieces to score) would need a
  key-value cache through all 26 layers; not built.
- Short test runs of a few updates now also pay the building of the scoring programs (once per run).
- GPU 51-64 C throughout, a cooling wait before every job, one job at a time, the memory cap on in every script
  (peak 6.8 GB in the update test, 0.9-4.4 GB elsewhere). No training run; `research/nls/STOP` neither created nor
  removed; `evals.jsonl` and the saved models not written to; nothing installed; no process left running.

Files changed in this round: `research/nls/mech/base.py`, `research/nls/mech/loopslot5.py`, `research/nls/facts.py`,
`research/492m/test50m/evals.py`, `research/arch.py`, `research/nls/nls_lab.py` (help text only),
`tests/test_small_cpu.py`; new `tests/test_scoring_compiled_gpu.py`, `audit/original/before_compiled_scoring/`.
The test keeps its `old NAME` and `new NAME` results in the system temp folder (`scoring_compiled_*.npz`, 4 MB each).

---

# 25 November, fourth round: speed, phase 1, first part (the experts' routines and FastMuon are still to do)

Backups of the files as they were before this round: `work/fixes_backup/before_speed_phase/` (on D:). From this round
on the compile caches, experiments and logs are on D: (`work/cache/`, `work/exp/`); nothing new went to C:.

Safety, as ordered during the round: every GPU job ran under `timeout 900` through `work/exp/job.sh` (refuses to
start if another python.exe is running or C: has under 20 GB free; waits until the GPU is below 54 C); CUDA-graph
jobs had a 75% memory cap and stopped themselves at 80% held; one Python job at a time, CPU jobs included.
GPU 51-64 C throughout; no hang; nothing killed by the watchdog; no training run.

## 29. What was done, with the measured gain of each

All times: one whole update as the harness makes it (rounding, forward + backward in chunks, clipping, optimisers),
all 4 loops on, median of 24 updates after warm-up (fastest in brackets). The laptop's spread within one job is
about +-3%, so a difference of a few ms is inside the noise. Scratch script `work/exp/time_update.py`.

| | B2 model, 2 chunks | B2 model, 4 chunks | C2 model, 4 chunks |
|---|---|---|---|
| before this round | 412.4 ms (385.5), 7.21 GB held | 425.4 (405.6), 4.32 GB | 408.2 (387.3), 4.45 GB |
| shared key/value heads [13] | 412.5 (385.6): no gain, not kept on this path | - | 403.0 (385.2), 4.21 GB |
| + CUDA graphs (switch, off by default) | 403.2 (378.0), 7.81 GB | **400.9 (377.7), 4.64 GB** | **377.5 (362.6), 4.53 GB** |

**[13] Keys and values no longer copied to 6 heads: kept for FlexAttention, not for cuDNN.**
`arch.attend` now takes k and v with 3 heads; the copy (`per_query_head`) moved inside it, and the two callers
(`arch.Block.forward`, `loopslot.run_block`) no longer make it.
- FlexAttention (local layers, sink): reads the 3 shared heads itself (`enable_gqa`). One attention call, forward
  + backward, 16 x 1,024: 1.76 -> 1.49 ms. Run C2's model: 408.2 -> 403.0 ms per update and 0.24 GB less held.
  Check (`tests/test_speed_phase_gpu.py gqa`, look-back 256 / sink / both): output and the queries' gradient the
  same bits as with the copy; keys' and values' gradients 2.7e-3 to 5.3e-3 apart (largest difference / largest
  value): each shared head's gradient is now added up in 32-bit and rounded once, before it was two rounded 16-bit
  gradients added. Below two 16-bit rounding steps (7.8e-3).
- cuDNN (all-global layers, runs A and B): checked first, as asked. cuDNN alone accepts 6 query heads on 3
  key/value heads at every length tried (30 to 4,096), with the same bits as the copy. But inside the model it
  stopped with **"CUDA error: misaligned address"** when v came as it is (a view into the joint q/k/v result). With
  whole copies of q, k and v it ran, and an update of B2 then took 412.5 ms against 412.4: no gain. **So the cuDNN
  path keeps the copy** (comment in `attend`). The flash and memory-efficient routines refuse shared heads.

**[47] No compiling inside the clock; compile caches in one fixed folder.**
- `research/lab.py` sets `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` to `work/cache/inductor` and
  `work/cache/triton` in the project (on D:), unless set by hand. `evals.py` now imports `lab` too (same folders,
  and the memory cap it did not have), except in its CPU smoke mode.
  **Found on the way:** in a new Triton cache folder nothing compiles ("Failed to find C compiler"): Triton brings
  its own compiler (TinyCC) but looks for it in Python's main site-packages, and here Triton is installed in the
  user's. `lab.py` points `CC` at the bundled compiler if nothing else is set. (The old cache on C: only worked
  because its helper had been built before.) The old caches on C: are untouched.
- New `Model.compile_ahead(idx, y)` (base: nothing; `loopslot5`: one forward + backward pass at each loop count
  still to come, gradients dropped after each, expert loads / loops on / fades put back). `nls_lab.one` calls it in
  its last untimed pass, right after `before_step`. Check (`test_speed_phase_gpu.py ahead B2`): 3 programs built
  in 108 s (new cache); **0 of 595 weights and buffers changed**, no gradient left; the updates at shares 0.25,
  0.5, 0.75 and 0.8 then spent 0.00 s compiling.
- What it buys: run C2's 2,323 training seconds held about 50 s of compiling at the three switch-ons (its 5%
  segments there took 105 / 146 / 187 s against 95.5 / 133 / 167 s). Those seconds now fall before the clock. The
  time from start to finish is the same in a first run of a configuration; a repeat finds the programs on disk.
- Limit: built for the state at the start of the run (rounding on or off as at share 0). A run whose rounding
  starts later would still compile its rounded programs at that point.

**CUDA graphs ([33] [42] [43]): work, proven on B2 and C2 at 4 chunks, added as a switch that is off by default.**
`cuda_graphs=true` in a run's config: `nls_lab.one` compiles the forward pass with `mode="reduce-overhead"`,
copies every new gradient out of the graph's memory after each chunk but the last (`base.own_gradients`: looks at
every parameter every time, so a first gradient in a later chunk is covered), and sets the memory cap to 75% of the
card. Scoring stays as it was (its own programs, no graphs).

| what was tried | result |
|---|---|
| smallest shape first (2 windows per chunk), for memory | 140.6 -> 95.1 ms per update; 2.10 GB held against 1.94 |
| 4 chunks | B2 425.4 -> 400.9 ms (-5.8%), 4.64 GB held; C2 403.0 -> 377.5 ms (-6.3%), 4.53 GB |
| 2 chunks | B2 412.4 -> 403.2 ms (-2.2%), **7.81 GB held** (under the 75% cap of 8.95, but close): use 4 chunks |
| memory at each switch-on (B2, 4 chunks, shares 0.24 / 0.26 / 0.51 / 0.76) | 2.00 / 2.83 / 3.73 / 4.70 GB held: the earlier loop counts' graphs do **not** pile up (4.64 GB with the 4-loop graph alone) |
| a run's stages with compile_ahead and scoring in between (`flow`, C2 and B2) | 4.22 -> 4.90 GB (C2), 4.34 -> 4.95 GB (B2); no update compiles |
| results against no graphs (`graphs`, third update from the same weights) | B2 and C2: forward the same bits; gradients the same bits for 443 of 444 tensors, the 444th (the piece table) 7e-8 apart, exactly as between two runs without graphs |
| the gradient-clone rule left out on purpose | PyTorch stops with "accessing tensor output of CUDAGraphs that has been overwritten": a missed clone is an error, not a silent wrong number. (It caught one: `compile_ahead` first kept gradients from one loop count to the next.) |
| graphs on part of the update | this is what the switch does: the compiled forward + backward only. Head + loss, rounding and optimisers stay outside (6.5 + 25.6 + 3.5 ms for rounding, optimisers and clipping, most of it Newton-Schulz multiplies): a graph of their own was not built |
| one graph for all loop counts (loops as fades) | not built: every update would then run all 4 loops. By C2's recorded times per update (0.148 / 0.239 / 0.332 / 0.417 s at 1-4 loops) a run would take 3,336 s of training, not 2,272 |
| sharing the pool, freeing old graphs, recording only the 4-loop graph | not needed: nothing piles up (row 4) |
| `max-autotune-no-cudagraphs` | B2, 4 chunks: 421.2 ms (403.6) against 425.4 without it and 400.9 with graphs: about 1%, inside the noise. The gain of `reduce-overhead` is the graphs |
| a hand-recorded `torch.cuda.CUDAGraph` of the fixed-shape parts | not tried |

Why 4 chunks: graphs take away the processor's launch work, about 6 ms per chunk at these sizes, and 4 chunks with
graphs are as fast as 2 chunks with them while holding 3.2 GB less. Without graphs 2 chunks are faster (412 against
425 ms), which is why the plans use 2 for B2. So the gain against today's B2 plan is 412.4 -> 400.9 ms (-2.8%), and
against C2's (already 4 chunks) 408.2 -> 377.5 ms (-7.5%) with the shared heads.
Not proven: 2 chunks through the switch-ons; a real run (none was started). First-pass gradients differ in the last
bits between any two processes now and then (cuDNN's attention gradient; seen without graphs too).

**Per run of 8,000 updates** (2,000 at each loop count; training seconds, measured per loop count on this laptop):

| ms per update at 1 / 2 / 3 / 4 loops on (median of 12) | 8,000 updates |
|---|---|
| B2 as its plan runs it (2 chunks, no graphs), final code: 137.6 / 228.8 / 317.8 / 411.8 | 2,192 s |
| B2 with `cuda_graphs` and 4 chunks: 128.5 / 221.9 / 304.8 / 401.0 | 2,112 s (-3.6%) |
| C2 as its plan runs it (4 chunks, no graphs), final code (shared heads): 136.8 / 225.2 / 316.5 / 401.7 | 2,160 s |
| C2 with `cuda_graphs`: 136.8 / 215.8 / 300.3 / 367.9 | 2,042 s (-5.5%) |

These are on one repeated batch of random pieces; a real run is about 4% slower per update (data, mixing in the
facts, heat): the recorded runs give 2,238 s (B2) and 2,276 s (C2) for the same sum, plus 58 s and 47 s of
switch-on compiling inside the clock. On the recorded runs' own scale:

| | today (recorded) | after this round, plans as they are | with `cuda_graphs` (and 4 chunks) |
|---|---|---|---|
| B2, training seconds | 2,301 | about 2,243 (the 58 s of compiling now fall before the clock; per update unchanged: 412.4 -> 411.8 ms) | about 2,160 |
| C2, training seconds | 2,323 | about 2,246 (47 s of compiling before the clock; shared heads -1.3%) | about 2,125 |
| C2, start to finish | 2,445 | about 2,415 (the compiling is still paid, before the clock, in a first run of a configuration) | about 2,295 |

Held memory with graphs at 1 / 2 / 3 / 4 loops: B2 1.99 / 2.82 / 3.74 / 4.67 GB, C2 1.89 / 2.68 / 3.63 / 4.60 GB
(without: C2 1.84 / 2.59 / 3.29 / 4.14 GB; B2 in 2 chunks 3.18 / 4.40 / 5.76 / 7.11 GB).

**No cool-down (item 10).** `nls_lab.py` queue: the fixed 5-minute rest after every run is gone (constant and
sleep removed). Kept: the note of the temperature at the start and the hottest during each run; the wait for the
GPU to be under 50% busy before a run; after a run of over 15 minutes, the wait until the GPU is back at 55 C
(the queue's temperature check before the next run; `NLS_NO_COOL_WAIT=1` skips it, as before); the 15-minute break
after 110 minutes of runs.

**Not done in this round** (nothing of these was started; the round went to the CUDA-graph options, [13], [47] and
moving the work to D:): **[2]** grouped multiply as `triton_op`, **[3]** tile shapes / BM, **[5]** grid order,
**[6]** SwiGLU inside the up routine, **[10]** row split for the weight gradients, **[28]** FastMuon in two fused
steps. With CUDA graphs on, [2] loses its purpose (the processor no longer launches those routines); the others
are GPU work and still stand (the review put them at 3-8, 2-8, 3-5, 1-3 and 3 ms per update).

**Checks after all changes**

All through `work/exp/job.sh`, one at a time (`work/exp/recheck.sh gpu`, then `cpu`), all OK:
- GPU: `gpu_check.py B C D` (flex gradients against the written-out maths within 1.5e-6; run D now 0.39 s per
  update and 3.9 GB peak, before 0.40 s and 4.4 GB: all its layers are FlexAttention), `test_lengths_gpu.py
  attention 1024 / layouts / model 1024`, `test_update_gpu.py B2 2` and `C2 4` (no step waits for the processor;
  peak 6.8 and 3.9 GB), `test_stored_weights_gpu`, `test_cap_gpu`, `test_scoring_compiled_gpu.py loops
  t50_C_local` and `run C2` (compiled versions as in section 28), and the new `test_speed_phase_gpu.py gqa`,
  `ahead B2`, `graphs B2 4`, `graphs C2 4`, `flow B2 4`, `flow C2 4`.
- CPU (GPU hidden): `base.py`, `test_small_cpu`, `test_before_step_cpu`, `test_gate_start_cpu`,
  `test_replicas_cpu`, `test_bench_cpu`, check_parts5, check_experts, check_masked, check_local, check_engram,
  check_exact.
- `test_scoring_compiled_gpu.py` now keeps its results in `work/test_results/` (D:), not in the temp folder; the
  four earlier result files were copied there.
- Not re-run: the `old` / `new` scoring comparison of section 28 and its `train` part (the training forward pass
  of a model without FlexAttention is untouched by this round; with it, the keys' and values' gradients move by
  rounding as measured above, so the bit-for-bit `train` comparison against the code before section 28 no longer
  applies to C2 and D).

Files changed: `research/arch.py`, `research/nls/mech/loopslot.py`, `research/nls/mech/loopslot5.py`,
`research/nls/mech/base.py`, `research/nls/nls_lab.py`, `research/lab.py`, `research/492m/test50m/evals.py`;
new `tests/test_speed_phase_gpu.py`; scratch on D: `work/exp/` (job.sh, time_update.py, recheck.sh, logs in p1/).

---

# 25 November, fifth round: speed, phase 2 (the rest of the owner's 10-item list)

Backups of the files as they were before this round: `work/fixes_backup/before_speed_phase2/` (on D:). Scratch
scripts, logs and results of this round: `work/exp/p2/`. Safety as in the fourth round: every GPU job through
`work/exp/job.sh` (15-minute limit, refuses beside another python.exe, cooling wait), one Python job at a time, the
memory cap in every script (75% and a stop at 80% held wherever CUDA graphs were on). GPU 55-63 C throughout; no
hang; nothing killed by the watchdog; no training run. One slip: once a two-second file-edit script was started
with `python` while a GPU job was running (from then on edits were made without Python while a job ran).

## 30. What was done, with the measured gain of each

**How it was measured (owner's rule, given during the round).** An item is kept only if the whole experts part
*and* the whole update are faster with it, in the settings the runs use (2 chunks without graphs; 4 chunks with
graphs). So every timing below has the old and the new code taking turns inside one job, round after round
(`work/exp/p2/bench_ab.py`: the whole experts part of one layer, forward + backward, 150 rounds of 10 passes;
`time_ab.py`: whole updates as the harness makes them, 80-100 rounds). "Old" is really the old code: the
`grouped_mm.py` and `arch.py` of the backup, loaded beside the new ones (`variants.py`). Each gap is the mean over
the rounds with its standard error (+-), so a gap of two or three times its +- is real and anything smaller is not.
The first timings of this round (separate jobs, 30 groups each: `p2/ab_v0`..`ab_v4`) could not tell 5% from noise
and are not used.

**Why the first version came out slower, and what fixed it.** The first rewrite of the routines stored the up
matrices the other way round, (expert, 384, 148) instead of (expert, 148, 384). Timed alone (`p2/kbench.py`, GPU
clock): the up multiply 252 against 184-192 microseconds, its input gradient 313 against 254. That one choice cost
more than the items gained. The matrices are stored as before again (`turned=True`), and the routines write the
weight gradient straight into that layout.

**The whole experts part** (one layer of run B2's model: norm, picker, sorting, both multiplies, SwiGLU, forward +
backward; ms; final code against old code, in turn):

| windows per chunk | graphs | old | new | gap |
|---|---|---|---|---|
| 16 (run B2: 2 chunks) | off | 2.706 | 2.535 | -0.177 (+-0.006), **-6.5%** |
| 8 (run C2: 4 chunks) | on | 1.302 | 1.244 | -0.056 (+-0.003), **-4.3%** |
| 8 (run C2 as its plan is) | off | 1.689 | 1.310 | -0.416 (+-0.015), **-23.8%** |
| 16 | on | 2.635 | 2.501 | -0.131 (+-0.006), **-5.0%** |

**The whole update, all 4 loops on** (ms; old against final code with everything below, in turn, 100 rounds):

| | old | new | gap |
|---|---|---|---|
| B2, 2 chunks, graphs off (its plan) | 412.6 | 382.7 | -20.9 (+-1.3), **-5.1%** |
| C2, 4 chunks, graphs off (its plan) | 402.6 | 383.1 | -15.3 (+-0.8), **-3.8%** |
| C2, 4 chunks, graphs on | 370.2 | 356.6 | -13.8 (+-0.7), **-3.7%** |

(The two columns are medians, the gap is the mean of the round-by-round differences; the gap is the number to use.)

**Item by item** (gap of the whole experts part in the two settings, then of the whole update; "none" = smaller than
its +-):

| item | experts part, 16 windows no graphs / 8 windows graphs | whole update | verdict |
|---|---|---|---|
| 1. multiplies started by the compiler ([2], `triton_op`) | +0.2% (none) / -3.0%; 8 windows no graphs **-17%** | B2 +0.1 (+-1.9) ms: none; C2 graphs -5.0 (+-0.6); C2 no graphs -5.1 (+-1.0) | kept: never slower, faster on C2 both ways |
| 2. tile sizes ([3]: rows per tile 64/128 tuned, sizes 16-128 by width) | -1.4% / -1.9% | with item 3, B2: -5.8 (+-2.4) | kept |
| 3. work order ([5]) | -6.1% / -0.8% | (with item 2) | kept |
| 4. SwiGLU inside the multiplies ([6]) | -1.5% and 0.0% in two jobs / -3.6% | B2 -4.1 (+-2.6); C2 graphs -1.8 (+-0.7) | kept |
| 5. split weight gradient ([10]) | 0.0% (+-0.3) / -1.8% in one job, +1.6% in another | not measurable | **dropped**: no gain for the whole part that repeats; code removed |
| 6. keys and values not copied, now on cuDNN too ([13]) | - | B2 -3.9 (+-2.1); C2 graphs -2.8 (+-1.0) | kept |
| 7. optimiser in fewer passes ([28]) | - | B2 -2.3 (+-2.2); C2 graphs -3.2 (+-1.3); the step alone 24.5 -> 22.5 ms | kept |
| 9b. CUDA graph of the parts outside the forward/backward pass | - | at most 3.5 ms before its own costs (about 2 ms and more) | tried, **not adopted** (below) |
| 10. cool-down | - | - | done |

(Items 2-5 "experts part": the final code with that one item taken out, against the final code. Routines alone,
65,536 slots, microseconds, old options -> + item 2 -> + item 3 -> + item 5: up multiply 235 -> 255 -> 184 -> 193; its
input gradient 292 -> 292 -> 254 -> 254; up weight gradient 324 -> 285 -> 275 -> 241; down multiply 192 throughout; its
input gradient 141 throughout; down weight gradient 186 -> 186 -> 192 -> 143. So the split does make its own two
routines faster, 12% and 26%, and the whole part no faster: the sums of the partial results and the larger buffers
take it back. That is why it went.)

### Item 1: the expert multiplies started by the compiler ([2])

`research/grouped_mm.py`: the operations are `torch.library.triton_op`'s and start their routines through
`wrap_triton`, so the compiled forward/backward pass launches them itself and merges the sums after them with the
steps that follow. The processor's work per experts layer (forward + backward) fell from 1.7 to 1.2 ms. With
`GMM_TRITON_OP=0` in the environment they are plain custom operations as before (kept as a way back).
- Three things had to be solved on the way. (a) PyTorch finds out which tensors a routine writes by compiling it
  half-way; with this machine's Triton 3.9 under PyTorch 2.11 that step fails ("Function argument index out of
  range") and PyTorch then assumes every tensor is written: it copied each tensor before every call, and the down
  matrices' gradient came back wrong (caught by `test_experts_gpu.py`: gap 1.0). The answer for the two routines is
  now stated in `grouped_mm.py` (it replaces PyTorch's `identify_mutated_tensors` for these two routines only).
  (b) Compiled code may lay a tensor out differently from what the op's body saw; every tensor a routine reads is
  therefore handed over as one flat row and the strides are worked out from the shapes. (c) Sizes left open while
  tracing are symbols; the tile schedule needs numbers (`_dims`).
- Triton's autotuner could not stay: under `triton_op` PyTorch would time the candidates itself, per call site and
  per compiled program, with nothing shared. The tile sizes are now timed in `grouped_mm._tuned` (every candidate
  briefly, the 4 fastest again 5 times as long, on stand-in data of the same shapes, so it also works while PyTorch
  only traces) and kept in one file, `work/cache/triton/grouped_mm_tuning_v6.json`, shared by every process on the
  machine. `tuning()` / `use_tuning()` hand them from one process to the others as before (multi-GPU).
- With graphs off and with graphs on: see the table (B2, 2 chunks, graphs off: no change; C2: 5 ms either way; the
  experts part of C2's chunks without graphs: -17%).

### Items 2 and 3: tile sizes and work order ([3], [5])

- The tile schedule (which expert a program works for) is worked out inside the routine from the experts' row
  counts, so the rows per tile are no longer fixed at 64: 64 and 128 are both timed. The other sizes offered
  depend on the width: those from 16, 32, 64, 128 that cover it in at most 8 tiles across the output and 12 steps
  along the sum (148 wide: 32-128; 74 wide: 16-128; 384 wide: 64-128 across, 32-128 along). Programs past the last
  tile return at once.
- Work order: the column tile now changes fastest, so the programs that read the same input rows run next to each
  other (forward and both input gradients); in the weight gradient the expert changes slowest.

### Item 4: SwiGLU inside the expert multiplies ([6])

`grouped_mm.swiglu_experts` / `arch.experts_sparse`: the up routine computes silu(gate) * up * the slot's picker
weight itself and writes that (rounded to 16-bit once) beside the pre-activations; the down multiply's
input-gradient routine reads the pre-activations and writes their gradient and the picker weight's directly. Each
expert's gate and up rows lie in pairs in the 16-bit copy of the up matrix that is made anyway. The same maths as
before: SwiGLU in 32-bit from the 16-bit pre-activations, the product rounded once; in the gradient, the down
multiply's result rounded to 16-bit first, as before. One pass over (slots x 148) less in each direction.

### Item 5: split weight gradient ([10]): dropped

Built (each expert's rows over 1, 2 or 4 programs, 32-bit partial sums added up afterwards, no atomics) and timed:
table above. Removed again.

### Item 6: keys and values not copied, on the all-global layers too ([13])

**The cause** (`work/exp/p2/attn_probe.py`, one case per job): with shared key/value heads cuDNN's routine needs
every piece's numbers to start on a 16-byte boundary. v is a view into the joint q/k/v/gate result, whose rows are
774 numbers = 1,548 bytes long, so every second piece starts 4 bytes off: "CUDA error: misaligned address". With
rows of 768, 776 or 784 numbers it runs, with the same bits as the copy to 6 heads (output and all gradients: gap
0.0); with rows of 776 starting 4 bytes off it fails again.

**The fix.** `loopslot.run_block` fills the joint result up with 2 zero columns (774 -> 776), and `arch.attend`
hands q, k and v to cuDNN with shared heads (`enable_gqa`). Anything not aligned would be copied (3 heads) by
`arch._aligned`; in the model nothing is. `arch.SHARE_KV = False` gives the copy to 6 heads back.
(One trap: asking a tensor for its offset inside the compiled pass split the pass in two at every layer and ran out
of memory; the check therefore uses the head size and the strides.)

**The attention call alone** (forward + backward, 16,384 pieces, ms):

| pieces per text | copy to 6 heads (before) | shared, v copied (3 heads) | **shared, v where it is** | FlexAttention, shared heads |
|---|---|---|---|---|
| 1,024 | 1.944 | 1.829 | **1.824** | 1.813 |
| 2,048 | 2.808 | 2.687 | **2.660** | 2.832 |
| 4,096 | 4.537 | 4.454 | **4.422** | 4.874 |

FlexAttention is as fast at 1,024 but slower at 2,048 and 4,096, and its results differ by rounding (1e-3 to
6e-3); cuDNN on v where it is gives the same bits as before and is fastest or level at every length. Kept: that
one. Whole update: B2, 2 chunks -3.9 (+-2.1) ms; C2, 4 chunks with graphs -2.8 (+-1.0) ms.
Check: `test_block_gpu.py` (the block against the old one: output the same bits), `p2/attn_compile.py` (the block
compiles in one piece and runs on cuDNN alone, the same loss compiled and not).

### Item 7: the optimiser in fewer passes ([28])

`loopslot5.FastMuon` on the GPU: two compiled passes around Newton-Schulz. `_muon_pre` reads a batch's gradients
and momentum and writes the momentum and the 16-bit stack Newton-Schulz starts from (already laid out per expert);
`_muon_post` reads each weight and the 16-bit result (put back into the weight's layout as it is read) and writes
the weight. Newton-Schulz itself is untouched. The rate and the decay go in as two GPU numbers per group (written
with `fill_`, no wait). One compiled function per kind of batch, each under a code object of its own (9 kinds x 2;
PyTorch stops compiling a function at 8 versions). On the CPU, and with `FastMuon.fused = False`, the old passes
run unchanged.
- `tests/test_muon_gpu.py` (run B2's 154 Muon matrices, 3 steps, the rate changing): the weights' changes differ
  by at most 1.5e-6 of the largest change in a matrix; the momentum is the same bits; no step waits for the
  processor; one optimiser step 24.5 -> 22.5 ms.

### Item 9b: a CUDA graph of the parts outside the forward/backward pass: tried, not adopted

`work/exp/p2/graph_9b.py` records each part by hand (`torch.cuda.CUDAGraph`) on gradients that stay in place and
with the rates fixed, which is the most a graph could save (run B2, 4 loops on, ms):

| part | as now (of which the processor's share) | one recorded graph |
|---|---|---|
| rounding (before_step) | 6.01 (2.19) | 5.25 |
| clipping | 2.13 (1.33) | 1.23 |
| FastMuon | 21.72 (12.17) | 19.84 |
| AdamW | 0.63 (0.62) | cannot be recorded as it is set up ("capturable is False": its rate is a Python number) |

So at most about 3.5 ms (0.8 + 0.9 + 1.9). Against that, a real update would have
to: copy all gradients into fixed tensors first (58 million numbers, about 1.5-2 ms; they are new tensors every
update, and a graph reads fixed addresses); hand every rate in as a GPU number and switch AdamW to its slower
"capturable" form; and record a new graph for every loop count and every state of the rounding (refit on / off).
What would be left is below what a whole-update timing can show (+-1 ms), for a change that touches every
optimiser. Not adopted; nothing of it is in the code. (The compiled-graph variant has the same costs: PyTorch
copies inputs that are not fixed into the graph before every replay and refuses graphs that write to them.)

### Item 10: the cool-down, finished

`research/nls/nls_lab.py` queue: gone are the wait until the GPU is back at 55 C after a run of over 15 minutes
(with its `NLS_NO_COOL_WAIT` switch) and the 15-minute break after 110 minutes of runs (with `logs/sitting.json`).
Kept: the temperature at the start of each run and the hottest during it, in the queue log; the wait for the GPU
to be under 50% busy before a run. (Both removed rules were the owner's own of 17 Nov; `mech/mirror_gate.py` still
writes `sitting.json`, which nothing reads now.)

### Per run of 8,000 updates

ms per update at 1 / 2 / 3 / 4 loops on (`work/exp/time_update.py`, median of 12, one job per line; "before" are
the fourth round's lines, measured earlier the same day, so +-3% of drift between jobs applies to this table; the
in-turn gaps above are the firm numbers):

| | before | now |
|---|---|---|
| B2, 2 chunks, graphs off | 137.6 / 228.8 / 317.8 / 411.8 = 2,192 s | 132.8 / 219.5 / 307.1 / 392.0 = **2,103 s** (-4.1%) |
| C2, 4 chunks, graphs off | 136.8 / 225.2 / 316.5 / 401.7 = 2,160 s | 128.5 / 212.1 / 303.0 / 393.4 = **2,074 s** (-4.0%) |
| C2, 4 chunks, graphs on | 136.8 / 215.8 / 300.3 / 367.9 = 2,042 s | 124.9 / 202.9 / 275.0 / 362.1 = **1,930 s** (-5.5%) |

On the recorded runs' own scale (a real run is about 4% slower per update than these one-batch timings): B2 about
2,243 -> about 2,150 training seconds; C2 about 2,246 -> about 2,155, or about 2,010 with `cuda_graphs`.
Held memory at 4 loops: B2 6.70 GB (before 7.11), C2 4.48 GB (4.14), C2 with graphs 4.82 GB (4.60).

### Checks after all changes

All through `work/exp/job.sh`, one at a time (`work/exp/p2/final.sh`, then `last.sh` after the last change; results
in `p2/final.txt` and `p2/last.txt`). At the end all OK:
- GPU: `test_experts_gpu.py` (against the CPU 32-bit version: output 6.0e-3, old code 6.8e-3; every gradient gap
  smaller than the old code's; the same experts picked and the same loads; compiled against uncompiled 0 pieces with
  other experts; expert widths 74 and 248), `test_muon_gpu.py`, `test_block_gpu.py` (output the same bits as the old
  block), `test_update_gpu.py B2 2` and `C2 4` (no step waits for the processor; 0.39 s per update each; peak 6.5 and
  4.3 GB), `gpu_check.py A B G C D` (0.49 / 0.43 / 0.41 / 0.38 / 0.37 s per update; flex gradients against the
  written-out maths within 1.1e-6), `test_stored_weights_gpu.py`, `verify_compiled_state_gpu.py` (its last lines now
  read the new tile store), `test_speed_phase_gpu.py gqa`, `ahead B2`, `graphs B2 4`, `graphs C2 4`, `flow C2 4`,
  `test_lengths_gpu.py attention 1024`, `layouts`, `model 1024`, `test_cap_gpu.py`, `test_scoring_compiled_gpu.py
  loops t50_C_local` and `run C2` (compiled versions 4 / 1 / 2 / 2 / 2, as before; limit 8 untouched).
- **Two checks failed first and were fixed:** `ahead B2` and `flow C2 4` ("after compile_ahead no update compiles").
  Cause: FastMuon's compiled passes are built per kind of batch, and one batch grows with the loops: the attention
  gates of the layer passes that are on (8, 14, 20, 26 matrices at 1-4 loops). So two small functions were built at
  every switch-on (0.2-0.3 s from the disk cache; several seconds in a first run), inside the clock. Fix:
  `Model.compile_ahead` now also builds FastMuon's programs for the batches of each loop count still to come
  (`FastMuon.compile_ahead`, on throw-away copies with zero gradients: nothing changes). Both checks pass: 0.00 s
  compiling at every switch-on, 0 of 595 weights and buffers changed, no gradient left; with graphs on C2 PyTorch
  holds 4.48 GB at 1 loop and 5.06 GB at 4 (cap 8.95).
- CPU (GPU hidden), run before and again after that last change: `base.py`, `test_small_cpu`,
  `test_before_step_cpu`, `test_gate_start_cpu`, `test_replicas_cpu`, `test_bench_cpu`, check_parts5, check_experts,
  check_masked, check_local, check_engram, check_exact.
- Same bits when run twice (`p2/diag_det.py`): the compiled experts part (5 runs, memory shuffled in between), FastMuon's
  compiled passes (two optimisers from the same weights and gradients, 3 steps: 154 of 154 matrices), cuDNN's attention
  with the copy and with shared heads (5 runs each): all the same bits.
- **Not explained:** in `graphs B2 4` two fresh runs of a whole forward + backward pass gave the same bits for 443 of
  444 gradients in three jobs and for only 179, 179 and 74 of 444 in three others (gaps up to 6e-3: rounding size).
  Both outcomes came from the same code (everything of this round on: 179, 179, 443; with the copy to 6 heads: 74,
  443; with every path of this round switched back: 443, one job). The fourth round saw the same on the old code
  ("one of the three second runs repeated only 14 of 444 gradients"). So it comes and goes from job to job and no
  change of this round could be tied to it; the cause is not found. C2 gave 443 of 444 every time (3 jobs).
- Not re-run (their code is untouched): `test_round_gpu`, `verify_round_edges_gpu`, `test_picker_gpu`, the `old` /
  `new` / `train` parts of `test_scoring_compiled_gpu.py`.

### Not verified / to know

- No training run was made: the gains are per update on one repeated batch.
- `triton_op` with the stated list of written tensors is proven on this machine's PyTorch 2.11 + Triton 3.9 only.
  On the cloud machines (other versions) run `test_experts_gpu.py` first; `GMM_TRITON_OP=0` is the way back.
- cuDNN's 16-byte rule was found by trial on this machine's cuDNN; another version may differ
  (`arch.SHARE_KV = False` is the way back). The check trusts that a view into a joint result starts a whole number
  of heads into its row (true for both callers).
- The tile sizes are timed on stand-in data with a cold cache; inside the model a choice can be 1-2% off the
  best. The first use of a new shape on a machine times about 40 candidates (10-40 s per routine and shape), once.
- The 500M shapes (expert width 248) pass `test_experts_gpu.py` at a small size; their speed was not measured.
- Items 2 and 3 were measured separately on the experts part, together on the whole update.

Files changed in this round: `research/grouped_mm.py`, `research/arch.py`, `research/nls/mech/loopslot.py`,
`research/nls/mech/loopslot5.py`, `research/nls/nls_lab.py`, `tests/verify_compiled_state_gpu.py` (reads the new
tile store); new `tests/test_muon_gpu.py`; `work/exp/job.sh` (log folder can be set). Scratch on D:
`work/exp/p2/` (bench_ab.py, time_ab.py, variants.py, kbench.py, attn_probe.py, attn_compile.py, graph_9b.py,
diag_ahead.py, diag_det.py, diag_repeat.py, recheck2.sh, final.sh, last.sh, logs, `final.txt`, `last.txt`).

---

# 25 November, sixth round: repeats bit for bit; the split weight gradient again

Backups of the files as they were before this round: `work/fixes_backup/before_phase3/` (on D:). Scratch scripts, logs
and results: `work/exp/p3/`. Every GPU job went through `work/exp/job.sh` (15-minute limit, refuses beside another
python.exe, cooling wait), one at a time, with the memory cap in every script (75% and a stop at 80% held wherever
CUDA graphs were on). GPU 55-72 C in the usual jobs, 85 C at the hottest (the whole update on 16,384-piece texts);
no hang, nothing killed by the watchdog, no training run. One stand-in setting asked for 6 GB in one piece at
16,384 pieces and was stopped by the memory cap with an error (as it should be).
**Two slips against "one Python process at a time":** once an empty `python -` was started by mistake while a job
ran; it sat idle (22 MB, no GPU) for about 20 minutes, `job.sh` therefore refused the next five jobs (re-run later),
and it was then killed. Once a `python -c "print(1)"` (under a second) was started while a job ran. Neither touched
the GPU.

## 31. What was found and done

### A. The same update twice did not give the same bits

**Three causes were found. Two are fixed in the code (the owner's decision: on for good, no switch). The third is
pinned by the cache folder and has a switch.**

| cause | which operation | how often | fix | cost per update |
|---|---|---|---|---|
| 1 | the piece table's gradient, as the compiler builds it: atomic adds | every time (4e-8 to 7e-8) | `arch.Table`: PyTorch's sorted index_put, kept as one operation | none measurable: +0.2 ms (+-1.4) B2, +1.4 (+-2.5) C2 |
| 2 | cuDNN's attention: its gradient for the queries | 147 of 39,000 single calls at 8 x 1,024 pieces; every call at 4,096 and 16,384 | all-global layers on FlexAttention while training | B2: -10.6 ms (+-1.2), **-2.7%** (faster); C2: -1.4 (+-0.7); long texts: below |
| 3 | the compiler's own tile choices for small sums, timed on the GPU and kept in the cache folder | never inside one cache folder; between two folders: 430 of 444 gradients | the cache folder is part of a run's state; `TORCHINDUCTOR_DETERMINISTIC=1` removes the dependence | switch, off: it costs +1.2% (B2), +1.8% (C2), +1.1% (C2 with graphs) |

**Cause 1: the piece table's gradient (tokens.weight).** The compiled backward pass adds each position's gradient
row into its piece's row with `tl.atomic_add` (routine `triton_per_fused__to_copy_add_embedding_dense_backward_...`
in `work/cache/inductor`; 127 cached versions of it). Positions with the same piece are added in whatever order the
GPU's programs arrive, so the 32-bit sums differ in the last bit. Evidence (`p3/diag_a.py`, one forward + backward
pass repeated on the same weights and batch in one process): tokens.weight differed in 150 of 150 repeats, also in
those where every other gradient was the same. The compiler's two other routines with atomic adds (the picker's
scatter back, and an index_put of older experts code) add at most once per place: they repeat.
Fix: `arch.Table` (the piece table's class; one line in `arch.GPT`, so every model variant has it) hands the
gradient to `arch._table_grad`: PyTorch's own index_put, which sorts the positions by piece (stable) and adds each
piece's rows one after the other; registered as one operation so the compiler cannot swap its atomic adds back in;
no check that waits for the GPU (`test_update_gpu.py`: no waits). After it: 0 of 150.

**Cause 2: cuDNN's attention gradient for the queries.** How it was found: in the repeats of `diag_a.py`, 38 of
150 passes differed in more than the piece table, and always in the same way: nothing above some block; in that
block only the tensors behind its queries (norm 1, the qkv bias and matrix, the query norm), never those behind its
keys (key norm), its gate or its output; everything below it. Then the attention call alone
(`p3/attn_iso.py`: every block's real q, k, v and output gradient, captured from the model, the call repeated on
them): in 26 blocks x 1,499 repeats the output and the keys' and values' gradients never differed; the queries'
gradient differed 147 times, in 17 of the 26 blocks, each time in one to three single numbers (for example window 1,
head 0, piece 597, number 20: a last bit, 6e-7 of the largest number). With the keys and values copied to 6 heads
(as before section 30): the same (11 of 5,996), so the old code had it too. On random numbers at 4 x 4,096 and
1 x 16,384 pieces it differed in 60 of 60 repeats. cuDNN is closed; what can be said is that the query gradient is
added up in an order that is not fixed, and that the difference survives the rounding to 16-bit only now and then
on short texts.
No setting makes it repeat: with `torch.backends.cudnn.deterministic = True` 86 differences in 4 blocks x 599
repeats; with `torch.use_deterministic_algorithms(True)` 80. The memory-efficient routine differs in every repeat.
FlexAttention (no atomic adds anywhere in its templates): 0 differences in 5,996 repeats on the same inputs.

**How the attention fix works, exactly.** `loopslot5.Model._attention_masks` builds the masks outside the compiled
pass, one per look-back. While training on the GPU it now also builds the plain causal mask (look-back 0) for the
all-global layers. `arch.attend` sends a layer that gets a mask to FlexAttention (it always did: local layers,
sink, document masks); without a mask a global layer goes to cuDNN. So in training the all-global layers changed
from cuDNN to FlexAttention with a causal mask: the same maths, results within 16-bit rounding of cuDNN's (output
5e-3 of the largest number). Scoring (no gradient; cuDNN's output always repeats) is unchanged, and so are layers
that were on FlexAttention already. A plan with a sink on every layer (run D; `bench_500m.json` as it stands) has
no layer on cuDNN while training: the fix changes nothing there. Models outside `loopslot5` with growing loops (the
plain `arch.GPT`, older mechanisms) are not covered: they still use cuDNN.

**The fix's cost on longer texts** (owner's question). FlexAttention is faster than cuDNN's path on 1,024-piece
texts and slower on long ones; its forward pass is level (+2% at 4,096, +5% at 16,384), the extra time is in its
backward pass.

The attention call alone, forward + backward, 16,384 pieces per call, the model's dtypes, in turn inside one job
(`p3/attn_long.py`; several jobs per length):

| pieces per text | cuDNN, ms | FlexAttention, ms | gap |
|---|---|---|---|
| 1,024 | 2.03 / 1.88 | 1.68 / 1.54 | -18.1% (+-0.6), -16.8% (+-0.4) |
| 2,048 | 2.54 / 2.61 | 2.57 / 2.55 | +0.6% (+-0.6), -3.1% (+-0.4) |
| 4,096 | 4.69 | 4.70 | +0.8% (+-0.4); an earlier, noisier job: medians 4.39 against 4.68 |
| 16,384 | 14.97 / 14.75 / 15.05 | 17.23 / 17.43 / 17.25 | +11.8% (+-2.9), +17.9% (+-0.2), +15.0% (+-0.2) |

The whole update, run B2's model (26 layers, **every one global**: the worst case), 32,768 pieces per update in
2 chunks, cuDNN against the fix in turn (`p3/time_len.py`, `time_fix.py`):

| pieces per text | cuDNN, ms | with the fix, ms | gap |
|---|---|---|---|
| 1,024 | 385.5 | 377.6 | -10.6 (+-1.2), **-2.7%** |
| 2,048 | 430.1 | 437.3 | +3.0 (+-1.4), **+0.7%** |
| 4,096 | 515.6 | 541.7 | +20.6 (+-1.0), **+4.0%** |
| 16,384 | 1,054.6 | 1,206.3 | +151.3 (+-3.5), **+14.3%** |

For a plan with 5 global layers in 22 or 26 and no sink, about a fifth of these gaps (not measured). With a sink:
nothing.

**A deterministic way that costs nothing on long texts was looked for and not found.**
- cuDNN: no setting repeats (above).
- FlexAttention's options (the call alone at 2,048, 4,096 and 16,384): q and k rounded to 16-bit first: the same
  speed; `ROWS_GUARANTEED_SAFE` + `BLOCKS_ARE_CONTIGUOUS`: +1% slower; + `PRESCALE_QK`: no better. Backward tile
  sizes (M1, N1, M2, N2, stages) at 16,384 against cuDNN: its own default +15 to +18%; 64,64,64,64,3 +17.8%;
  32,64,64,32,2 +15.8%; 32,128,128,32,3 +20.6%; 32,32,32,32,2 +21.5%; 64,64,64,32,2 +21.1%; 64,128,128,64 +55 to
  +58%; 128,128,128,128 +94%. Forward tiles (M, N, stages): 64,64,2 +16.3%; 128,64,3 +16.3%; 64,128,2 +18.3%;
  128,128,2 +20.4%. The default is the fastest of all of them, at every length. (A forward tile of 128,32 makes
  PyTorch fall back to its full-table routine: 88 ms at 2,048, out of memory at 4,096 and 16,384.)
- cuDNN's forward pass with FlexAttention's backward pass: would gain nothing, the forward passes are level.
So FlexAttention with its default settings is the fastest way found that repeats, at every length; nothing was
changed in its options.

**Cause 3: the compile cache folder.** Found by the test below with an empty compile cache: two processes that
each compiled everything anew agreed with each other in one pair of jobs (10 of 10) and not in another (0 of 10),
and neither agreed with a process using the filled cache: 430 of 444 gradients differ from the first update on
(the loss is the same). The 14 that are the same are the last block's tensors that are not behind its queries, the
last norm and the output bias: the difference starts in the last block's query path. What differs between the
folders: for routines with more than one possible tile size the compiler times the candidates on the GPU and keeps
the winner beside the routine (`*.best_config`); of the 147 such choices of one empty-cache job, 59 came out
otherwise in a second empty-cache job and 57 otherwise in the filled cache. For most routines the tile size does
not touch the result; for a small sum (the query norm's backward sums 64 numbers) it sets the order of the
additions. Inside one cache folder the choice is made once and read afterwards, so every process on this machine
gets the same bits (the folder is fixed inside the project by `lab.py`). After the folder is emptied, or on
another machine, the last bits can differ.
The switch: `TORCHINDUCTOR_DETERMINISTIC=1` in the environment makes the compiler pick such tile sizes by rule.
PyTorch 2.11 switches that mode off again after the first compiled function (`torch.use_deterministic_algorithms`
sets it, and the compiler calls that whenever it restores its state: with the variable alone only 5 of 236 routine
files were built by rule); `lab.py` now keeps it on when the variable is set. Checked: two empty-cache processes
and one with the filled cache then give the same bits (10 of 10 each; 236 of 236 routine files by rule). Cost, as
now against by rule in turn (`p3/time_det.py`, 150 rounds): B2, 2 chunks +4.3 ms (+-0.7), +1.2%; C2, 4 chunks +6.9
(+-1.0), +1.8%; C2 with graphs +4.0 (+-1.1), +1.1%. Over 1%, so it is off unless asked for: the owner decides.
The experts' own tile sizes (`grouped_mm`) are pinned in the same way, by their file in `work/cache/triton`.

**Checked and not a cause:** the experts' routines and the picker's atomic scatter (every experts tensor repeats);
cuBLAS (no workspace setting was needed: every matrix-multiply gradient repeats, inside one process and between
processes); the experts' tile choices from process to process (one shared file; and the 179 came inside one
process, below); CUDA graphs (warm-up, recording, replay: for C2 with 4 chunks the hash file of the run with graphs
is byte for byte the file of the run without, all 10 updates); rounding, clipping, FastMuon, AdamW (every weight
and optimiser tensor repeats).

**Why `test_speed_phase_gpu.py graphs B2 4` gave 443 of 444 in three jobs and 179, 179 and 74 in three others.**
It was causes 1 and 2, shown with the test's own measure (one update's gradients, 32 windows in 4 chunks, the same
weights and batch) repeated inside ONE process on ONE compiled model (`p3/diag_b.py`), each cause switched on and
off:

| | gradients with the same bits as the first pass (of 444) |
|---|---|
| as before (cuDNN, the compiler's piece-table gradient), 100 repeats | 443 in 61 repeats; fewer in 39 (442 ... 29); the piece table differs in 100 of 100 |
| attention fix only, 100 repeats | 443 in 100 of 100 (only the piece table) |
| piece-table fix only, 100 repeats | 444 in 58; fewer in 42 |
| both fixes, 100 repeats | 444 in 100 of 100 |
| as before, in the test's exact state (its third update), 300 repeats, two jobs | **179 in 20 and in 28 repeats**; also 443, 442, 369, 322, 181, ... |
| both fixes, in the test's exact state, 1,000 repeats | 444 in 1,000 of 1,000 |

So "443" is the piece table alone (every time), and a count below it is a pass in which one of the 104 cuDNN calls
changed a number of its query gradient: everything below that block can then differ, so the count depends on the
block (in both jobs 179 came with block 17: the two earlier jobs with 179 hit the same place). It
comes and goes inside one process, with the tile choices unchanged, which rules out the autotuner. The 74 came
from the job with keys and values copied to 6 heads, where cuDNN shows the same kind of change (above); that exact
number was not run again. In the second 300-repeat job all 284 passes that differed in more than the piece table
showed exactly the pattern "nothing above one block, in it only what lies behind its queries".

**The test and the pass criterion.** New `tests/test_repeat_gpu.py PLAN CHUNKS [graphs] [new]`: 10 whole updates as
the harness makes them (rounding with refit, forward + backward in chunks, clipping, both optimisers, 4 loops on, a
new batch every update), twice in one process (the model built and compiled again in between); after every update
all 444 gradients, all 595 weights and buffers and the 870 optimiser tensors are hashed. The first run's hashes are
kept; a later process compares against them (pairs from two processes). With cuDNN, or with the compiler's own
piece-table gradient, the test fails at the first update (`p3/rep_B2_2_cudnn.log`: 430 of 444 gradients;
`rep_B2_2_oldtable.log`: the piece table).

Results on the final code (`work/exp/p3/final_repeat.txt`; two jobs per setting, the second compares against the
first's hashes):

| setting | pairs inside one process, same bits in every tensor | pairs from two processes |
|---|---|---|
| B2, 2 chunks, graphs off | 10 of 10 (in each of the 2 jobs) | 10 of 10 |
| B2, 4 chunks, graphs on | 10 of 10 (2 jobs) | 10 of 10 |
| C2, 4 chunks, graphs off | 10 of 10 (2 jobs) | 10 of 10 |
| C2, 4 chunks, graphs on | 10 of 10 (2 jobs) | 10 of 10 |

Also: C2's hash file with graphs on is byte for byte the file with graphs off, and `test_speed_phase_gpu.py graphs`
(B2 and C2, 4 chunks) now gives "same bits 444 of 444" both for a second run against the first and with CUDA graphs
against without; the test now demands it. Earlier in the round the same four settings passed on the code before
the split was switched on (10 of 10 inside one process each; B2 with 2 chunks also between two processes).

### B. Item 5 again: the split weight gradient (review finding [10])

Re-added (the earlier version's code was gone; rewritten): `grouped_mm._dw` can give each expert's rows to WS
programs (share s takes a block of rows that is a multiple of the row tile, so the shares add up the same row
tiles as one program would); each share writes its partial sum in 32-bit, and the shares are added in a fixed order
and rounded once (no atomics). `grouped_mm.SPLITS = (1, 2, 4)`: the choices timed per shape; the timing now
includes the adding-up.

**Every GPU routine of the whole experts part, with and without the split** (`p3/prof_experts.py`: one layer of
B2's model, forward + backward, compiled; torch.profiler, the GPU's own clock per routine; the two variants take
turns pass by pass inside one recording; microseconds per pass; all 40 routines are in `p3/prof*.log`):

| 16 windows per chunk (65,536 slots) | no split | as timed: **up matrices in 2 shares, down matrices not split** | 2 shares, both | 4 shares, both |
|---|---|---|---|---|
| the two weight-gradient routines (`_dw`) | 394-403 | -40.2 | -39.1 | -54.1 |
| adding up the shares, up matrices (the compiler fuses it into the conversion that follows anyway: 4.3 without a split) | | +1.5 | +1.3 | +13.4 |
| adding up the shares, down matrices (2.9-3.2 without) | | not split | +5.8 | +13.1 |
| all other 36 routines together | about 1,905 | -0.8 | -5.6 | -9.2 |
| GPU busy, total | 2,296-2,316 | -39.5 | -37.6 | -36.8 |
| **the whole experts part on the clock, in turn** (150 rounds of 10) | 2.52-2.54 ms | **-36.0 (+-3.9), -1.43%** | -49.9 (+-3.6), -1.95% | -39.4 (+-3.2), -1.55% |
| the same with CUDA graphs | 2.49 ms | -40.8 (+-5.4), -1.63% | | |

| 8 windows per chunk (32,768 slots) | no split | as timed: **no split chosen** | 2 shares, both | 4 shares, both |
|---|---|---|---|---|
| the two weight-gradient routines | 195-198 | 0 | -22.6 | -18.8 |
| adding up the shares, up matrices (4.3 without) | | | +1.3 | +3.5 |
| adding up the shares, down matrices (2.9-3.2 without) | | | +5.6 | +13.2 |
| the routine that runs next (each piece's 4 input gradients added) | 50-52 | | +2.7 | +5.1 |
| the four multiply routines (`_fwd`) | 401-403 | | +2.1 | +3.2 |
| everything else | | | -2.1 | +2.0 |
| GPU busy, total | 1,040-1,045 | | -13.0 | +8.2 |
| **the whole experts part on the clock, in turn** | 1.28-1.37 ms | -0.10% (+-0.27): the same routines | -15.1 (+-5.7), -1.13% | +1.4 (+-8.3), +0.10% |
| the same with CUDA graphs | 1.16-1.18 ms | -0.35% (+-0.32): the same routines | -6.6 (+-2.1), -0.56% | |

**Where the gain went.** Section 30's "12% and 26% faster on their own" were the two routines alone, on a cold
cache, **without the adding-up** (`p2/kbench.py` timed the routine's launch only): up 275 -> 241 and down 192 -> 143
microseconds at 16 windows, 83 together. Inside the whole part:
- the routines themselves gain less: 39-54 microseconds together at 16 windows, 19-23 at 8 (the rows they read
  were written or read just before and are still in the GPU's cache, so one program per expert is less far behind);
- the adding-up of the partial tables takes it back: with 4 shares on both gradients 26.5 microseconds at 16
  windows (half of the routines' 54) and 16.7 at 8 windows (nearly all of their 18.8), plus 8 more at 8 windows on
  the two neighbouring routines; GPU busy is then +8 at 8 windows, and the clock shows nothing (+0.1% +-0.6);
- **the down matrices' split is the one that does not pay**: in the whole part its routine gains nothing that can
  be seen (both routines -39.1 with it, -40.2 without it), while its adding-up costs 5.6-5.8 microseconds with 2
  shares and 13 with 4 (it is not fused as cheaply as the up matrices' one). That was the earlier round's largest
  gain on paper (26%);
- **the up matrices in 2 shares do pay**: routine -40, adding-up +1.5, and the whole part gets -36 to -41.
So the choice has to be timed with the adding-up included; `_weight_grad` now does that, and at 65,536 slots it
picks exactly "up in 2, down not". At 32,768 slots it picks no split (its cold-cache timing sees no gain; forced
to 2 shares the whole part does gain 1.1% without graphs and 0.6% with them, but the whole update then shows
nothing that can be told from its error, below).
One number could not be reproduced: section 30 measured 0.0% (+-0.3) for the whole part at 16 windows; here even 4
shares on both gives -1.55% (+-0.13) there. That code is gone and its tile choices with it, so the reason cannot
be checked any more.

**The whole update, 4 loops on, in turn inside one job** (`p3/time_fix.py`, `time_len.py`; 300-400 rounds):

| | split as timed per shape, `SPLITS = (1, 2, 4)` | always 2 shares, `SPLITS = (2,)` |
|---|---|---|
| B2, 2 chunks, graphs off (16 windows per chunk) | **-1.39 ms (+-0.48), -0.37%** | -2.08 (+-0.58), -0.54% |
| C2, 4 chunks, graphs off (8 windows per chunk) | no split chosen: +0.37 (+-0.51), nothing | -0.39 (+-0.31), -0.10% |
| C2, 4 chunks, graphs on | no split chosen: +0.46 (+-0.67), nothing | -0.52 (+-0.42), -0.14% |

**Decision: kept, chosen per shape.** At B2's chunk size the whole experts part (-1.4%, 9 times its error) and the
whole update (-0.37%, 3 times its error) are both faster, with and without graphs for the part. At C2's chunk size
the whole update is not measurably faster even with 2 shares forced (-0.10% and -0.14%, each about 1.3 times its
error), so by the owner's rule the split is not used there: the timing picks no split for that size, and C2 runs
the same routines as before. `SPLITS = (2,)` is there if the owner prefers the right-hand column;
`SPLITS = (1,)` is the routine as it was (same bits). Cost: the first use of a new shape on a machine now times 162
tile combinations per weight-gradient routine instead of 54 (about a minute more per shape, once).
Not measured: the 500M's shapes (expert width 248).

### Checks after all changes

All through `work/exp/job.sh`, one at a time, on the final code (`work/exp/p3/final.sh gpu`, `repeat`, `cpu`;
results in `p3/final_gpu.txt`, `final_repeat.txt`, `final_cpu.txt`). All OK, none failed:
- GPU (18 jobs): `test_experts_gpu.py` (against the CPU 32-bit version, the old code and the masked version, as
  before; compiled against uncompiled 0 pieces with other experts; widths 74 and 248; no step waits),
  `test_update_gpu.py B2 2` and `C2 4` (no step of the update waits for the processor; 0.374 and 0.377 s per update,
  peak 6.6 and 4.3 GB), `gpu_check.py A B G C D` (0.46 / 0.41 / 0.38 / 0.37 / 0.37 s per update; before 0.49 / 0.43 /
  0.41 / 0.38 / 0.37), `test_speed_phase_gpu.py graphs B2 4` and `graphs C2 4` (444 of 444 the same bits, twice
  each), `flow C2 4` and `flow B2 4` (no update compiles after compile_ahead; 5.10 GB held at 4 loops, cap 8.95),
  `ahead B2`, `gqa`, `test_muon_gpu.py`, `test_block_gpu.py`, `test_stored_weights_gpu.py`,
  `verify_compiled_state_gpu.py`, `test_lengths_gpu.py model 1024`, `test_scoring_compiled_gpu.py run C2`.
- The repeat test (8 jobs): the table above.
- CPU (GPU hidden, 12 jobs): `base.py`, `test_small_cpu`, `test_before_step_cpu`, `test_gate_start_cpu`,
  `test_replicas_cpu`, `test_bench_cpu`, check_parts5, check_experts, check_masked, check_local, check_engram,
  check_exact. (On the CPU nothing changes in the attention; the piece table's fixed-order gradient runs there too.)
- Not re-run (their code is untouched): `test_round_gpu`, `verify_round_edges_gpu`, `test_picker_gpu`,
  `test_cap_gpu`, `test_lengths_gpu.py attention / layouts`, the `old` / `new` / `train` / `loops` parts of
  `test_scoring_compiled_gpu.py`.

### Still unexplained

- In the first of the two 300-repeat jobs of the old paths, the first pass differed from 187 later passes in
  block 3 in a tensor outside the set "behind its queries"; its name was not recorded, and the second job did not
  show it (284 of 284 clean). With the attention fix alone nothing but the piece table ever differed (100 of 100),
  and with both fixes nothing at all (1,000 of 1,000 in that same state), so it came out of cuDNN's attention call
  of that block; most likely its key gradient can change too, far more rarely than the query gradient (0 times in
  39,000 single calls).
- Why section 30 measured no gain for the split at 16 windows (above).
- cuDNN's inner reason (closed code).

### To know

- The compile cache folder (`work/cache`) is part of a run's state: copy it with a run that must be repeated
  elsewhere, or set `TORCHINDUCTOR_DETERMINISTIC=1` (+1.1 to +1.8% per update).
- Training on FlexAttention and scoring on cuDNN differ by 16-bit rounding in the all-global layers.
- The repeat test covers 4 loops on with rounding; the stages with 1-3 loops and the switch-ons were not
  run through it.
- The scratch scripts `p3/time_fix.py`, `time_len.py`, `diag_a.py`, `diag_b.py`, `attn_iso.py` use switches
  (`arch.EXACT_REPEAT`, `arch.Table.exact`, `arch.QK16`) that existed only during this round; they no longer run
  as they are.

Files changed in this round: `research/arch.py` (`Table`, `_table_grad`; the note on cuDNN), `research/nls/mech/
loopslot5.py` (`_attention_masks`), `research/grouped_mm.py` (the split), `research/lab.py` (the compiler's by-rule
mode kept on when asked for), `tests/test_speed_phase_gpu.py` (`graphs` now demands the same bits), new
`tests/test_repeat_gpu.py`. Scratch on D: `work/exp/p3/` (diag_a.py, diag_b.py, attn_iso.py, attn_long.py,
prof_experts.py, time_fix.py, time_len.py, time_det.py, the chain scripts, logs, `final_*.txt`); kept hashes in
`work/test_results/repeat_*.json`.

## 32. 26 November: changes made by Claude (owner's word for each)

1. **`test50m/evals.py`, `load()`: the run's own Engram** (owner: "You do it"). It built every model with the
   Engram switched off (`engram=()`), so a model saved with an Engram did not load ("Unexpected key(s) in
   state_dict: engram.1...."). It now builds `engram=tuple(cfg.get("engram") or ())`. Check: `t50_B2_s2` re-scored
   to identical numbers. Backup: `work/fixes_backup/before_evals_engram/`.
2. **The equal-size Engram run plans** (owner: an Engram run keeps the parameter count): `run_whole_engram_once`,
   `run_whole_engram_loops`, `run_sink_engram_once`, `run_sink_engram_loops`. Each is its plan without Engram with
   `ffn` 1,184 -> 1,072 (experts 74 -> 67 wide), `engram [1]`, `engram_slots 5791`, `engram_hashes 4`,
   `engram_dim 64` (and `engram_loops: true` for every loop). Sizes checked on the CPU, built as nls_lab builds them.
3. **`nls/mech/base.py`, `make()`: 8-bit block multiplies when `fp8` is set** (owner, for the pico-style 50M: "8 bit
   calculation and store in 16 bit"). The same `convert_to_float8_training` call `arch.build` uses for SlingerGPT
   pico, on the `blocks.*` Linears only. Without it, `"fp8": true` in a plan did nothing in the harness. No 4+11 plan
   sets `fp8`, so their runs are unchanged. Backup: `work/fixes_backup/before_pico50_1824/`.
4. **`test50m/evals.py`, `load()`: plain models** (for the pico-style 50M). A run without `mech` is built as the
   harness's `base.Model`; looped runs as before. Backup: the same folder.
5. **`run_pico50.json`** (owner's request, not run yet): SlingerGPT pico's design at the test size. 13 layers x 512,
   8 full heads of 64, SwiGLU 1,408, LayerNorm with biases, rotary, QK-norm, Engram in front of layer 2 (8,647 rows,
   10.1%), all global attention, no loops or experts, 48,901,504 weights (worked out by hand; the CPU check
   `work/scratch/tools/check_pico_cpu.py` runs before training). Peak rate 0.002 and weight decay 0.1 (pico's), 8-bit
   block multiplies (pico's), otherwise the 4+11 runs' training.

Known gap: `audit/tests/common.py` `build()` still drops a plan's Engram (`engram=()`); the GPU timing of the Engram
plans went through `work/scratch/tools/harness_build.py`, which builds as nls_lab does.

## 33. 26-27 November, evening and night: changes made by Claude (owner's word for each)

Results: `test50m/results_pico_512_tweaks.md`.

1. **`run_pico50.json` was run** (owner: "perform this test"). The CPU check printed 48,901,504 and 52 8-bit layers,
   as worked out by hand. Run script: `work/scratch/pico50.sh` (its old wait for test 4 removed, the check's path
   moved to `work/scratch/tools/`).
2. **`run_sink512_engram_loops.json`** (owner: "run the 512 + sink + engram every loop test"): `run_sink_engram_loops`
   with `local_window` 256 -> 512, nothing else. CPU check `work/scratch/tools/check_sink512_cpu.py`: 48,907,100.
3. **`research/arch.py` and `nls/mech/base.py`: the Engram tables' rate as a setting** (owner: "Engram rate first").
   New `arch.Cfg` field `engram_lr` (default 5.0); the tables' group in `arch.optimizers` and in the harness's
   `base.optimizers` is `engram_lr x lr` (was `5 x lr`). Every earlier plan builds the same. Check
   `work/scratch/tools/check_engram_lr_cpu.py`, built with its optimisers as nls_lab builds them: the 512 plan's tables
   at 0.055, the new plan's at 0.011, both 48,907,100. Plan `run_sink512_engram_lr1.json` (`"engram_lr": 1.0`).
   Backup: `work/fixes_backup/before_engram_lr_2341/`.
4. **`nls/mech/loopslot5.py`: the Engram read in the first n loops** (owner: "try the other variants yourself"):
   `engram_loops` may also be a number n (new `self.engram_reads`; `True` = all 4 loops, `False` = loop 1 only, as
   before). Check `work/scratch/tools/check_tweaks_cpu.py` counts the Engram's calls in one pass with all 4 loops on:
   the 512 plan 4, `run_sink_engram_once` 1, the new plan 2. Plan `run_sink512_engram_reads2.json`
   (`"engram_loops": 2`). Backup: `work/fixes_backup/before_engram_reads_2355/`.
5. **`run_sink512_engram_share98.json`** (the same night's word): the 512 plan with experts 67 -> 64 wide (`ffn` 1,072
   -> 1,024) and 8,599 Engram rows (5,791 before): the Engram 3,360,512 -> 4,798,208 weights, 6.9% -> 9.8% of the count;
   the count 48,907,100 -> 48,904,604 (2,496 down, not up). Checked by the same CPU check.

Also: on 26 Nov at about 23:58 a one-second CPU-only Python command (is 8,599 prime) ran while the Engram-rate run
trained, against the one-Python-at-a-time rule. It did not touch the GPU.

## 34. 27-28 November: changes made by Claude (owner's word for each)

Written at the end of 28 Nov, before a context reset, from the code's dated comments and the backups. The 27 Nov items
are less detailed than the rest; each file's comments marked "27 Nov" / "28 Nov" say what changed. State and results:
`test50m/HANDOFF.md`.

27 November:
1. **`nls/mech/base.py`: the Engram table's weight decay optional** (`engram_decay` in the plan). Backup:
   `work/fixes_backup/before_engram_decay_1718/`.
2. **`nls/mech/loopslot5.py`: `engram_readers`** ("loop matched"): one shared Engram table, a reader per loop (k, v and
   the gate's two scales), each learning with its loop (rate, decay, switch-on). Backup: `before_engram_readers_2237/`.
3. **`test50m/evals2.py`**: the second test set (the Engram-off scoring only when asked for).
4. **`work/scratch/run_queue.sh`** (the queue: CPU check, mains, train, score, site) and
   `work/scratch/tools/check_plan_cpu.py` (the generic CPU check).
5. **`nls/mech/notes.py`** (notes in front of a fact): rejected by the owner, unused.

28 November:
6. **`nls/facts.py`: `facts_inline`** (fact documents inside ordinary rows). Not used in the final design. Backup:
   `before_facts_inline_20261128_080940/`.
7. **The new training text and tests** (workflow 4): `nls/mech/facts2.py`, `nls/pools.py`, `test50m/evals3.py`,
   `work/scratch/evals3_capped.py`; `nls/nls_lab.py`: the `facts2` source, `data_seed`. Backup:
   `before_text2_20261128_111545/`. `run_queue.sh`: the leak check for new-text plans, evals3 for new-text plans, the
   old scores no longer run.
8. **`nls/nls_lab.py`: a progress line every 200 steps** (owner).
9. **`work/scratch/tools/harness_build.py`** builds a plan without `mech` as the plain model;
   **`check_plan_cpu.py`** turns `fp8` off on the CPU (8-bit multiplies are GPU only; the count and groups are the same).
10. **`nls/mech/loopslot5.py`, `engram_decay: false` now means no decay on the table** in the loop-matched Engram too
    (it was forced to `d_wd`). Earlier plans set `engram_decay: true` and build as before. Check
    `check_engram_nodecay_cpu.py`. Backup: `before_engram_nodecay_20261128_204655/`.
11. **`loopslot5.py`: `matrix_rate`, `reader_rate`, `reader_wd`** (the owner's own rates per weight group). Check
    `check_own_rates_cpu.py` (all 7 groups). Backup: `before_own_rates_20261128_211854/`.
12. **`loopslot5.py`: `loop_rates`** (a multiplier per loop for its own changes, e.g. [1, 1.2, 1.5, 2]). Check
    `check_loop_rates_cpu.py`. Backup: `before_loop_rates_20261128_222021/`.
13. **`loopslot5.py`: `loop_lr: "continue"` and `fade: 0`** (owner, as UpLoop): a late loop learns at 0 until it
    switches on, then at the main rate where it is; with fade 0 it is used fully at once. Default (`"own"`, fade 0.05)
    as before. Check `check_loop_continue_cpu.py`. Backup: `before_loop_continue_20261128_223954/`.
14. **The results site** (`dashboard/`): `measures3.js` (the owner's table), `update.js` (rewritten for the new
    tests), `build3.js`, `index.html` (all old features kept, a "Results table" tab added). Old page:
    `dashboard/old/`.
15. **Plans** (`test50m/run_*_text2qa_s*.json`): round 1's 4 models, and the 14 x 476 series (`run_loop14x476_*`).
16. **29 Nov, `dashboard/update.js`: a run's "trained" and "failed" count only after its latest training start**, so
    a run trained again does not show an earlier attempt's failure (the gentle-multiplier run's 28 Nov attempt).
    Run on 29 Nov: `run_loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s1.json` (unchanged plan; CPU
    check `check_loop_rates_cpu.py` passed again with the 28 Nov `loop_lr` / `fade` code, whose defaults keep it as before).
17. **29 Nov, `nls/mech/loopslot5.py`: `loop_wd_scaled`** (owner: "give it a shot", tweak 1 after the gentle push):
    loop p's own changes get decay `d_wd / loop_rates[p]` (0.15 / 0.125 / 0.10 / 0.075), so rate x decay is 0.000825
    in every loop. Off by default. Check `work/scratch/tools/check_loop_wd_cpu.py`. Backup:
    `work/fixes_backup/before_loop_wd_scaled_20261129_044550/`. Plan
    `run_loop14x476_whole_engloopmatched_dense_ownrates_looprates_wdscaled_text2qa_s1.json`. `dashboard/update.js`
    shows the loops' own rate and decay ("Loops' own changes").
18. **29 Nov, the medium push** (owner: "remove the last change and suggest me push factor that is between gentle and
    strong", then "Yes, run it"): plan `run_loop14x476_whole_engloopmatched_dense_ownrates_looprates_mid_text2qa_s1.json`
    = the gentle-push plan with `loop_rates` [1, 1.25, 1.75, 3] (decay 0.15 on every loop, no `loop_wd_scaled`). No
    code change. Check `work/scratch/tools/check_loop_mid_cpu.py`.
19. **29 Nov, a second seed of the gentle push** (owner: "for this do a second seed"): plan
    `run_loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s2.json` = the seed-1 plan with `seed` 2, as the
    earlier seed-2 plans are made (the seed sets both the starting weights and the order of the training text; the
    tests are the same). No code change.
20. **29 Nov, experts, look back and sink back on the gentle push** (owner: "just add experts, look back and sink"):
    plan `run_loop14x476_lb512_engloopmatched_ownrates_looprates_text2qa_s1.json` = the gentle-push plan with test #4's
    `experts` 16, `expert_k` 4, `local_window` 512, `global_layers` [3, 6, 9, 12, 13], `attn_sink` true. The Engram
    table keeps no decay (the owner's rates). No code change. Check `work/scratch/tools/check_experts_back_cpu.py`: every
    weight both plans share learns the same; the new pickers and sinks get 0.011, no decay.
