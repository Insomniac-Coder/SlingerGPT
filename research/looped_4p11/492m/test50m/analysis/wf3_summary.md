# Workflow 3 (design), 28 Nov: a solid design from real gains

8 agents (gains auditor, consistency investigator, test checker; two designers; luck skeptic, 500M and cheats skeptic; final judge). Read only, 112 minutes, no errors. Full results: `wf3_results.json`.

## For the owner

This is a good starting point, not a final answer. Nothing tested makes two trainings of one design give the same facts results.

Correction: the quick chat suggestion (2 key/value sets, a bigger lookup table read in every loop) was wrong. Its "steady" result was two opposite moves cancelling, and the 500M cannot build it.

The model is your LoopPack with:
- A small lookup table on the last 2-3 word pieces, read once. The only part proven beyond luck: confident wrong answers about unknown people fall from 35 to 29 in 100, on every seed.
- Most layers looking back 256 word pieces, with a learned "look at nothing" option: best at finding earlier text, on one seed only, and the 500M's own ratio.
- 16 experts, 4 used per word piece: your choice; no result says otherwise.
- No notes in the training text.

The test: train it three times with different random starts (seeds 1, 2, 3). No code change, 2.5 hours. Pass, averaged: confident wrong answers at most 31 in 100, and finding a name given earlier in the text at least 48 in 100. Steady: the three stay within 7 and 26 points on those.

Facts asked in new words will still swing: every run stores them, but a bare question brings them out by luck. Re-scoring saved models (no training) shows whether the layout of the practice facts in the training text causes that. Only then is repairing it worth three more trainings.

## Final answer or starting point

A good starting point, not a final answer.

What is settled, as far as 38 scored runs can settle it: which parts go into the model. Both designers, working apart, arrived at the same model (they differed only in the Engram's rate), and both skeptics kept it.
- Proven beyond luck (one part): the Engram gives fewer confident made-up answers. Lower in 6 of 6 same-seed comparisons (-11.1, -6.2, -4.1, -2.3, -8.6, -2.7); 29.2 on average over 24 runs with an Engram against 35.2 over 12 without; luck on this number is 2.1 per run.
- Likely, from one seed each (two parts): the sink at look back 256 (far-back 43.0 -> 60.8), and 256 instead of 512 when a sink is used without an Engram (40.7 -> 60.8).
- Everything else is a tie, and each tie is broken by taking the 500M plan's own setting.

Why it is not a final answer:
1. Consistency, the main requirement, is not solved by any candidate. No part of any model reduces the seed swing (9 seed pairs, 14 Engram settings). This model will be steady where every design already is (confident made-up answers, loss) and will swing on facts asked in new words like every other design. I say so now, before the runs, so that it is not a surprise afterwards.
2. The swing is diagnosed but not cured. Every run stores the facts: with one training-style sentence about the person in front, the book is right 92.6% of the time (spread 4.6 over 37 models); the bare question gets 42.3% (spread 24.6). Why the bare question lands by luck is open between two readings that need different cures, and no existing number tells them apart (I tried one more split today; it fits both). One scoring pass on saved models, with no training, tells them apart.
3. Two of the parts have never been trained on a second seed, and every number was measured at a main rate (0.011) and a run length (8,000 updates) that the 500M will not use.

So the product is three things: the model as an exact plan that needs no code change; a three-training test with pass marks fixed now; and the smallest experiment that can find the cure for the swing, in the order it should be run.

## The design

**Look back 256 + sink + Engram 6.9% read once (table rate 0.055) + 16 experts with 4 used, on LoopPack. Trained on seeds 1, 2, 3 on the test bed as it is; then a scoring-only check and, only if that check supports it, a repair of the practice text on the same three seeds.**

THE MODEL. The owner's LoopPack at 48.9M. It is exactly the model of the scored run '256 + sink + Engram once (6.9%, rate 0.055)' (t50_sink_engram_once), with no notes in the training text. Nothing in it is new: every part exists in the code and has been trained.
- Body: 26 layers x 384 wide, 6 heads. 6 stored blocks run in 4 loops. Each weight is one 16-bit number (a shared base value plus a small change per loop). Loops 2-4 switch on at 25 / 50 / 75% of training.
- Reading the text: 21 layers look back only 256 word pieces. 5 layers (the last block of every loop, and the last layer) see the whole 1,024. Every head has one learned 'look at nothing' score (the sink). 3 key/value sets (2 heads share a set).
- Engram: a lookup table on the last 2-3 word pieces, 5,791 rows (6.9% of the size count, taken out of the experts' width). It sits in front of the first looped block and is read once. Its learning rate is 0.055. No weight decay on it.
- Feed-forward: 16 experts per layer (67 wide each); each word piece uses 4.
- Training: 8,000 rounds, main rate 0.011 falling to 0, weight decay 0.15, as every LoopPack run.

HOW THE PARTS WERE PICKED. A part is in only if it beat luck, or if it is a tie and this is the 500M plan's own setting.
- Beat luck: the Engram (fewer confident made-up answers, on every seed tried).
- Beat luck on one seed: the sink together with look back 256 (the largest far-back gain of any part).
- Ties, so the 500M's own setting: the smallest Engram share, one Engram read, 3 key/value sets (2 heads per set), experts.
- Left out: notes in the training text (they taught the test's own sentence and made the model copy a wrong note 47% of the time), 2 key/value sets, a bigger Engram, an Engram read in every loop, a reader per loop, weight decay on the Engram, look back 512, dense feed-forward, exact copies, and Engram rate 0.11 (never run with one read; it stays a one-key follow-up).

WHAT IT DOES ABOUT THE SEED SWING. Plainly: the model itself does nothing about it, because no part of any model does (9 seed pairs, 14 Engram settings). What this design adds is an order of work that can find the cure.
1. Three trainings of the model on the test bed as it is (seeds 1, 2, 3; no code change). They show whether its gains hold on every seed and how much it swings.
2. One scoring pass on saved models, no training. It answers one question: is it the kind of text in front of a question that decides whether a stored fact comes out?
3. Only if step 2 says yes, and the owner agrees: the same three seeds again with the practice facts written inside ordinary text (one small code change). That is a repair of the practice text, not a part of the model. No rise from it counts as a gain.

WHAT IT IS NOT. It is not a new idea. It is the base model workflow 2 picked, without the notes. What differs is what is claimed for it: one proven gain, two likely ones, and no claim that it swings less than other designs.

Base plan: D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once.json

This is the plan of the scored run '256 + sink + Engram once (6.9%, rate 0.055)' (t50_sink_engram_once, seed 1, trained 26 Nov). Its numbers on the new tests: confident made-up answers 26.0, facts average 31.7, far-back 60.8, right with the right note 56.9, right note made a right answer wrong 2.9, loss 0.7244; 36.6 minutes, 4.15 GB.

Its seed 2 and seed 3 copies already exist and were never trained: run_sink_engram_once_s2.json and run_sink_engram_once_s3.json. I compared the three files key by key: they differ only in name, save, seed and a written-out engram_lr 5 (the default in arch.py line 44, so the same maths).

How to read the plan change. Every model setting stays as in the base plan; only name, save and seed differ, and engram_lr 5 is written out (5 x main rate 0.011 = table rate 0.055). Seed 1 gets a new file name and model name because the queue skips a run whose name and settings are already in runs.jsonl (nls_lab.py lines 262-268) and the old save name would overwrite the 26 Nov model. In the two follow-up entries, N stands for the seed number, in the file name, the model name and the seed. The runner work/scratch/run_queue.sh expects the file run_PLAN.json to hold the model name t50_PLAN (PLAN = the plan's name); every name follows that. The keys listed as absent must stay absent: no engram_loops key means the table is read once.

Size: 48,907,100 for every run of the model (0.015% above 48.9M).

- It is the count the CPU plan check expects for this plan (D:/Code_secondary/llm-demo/work/scratch/tools/check_plans_cpu.py line 7: 'sink_engram_once': 48_907_100).
- Of it, the Engram is 3,360,512 (6.9%); the experts are 67 wide instead of 74 to make that room; the sink is 156 (6 heads x 26 layers).
- engram_lr, the seed and facts_inline change no weight, so the count is the same in all runs of the model.
- The partner without an Engram (run_D.json) is 48,907,036 (the same check file).
- The training program prints 58.971M, because it also counts the shared training copy of every looped slot, which exists only while training.
- Each run: about 37 minutes of training (the seed-1 run: 36.6 minutes, 4.15 GB) plus about 8 minutes of scoring.

### Parts

| Part | Setting | Why | Audit verdict | Carries to 500M |
|---|---|---|---|---|
| Engram switched on: a lookup table on the last 2-3 word pieces, in front of the first looped block | engram [1], engram_hashes 4, engram_dim 64. Existing keys, as in the base plan. | It is the only gain on an ability that matters most that is proven beyond luck: fewer confident made-up answers. Its facts gain is likely but not proven, so the design does not rest on it. | proven for confident made-up answers; likely for facts; luck for note use | Likely in kind. The 500M plan has it at 65,521 rows = 7.0%, with 'before layer 2, once' as one of its own test options (LOOPED_4P11_DESIGN.md lines 22 and 130). It costs 69.7 MB of the 397 MB file (line 104). It cannot be measured at the 500M as planned, because its training text has no made-up people (committee REPORT.md line 42); a 120M check is the last place to measure it. |
| Engram share: 6.9% of the size count | engram_slots 5791 with ffn 1072 (experts 67 wide instead of 74, so the size count stays at 48.9M). | No bigger share helped anything beyond luck, bigger shares leaned a little worse on made-up answers every time, and 6.9% is the 500M's own share. | luck: no share is better. The smallest tested share is kept. | As a choice: 6.9% here, 7.0% there. That no bigger share helps is a 50M finding from 8,000 updates. The Engram paper (arXiv 2601.07372, read today) found its best split with 20-25% of the not-always-used weights (experts plus table) in the table, at far larger training; at the 500M the table is about 12% of those weights. So the share stays an open question at the 500M. |
| Engram rate: 0.055, written as a number; no weight decay on the table | engram_lr 5 (5 x main rate 0.011 = table rate 0.055; arch.py line 44, base.py lines 195-196). engram_decay left out. | 0.055 is the rate at which this exact form (6.9%, one read) was trained, twice, and both times it gave the made-up gain. A higher rate leaned a little better, but never with one read, so 0.11 stays a one-key follow-up and is not part of the design. | likely (a higher rate gives a little fewer confident made-up answers); weight decay on the Engram: untested | Write it as an explicit number in the plan, and test two values in the full-size test run. I checked both rules by arithmetic. The table's total movement is about rate x updates: here 0.055-0.11 x 8,000 = 440-880. The plan's default of 5 x the main rate gives about 0.01 x 76,300 updates = 763, inside that range; and 5 x is the Engram paper's own recipe (Adam, rate scaled 5 x, no weight decay; read today). The same number as here, 0.055 x 76,300, gives about 4,200, five times more than anything ever run. Neither rule has been run past 8,000 updates. The one bad run here (rate 0.011, 8,000 updates) had a total of only 88. |
| Engram read once | No engram_loops key in args: one read, in front of the first looped block in loop 1 (loopslot5.py lines 436 and 860). | Once against every loop is a tie on every number, so the simpler form is kept. One read leaned better on the proven ability and on far-back, and it is one of the 500M plan's own test options. | luck: either choice is supported equally | 'Before layer 2, once' is one of the options of the plan's test 4 (LOOPED_4P11_DESIGN.md line 130), not yet its choice. No seed pair exists for one read; the three trainings give the first. Whether one read avoids the extra far-back swing seen in Engram runs (far-back 400: luck 11.5 per run with an Engram against 3.9 without, all measured with a read in every loop at 512 + sink) is unknown. |
| Look back 256 in the local layers, with 5 whole-text layers | local_window 256, global_layers [6, 12, 18, 24, 25]: 21 layers look back 256 word pieces; the last block of each loop and the last layer see the whole 1,024. | A quarter of the text is the 500M's own ratio, and it is the setting where the one clear sink gain was measured. With this design's Engram on, 256 against 512 is a tie, so this is a choice by ratio, not a measured gain. | likely (256 over 512 when a sink is used and no Engram, one seed); luck (look back alone; 256 against 512 with an Engram); untested (the choice of whole-text layers) | As the plan's own ratio: 1,024 of 4,096 with block E in every loop and layer 22 seeing the whole text (LOOPED_4P11_DESIGN.md lines 28-31, 55, 132). Phone memory 97 MB against 231 MB at 4,096 pieces (line 116). The quarter holds only in the 50-78B phase and in 4,096-piece use; before that the local layers see all, then half, of each text (line 61). Far-back distances must be restated as shares of the look back: 100 and 400 here are 0.39 and 1.56 look backs, so 400 and 1,600 pieces there. |
| The sink | attn_sink true: one learned look-at-nothing score per head and layer (156 weights). | At look back 256 it gave the largest far-back gain of any part. At 512 without an Engram it did not help, so it is used only together with 256. | likely at look back 256 (one seed); hurts at 512 without an Engram | Unsettled, and the plan's own test must decide it. It is existing practice and costs 440 weights (LOOPED_4P11_DESIGN.md line 56). But no whole-text run ever had a sink, and the 500M's local layers see the whole text for its first 25B pieces; from 25B to 50B they see half, the ratio where the sink lowered far-back here; only the 50-78B phase matches the one helpful pair (line 61). The three trainings give it a second and a third seed. |
| Experts: 16 per layer, 4 used per word piece | experts 16, expert_k 4, ffn 1072 (67 wide each). | The owner keeps experts, and the results do not clearly say otherwise: dense beat experts beyond luck on loss only. Experts cut the feed-forward work to a quarter. | luck on every ability that matters; dense wins on loss only | Yes, as the plan's own setting (16 experts of 248, 4 used; 34.6% of the plain model's training maths; LOOPED_4P11_DESIGN.md lines 20 and 110). It is a cost choice, not a measured ability gain. The 50M experts are 67 wide, below the 128 the plan says the GPU runs well; the 500M's are 248, so timing does not carry. |
| 3 key/value sets (2 heads share a set) | kv_heads 3. | It is the 500M's ratio. 2 sets showed nothing beyond luck, and 3 heads per set cannot be built with 20 heads. | luck | Yes: 2 heads per set is the plan's 10 sets for 20 heads (LOOPED_4P11_DESIGN.md line 19). Fewer sets (4 or 5 heads per set) can be built but were never tested. |
| LoopPack core, unchanged, with the rate falling to 0 | 26 layers x 384, 6 heads, 6 stored blocks x 4 loops, one 16-bit number per weight (4 shared x 11 per loop), loops on at 25 / 50 / 75%, per-loop rate 2 x with decay 0.075, main rate 0.011 falling to 0 by cosine (nls_lab.py line 205), weight decay 0.15, 8,000 rounds. No exact copies. | It is the owner's design and the base of all 37 LoopPack runs; changing it would void every luck size used here. The rate ends at 0 in every scored run, so the saved weights have stopped moving. | not varied (core); luck (exact copies); likely but not separable into parts (plain pico-style design) | By construction, with two open points. Every LoopPack result is at main rate 0.011; the 500M will sweep 0.0015 / 0.002 / 0.003 (LOOPED_4P11_DESIGN.md line 88), and no LoopPack run exists at a low main rate. And the plan ends its rate at 10% of the peak (line 89), which no scored run did: end at 0 as tested. |
| Left out on purpose | No notes in the mix, no engram_loops, no engram_readers, no engram_decay, no Engram share above 6.9%, engram_lr not 10, kv_heads not 2, no dense feed-forward, no exact_share, look back not 512. | Each is a confirmed test shortcut, a tie on the abilities that matter, untested on its own, or not buildable at the 500M. | hurts (notes; sink at 512 without an Engram); luck (reader per loop, 2 sets, exact copies, dense, bigger share); untested (decay) | None is needed at the 500M. Exact copies are in the 500M plan as an option; nothing here speaks for or against them on abilities. |
| Not a model part: the practice-text repair that the follow-up tests (fact documents written inside ordinary text) | facts_inline 2.07 (new key, off by default). Every row of ordinary text gets 2 or 3 whole fact documents written into it, instead of 1 row in 10 being fact documents only. Same people, facts, training sentences, sightings (about 166 / 50 / 27 / 7) and share of the text (about 10%). Every test stays as it is. | It is the only cure on the table for the seed swing, and it sits in the practice text, not in the model. Today a fact never follows ordinary text in training, and after ordinary text every model is at guessing. If the kind of text in front is what decides whether a stored fact comes out, then a bare question at the start of a text is the undecided case, and one kind of training row removes the thing that is decided by luck. Whether that is the cause is exactly what the scoring-only check finds out first. | Not a model part, so the audit has no verdict. Consistency investigator: the best-supported fix, cause medium sure, effect untested. Both skeptics: test it, on the same seeds as the unrepaired runs, and count nothing from it as a gain. | Nothing to add to the 500M: its text is real text, where facts already sit inside running text. If the repair works, the rule for any later practice run with made-up people (for example at 120M) is to write them inside the text. The 500M mix still keeps documents by kind (web 39.5%, code 11.9%, maths 9.5%, questions and answers 4.9%; data_mix.md), so a softer form of the same switch could form there. That is an expectation either way, not a measurement. |

### Consistency plan

'Luck' below = how far one run sits from its own design's average, worked out from the 9 seed pairs (two runs of one design differ by 1.41 times this on average).

1. WHAT IS KNOWN ABOUT THE SWING (I recounted each number with node from questions.json and models.json)
- Every scored model stores the facts. Book questions, people seen 27-166 times, first new wording: 92.6% right (spread 4.6 over 37 models) with one training-style sentence about the person in front; 42.3% (spread 24.6) for the bare question; 6.2% after 100 word pieces of ordinary text.
- So what moves between seeds is whether a bare question brings the stored fact out. Loss moves 0.0006 per run while 20.3-35.8% of the 7,200 answers about people seen 166 times change, in all 9 pairs.
- Most of the swing of the facts number is all ways of asking moving together. One way of asking moves 21.8 points between two seeds (typical size); the 16-way average moves 11.8, where ways moving on their own would give 5.4. Call that the shared part. Without it, luck on facts seen 166 times would be about 3.3 per run instead of 8.3.
- The rest is each way of asking on its own: after the shared part is taken out, a book or year way of asking still moves about 16 points per run. Nothing on the table touches that.
- It is not the seed as such. Same seed, only the Engram rate moved from 0.095 to 0.11: facts 33.2 -> 45.6. Two designs on one seed are as far apart (15.4 points per way of asking, 101 pairs) as one design on two seeds (14.1, 5 pairs). And even the same seed need not give the same model twice: the speed audit found that two fresh runs of one forward and backward pass do not always give the same last bits (443 of 444 gradients the same in some jobs, only 74 to 179 in others, cause not found; test50m/audit/fixes.md lines 1121-1126), and six runs logged with identical settings and seed on 17 Nov (sameness_gate in runs.jsonl, a small model) ended at loss 0.9211 to 0.9251.
- Nothing tested in any model reduces it (a ten times lower Engram rate with decay, a reader per loop, 2 key/value sets: all no).

2. TWO READINGS OF THE CAUSE, AND WHY THE ORDER OF WORK MATTERS
- Reading A, the kind of text in front decides. The test bed trains on rows that are all facts or all ordinary text (nls_lab.py lines 126-134). A bare question at the start of a text is the undecided case, and each run settles it differently. The cure would be one kind of row: facts inside ordinary text.
- Reading B, the wording decides. A new wording only works once a familiar sentence about that same person has brought the fact up. Then the practice-text repair would not help.
- The existing numbers fit both (see the last part in the parts list). One scoring pass separates them. That is why the scoring check comes before any repair training.

3. WHAT MAKES THIS DESIGN STEADY, AND WHAT DOES NOT
- It rests on a gain that showed on every seed tried, on a number that barely swings (confident made-up answers: luck 2.1 per run against a gain of about 6).
- No setting is taken from the top of a table of single runs. The share is the smallest tested, the rate is the one this form was trained at, one read is the simpler form, 256 + sink is the 500M's quarter.
- The rate ends at 0, as in all 38 scored runs.
- The reading rule: decide on the mean of the three seeds, show the worst seed, never read one run.
- What the model does NOT make steady: facts asked in new words (expect luck of about 7.5 per run on the facts average, as in every design). Far-back at 256 + sink with one read: unknown, the three trainings are its first seeds 2 and 3.

4. THE ORDER OF WORK
Step 1. The three trainings on the test bed as it is (the test; marks under 'test').
Step 2. The scoring-only check, no training, about an hour of scoring. It can run before or after step 1.
- What: evals2_lead.py (see code_change) on the 18 saved models of the 9 seed pairs.
- Read: for each pair, the shared move = the average of the 8 book and year ways of asking on seed 2 minus the same on seed 1. Bare, its typical size over the 9 pairs is 17.8 (root mean square of my recount: 0.8, -13.6, -7.6, +30.8, -34.0, +1.4, +3.0, +19.6, +10.1), and the average level of those 8 ways over the 18 models is 52.1.
- Mark, fixed now. With another person's document in front: typical size of the shared move at most 11.5 AND the average level up by at least 10 points = 'the kind of text in front decides' (reading A). Anything else = reading A is not shown.
- Odds: if the shared swing is gone in that setting the mark is met 93 times in 100; if it is unchanged, 7 times in 100; if it is halved, about even.
Step 3. Only if step 2 meets its mark and the owner says yes to changing the practice text: the same model on seeds 1, 2, 3 with facts_inline 2.07 (three trainings, about 2.5 hours). Marks, fixed now:
- R1, the layout took effect: the log's 'exposures level 100' reads 160-172, and '100 words of other text, no note' is at least 15 on every seed (all 38 scored runs: 4.6-8.3). If not, stop and check the change.
- R2, no collapse: facts seen 166 times, mean of the three repaired runs, not more than 12 below the mean of the three unrepaired runs. Otherwise a closer agreement between seeds could just be recall falling everywhere, and the result is not read as a cure.
- R3, the swing: facts seen 166 times, highest minus lowest of the three seeds. Above 12: not cured (if the shared part were gone this would happen 3 times in 100; today it happens 56 times in 100). At most 12: train seeds 4 and 5; cured only if the highest minus lowest of all five is at most 10 (luck alone gives that 8 times in 100; with the shared part gone, 79 times in 100). Three seeds alone cannot settle it: within 8 happens 22 times in 100 by luck.
- Reported with R3: for every pair of seeds, the shared move of the 8 book and year ways of asking, and whether 4 or more of the 16 ways moved the same way by more than 15 with none the other way (3 of today's 9 pairs did).
- What a pass means: the facts average is steadier and the swing came from the practice text. It does not mean two trainings answer alike: each way of asking keeps its own 16 points per run.
- Everything else from these runs (confident made-up answers, far-back, loss) is read against the same seed of step 1 as the layout's effect. A shift of more than 3.4 in the three-seed mean of confident made-up answers, or more than 12.5 in far-back, is the layout's doing. Nothing from step 3 is counted as a gain of the model.
Step 4. If step 3 was trained, whatever its result: the same model without the Engram on the repaired text, seeds 1 and 2 (run_D.json + facts_inline; two trainings). Reason: the one proven gain was only ever measured with rows of pure facts in training. It holds on the repaired text if the three Engram runs average at least 3.8 lower on confident made-up answers than the two runs without.
Free extra, the owner's call (the owner's rule of 27 Nov: Engram off only when asked): score the three new models once more with the Engram switched off (existing flag: evals2.py NAME --engram-off). It has never been run (0 such rows in evals2.jsonl) and shows whether the made-up gain sits in the table itself.

5. WHAT THREE SEEDS CAN AND CANNOT SHOW
They can show that the gains are there on average and that nothing swings more than ordinary luck. They cannot show that this design swings less than another: three seeds fix a spread only to within a factor of about 0.5 to 6. That is why the graded marks are means, and the steadiness lines are set at what ordinary luck gives 19 times in 20.

6. FOR THE 500M
Only one 500M run will exist, so steadiness there can only mean choices that do not depend on a lucky seed. This design gives that for the Engram (a gain on every seed) and nothing more yet.

### Expected scores

All numbers are on the new tests (evals2), out of 100 unless stated. 'Luck' = how far one run sits from its own design's average, recounted from the 9 seed pairs: confident made-up answers 2.1, facts average 7.5 for Engram designs (facts seen 166 times 8.3), far-back 7.8 with an Engram (3.5 without), right with the right note 4.5, never-seen people right with the note 3.2, right note made it wrong 1.0, loss 0.0006. These sizes could be 0.7 to 1.8 times off. 'Any one seed' = centre plus or minus 2 lucks.

THE THREE TRAININGS (test bed as it is). The centres start from the one scored run of this exact model (t50_sink_engram_once, seed 1). That run is near the top of the table on the two numbers the design rests on (confident made-up answers 26.0, 3rd lowest of the 37 runs without notes; far-back 60.8, 5th of 38), so I set the centres a little worse than it.

| Number | Centre | Any one seed | Mean of 3 | Compared with |
|---|---|---|---|---|
| Confident made-up answers % (lower is better) | 28 | 24-32 | 25.5-30.5 | Without an Engram: 34.6 (256 + sink), 36.9 / 33.4 (512 + sink), 32.8-41.4 for all 11 expert runs. The nine runs at rate 0.055 average 29.1; the two one-read runs 26.0 and 29.4. The design's one proven gain. |
| Far-back average | 57 | 41-73 | 48-66 | 256 without a sink 43.0 / 48.2; 512 + sink without an Engram 40.7 / 41.7; the three scored 256 + sink runs (all seed 1) 60.8, 60.8, 56.9. |
| Far-back 400 | 46 | 23-69 | - | 256 without a sink 28.4 / 32.0. |
| Facts, average of seen 166 / 50 / 27 | 32 | 17-47 | 23-41 | Engram runs average 35.6; without one 20.6 (12.4-34.7). A likely gain. One seed can still land near 20. |
| Rare facts, seen 7 times | 11 | 8-14 | - | Engram runs 8.9-14.8, without one 7.7-13.1. Luck-sized. |
| Right with the right note | 57 | 48-66 | - | All runs without notes in training 48.8-73.8. No gain expected. |
| Never-seen people right with the note | 14 | 8-20 | - | Every expert run without notes is 10-23; the three 256 + sink runs are 12.0-14.0, the low end. A likely weak spot. |
| Right note made a right answer wrong, per 100 (lower) | about 3 | 1-5 | - | All 38 runs 0.6-4.6. Not 0. |
| Copies a wrong note % (lower) | 12 | 5-19 | - | About 10 in runs without notes in training. |
| Loss per letter (lower) | 0.7244 | 0.7232-0.7256 | - | The same model, seed 1: 0.7244. |

In plain words: level with the best scored runs on confident made-up answers, among the better ones on far-back, likely above the runs without an Engram on facts but with the usual swing between seeds, and no better than the rest at using a note.

How I expect the marks to fall (my estimate, said before the runs): the two graded marks are both met about 9 times in 10 by a sound design (7 to 8 in 10 if luck is 1.5 times bigger than the 9 pairs say). Confident made-up answers and loss stay inside their steadiness lines about 19 times in 20 each. Far-back within 12: unknown; it happens about 1 time in 2 even for a design that swings like the other Engram designs. Facts seen 166 times within 8: about 1 time in 5, by luck alone.

Seed 1 trained twice (26 Nov and now): I expect the two to differ about as much as two different seeds do, because two fresh runs do not always give the same last bits on this machine (audit/fixes.md lines 1121-1126) and training magnifies such differences. If they come out the same instead, I was wrong, and that is good news (a rerun reproduces).

THE REPAIRED-TEXT RUNS (only if step 3 happens). No run has this layout, so I give no centre for facts.
- '100 words of other text, no note': expected to leave guessing (4.6-8.3 in all 38 today), because every training row then shows a fact after ordinary text. Reasoning, not measured. It only confirms the repair is in effect; it is not an ability gained.
- Facts level: unknown, and it could go either way. Almost no training row will start with a fact (about 1 in 460), while the facts test asks at the very start of a text. Not counted either way.
- Facts seed swing: if reading A is right and the shared part goes, luck on facts seen 166 times falls from 8.3 to about 3.3 per run. If the cause is elsewhere, nothing changes.
- Loss: likely a little worse (0.0005 to 0.003), because two fact documents now cut every row of ordinary text. Reasoning.
- Confident made-up answers and far-back: no known reason for a change; read against the same seed of the unrepaired runs.

### Test-shortcut check

I checked every number the design is judged on against the test checker's list and against the code.

1. No notes in the training text. The confirmed shortcut is not in this design: notes.py lines 30-31 build training notes from facts.TRAIN[attr][0], whose first form is the note test's own sentence (evals2.py line 64). No training-data change of any kind is part of the model or of the three trainings.

2. Confident made-up answers (the proven gain, graded): no shortcut found. The questions are about people who were never in training; the wrong answers are matched in familiarity for book and drawn evenly for town, year and job (evals2.py lines 193-209), so a lookup table cannot win by how common a value is; being right on never-seen people sits at guessing (5.7-6.2). It is read as 'fewer confident wrong guesses', not as 'knows what it does not know': the test checker found the same share on wrong answers about known people.

3. Far-back (graded on the mean): a constant guess scores exactly 6.25 (the names are balanced). Two limits, not shortcuts. The question repeats the planted sentence's own words (evals2.py lines 49-52), which a table on 2-3 word pieces may help with; but the level this design counts on (60.8) is also reached with no Engram at all (t50_D_local_sink). And 400 back lies outside a 256 look back but inside a 512 one, so part of '256 beats 512' may be where the distance sits. It is counted as likely, from one seed, never as proven.

4. Facts are not graded and no facts gain is claimed. The reasons: the facts number stands on 16 ways of asking and swings by luck; the third wording ('X, best-known book:') is a training phrase without its verb; and knowing a decade or one title word is enough to win a book or year question. No setting was picked on a facts score, and none from the top of a table of single runs, so the best-of-16-lucky-draws problem does not apply. Seed 1 of this model is not a top scorer on facts (31.7, 7th lowest of the 24 Engram runs); on the two graded numbers it is near the top, and the expected scores are set lower for that reason.

5. Numbers the test checker calls bent are not used to judge: 'how much a right note helps' (the facts score again with a minus sign, r = -0.74), 'seen vs never seen' (a copy of facts, r = 0.95), the ranking points, far-back 900 (at guessing in all 38), 'asked in training words', and 'right note made a right answer wrong' as anything more than a flag.

6. The scoring-only check is a diagnosis, not a score. It puts a training-style document in front of the question on purpose, which is the opposite of a fair test, so its numbers are never used to rank a model or shown as an ability. Its 'bare' rows must reproduce the existing facts numbers exactly, which is its guard against a scoring mistake.

7. The practice-text repair (follow-up only). It adds no sentence, wording or question form: the documents are the ones training uses today (facts.TRAIN, facts.py lines 58-70). The 16 new wordings, the note sentence used as a note, and the 'According to the records' wordings appear nowhere in training. Two honest points:
   a) It moves training AWAY from the facts test's own shape. Today 1 training row in 10 starts with a fact, as every facts question does; afterwards about 1 row in 460 does. So a facts score that holds or rises cannot come from a taught format.
   b) It does make 'ordinary text, then a fact' part of training, which is the shape of three note-test conditions. So '100 words of other text, no note', 'how much a right note 100 words earlier helps' and 'never-seen people: note 100 words earlier' will move because of the layout alone. They are not counted for any design and never compared across layouts.
   Nothing from the repaired runs is counted as a gain at all. They are read for one thing: do the seeds agree, without recall having fallen.

### Risks

1. Consistency is not delivered by the model. No proven cure for the seed swing exists. If the scoring check does not support reading A, or the repair misses its marks, this design is steady only where every design already is, and facts have to be judged on means over seeds (luck about 4.3 on a three-seed mean of the facts average).

2. The cure on the table may be the wrong one. Whether the kind of text in front is the cause is my reading at about even odds; the existing numbers fit a second reading equally well. Even if the repair works, it removes only the shared part of the swing: each way of asking keeps about 16 points per run of its own.

3. The repair changes the test bed's training text. It needs the owner's yes. Its facts and note numbers cannot be compared with the 38 scored runs, and adopting it means the comparison with and without an Engram has to be measured again on it (step 4).

4. Both far-back gains (the sink at 256; 256 instead of 512) rest on seed 1. Seeds 2 and 3 are the first look at their spread. With an Engram, far-back 400 swung 11.5 per run at 512 + sink; unknown here.

5. The one existing run of this model sits near the top of the table on both graded numbers (confident made-up answers 26.0, far-back 60.8). Some of that is luck; the true levels are more likely about 28 and 57.

6. One read against a read in every loop is a tie. One read may cost a few facts (2.4 and 8.6 lower in the two matched pairs, inside luck).

7. Reading a note is weak in every model (never-seen people right with the note: 10-23 in all expert runs), and the three 256 + sink runs sit at the low end (12.0-14.0). The sink at 256 may cost a little here (-7.5, one pair, under the 8.9 line). This design does not fix it, and nothing proven does.

8. 'A right note made a right answer wrong' will not be 0. Expect about 3 per 100; the Engram runs average 2.6 against 1.9 without. No scored model meets the owner's rule.

9. 'Confident made-up answers' measures confident wrong guesses at the very start of a text. It does not show that the model knows what it does not know, and where the gain comes from is unmeasured (the Engram-off scoring was never run). The gain may also lean on the 50M's narrow experts: the dense run without an Engram reached 27.9 (one seed).

10. Scale. Every LoopPack result is at main rate 0.011, 8,000 updates and 5.4 pieces per weight; the 500M uses a lower main rate, 76,300 updates, a 32 times bigger batch and 160 pieces per weight. Directions may carry; sizes will not. The plain pico-style design's lead on rare facts and loss (one seed, about eight differences) may be a main-rate effect; no LoopPack run at a low main rate exists to tell.

11. Experts are kept as the owner's choice and for cost. No 50M ability gain is shown for them, and dense has the better loss.

12. The luck sizes come from 9 seed pairs and could be 0.7 to 1.8 times off. If they are 1.5 times too small, a sound design meets both graded marks only 7 to 8 times in 10.

13. Code edits alone move single runs (same settings and seed, t50_B_experts -> t50_B2_new: confident made-up answers +3.1). That is why seed 1 is trained again on today's code instead of reusing the 26 Nov run in the means.

14. The two new pieces of code were written by reading, not run. The fact-text change has a CPU check and a log line that must read 160-172; the scoring script must reproduce known numbers before its other rows are used.

15. Running. One GPU job at a time; the three trainings take about 2.5 hours with scoring. The last queue (28 Nov) stopped because nvidia-smi failed (run_sink256_engram_once_notes_queue.log), and none of its runs was trained: check the GPU first.

## The test

Three trainings of the same model, same settings, only the seed changed. One at a time. Each is about 37 minutes of training plus about 8 minutes of scoring, so about 2.5 hours in all. No code change.

Before the first: check the GPU (the last queue on 28 Nov stopped because nvidia-smi failed).

Order:
1. Seed 2: D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once_s2.json (exists; model t50_sink_engram_once_s2).
2. Seed 3: D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once_s3.json (exists; model t50_sink_engram_once_s3).
3. Seed 1 again: D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once_s1.json (new file: the base plan with name and save t50_sink_engram_once_s1, seed 1, engram_lr 5). The 26 Nov seed-1 run stays as it is.

Why this order: after two runs there is already a three-seed set together with the 26 Nov run, in case a run has to wait. Why seed 1 is trained again: the code changed on 27 Nov (arch.py, base.py, loopslot5.py), and code edits meant to be the same maths have moved single runs before; training it again also shows, for free, what the same recipe with the same seed gives the second time.

After each run: the old scores and the new tests (evals2), as the runner work/scratch/run_queue.sh does (bash work/scratch/run_queue.sh TAG sink_engram_once_s2 sink_engram_once_s3 sink_engram_once_s1). After the third: analysis/export_questions.py, for the numbers by way of asking.

The marks are read on the three new runs. The 26 Nov run is shown beside them and is not in the means.

### Pass rule (fixed before any result)

Fixed now, before any result. All numbers from the new tests (evals2), on the three new runs.

HEALTH (a run that misses this is broken, is fixed and trained again, and is not judged): the size count prints 48,907,100; loss per letter at most 0.7270; the log's 'exposures level 100' reads 160-172.

GOOD (graded; the mean of the three seeds):
- G1. Confident made-up answers: mean at most 31.0. (Every expert run without an Engram is 32.8 or higher; their mean is 35.8.)
- G2. Far-back average: mean at least 48.0. (Above the mean of 256 without a sink, 45.6, and of 512 + sink without an Engram, 41.2.)
PASS = G1 and G2.

STEADY (the numbers are under what_consistent_means_in_numbers): confident made-up answers, loss and far-back each have a line for the highest minus the lowest of the three seeds. A number over its line swings more than ordinary luck gives 19 times in 20. That is a flag on that number, to be settled with seeds 4 and 5; it is not a fail of the model.

REPORTED, NOT GRADED:
- Facts: the three-seed mean, the worst seed, and every way of asking. Facts are expected to swing; that is not a fail. One flag: a three-seed mean of the facts average below 25 would mean the Engram's likely facts gain did not show in this form (a sound Engram design is at 25 or more about 19 times in 20; a design at the no-Engram level about 1 time in 10).
- Right note made a right answer wrong: flag if above 5.0 on any seed (all 38 scored runs are 0.6-4.6). The owner's rule asks for 0; no model reaches it.
- Right with the right note, never-seen people right with the note, copies a wrong note, rare facts: shown with the range of the 38 runs.
- The worst seed of every graded number.

WHY MEANS, AND NOT 'EVERY SEED UNDER A LINE'. I simulated both with the luck sizes from the 9 seed pairs. Per-seed lines fail a sound design 2 to 5 times in 10 and add nothing: the mean alone already fails a design without the Engram's gain.

ODDS OF THIS RULE (my simulation, normal luck):
- A sound design (true level 28.3 on confident made-up answers, 57 on far-back): G1 met 99 times in 100, G2 98 in 100, both about 96 in 100. At 29.2 and 55: about 88 in 100. If luck is 1.5 times bigger than the 9 pairs say: 71 to 85 in 100.
- A design without the Engram's gain (35.2): G1 met 1 time in 1,000. A weak Engram at 31.5: 34 in 100.
- Far-back at the level of 512 + sink without an Engram (41.2): G2 met under 1 time in 1,000 (7 in 100 if it swings like the Engram runs). At the level of 256 without a sink (45.6): 12 to 30 in 100.

WHAT A PASS MEANS. On three trainings the model keeps its proven gain and its far-back level. It does not mean the model is steadier than other designs, and it does not mean the facts swing is solved. That is the job of the scoring check and the repair runs (design, consistency_plan), whose marks are also fixed there.

### What consistent means in numbers

'Consistent' has three meanings here, from loose to strict. Each is a number, fixed now.

1. THE NUMBERS THAT MATTER STAY PUT. Highest minus lowest of the three seeds:
- Confident made-up answers: at most 7.0. (Ordinary luck of 2.1 per run stays inside this 19 times in 20.)
- Loss per letter: at most 0.0020.
- Far-back average: at most 12 = as steady as the designs without an Engram (they stay inside 12 about 19 times in 20; a design that swings like the other Engram designs does so about 1 time in 2). From 12 to 26 = the usual swing of Engram designs. Above 26 = more than any design has shown.
- Facts seen 166 times: at most 8 would be steadier than the known lottery; luck alone gives that about 1 time in 5, so from three seeds it is a hint, not proof. Up to 27 is the known lottery (the 9 pairs: 0.2 to 24.9 between two seeds).
The model is 'consistent on what it controls' if the first three lines hold. I expect the first two to hold, the third is unknown, and I expect facts NOT to be steady.

2. THE FACTS AVERAGE STAYS PUT ACROSS FIVE TRAININGS. This is the mark for a cure of the swing, used in the repair runs: facts seen 166 times, highest minus lowest of five seeds at most 10. Luck alone gives that 8 times in 100; with the shared part of the swing gone, 79 times in 100.

3. TWO TRAININGS ANSWER ALIKE (the strict meaning). For each pair of seeds, over the 16 ways of asking about people seen 166 times (4 kinds x 4 new wordings, 450 people each): the average move is at most 6 points and no way of asking moves more than 25. The 9 existing pairs show 6.6-25.1 and 26-82, so none of them meets it, including the three whose averages look steady. This model is not expected to meet it, and no cure on the table reaches it: with the shared part gone, a book or year way of asking still moves about 16 points per run on its own.

ALSO SHOWN: THE SAME SEED TRAINED TWICE. Seed 1 of 26 Nov against seed 1 trained now, over the same 16 ways of asking. An average move of 3 or less would mean a rerun reproduces the model. An average move of 6.6 or more (the smallest of the 9 seed pairs) means the same seed re-rolls like a new seed, so the seed is not the cause and holding it fixed cannot give consistency. I expect the second: the speed audit found that two fresh runs of one forward and backward pass do not always give the same last bits (test50m/audit/fixes.md lines 1121-1126), and six runs logged with identical settings and seed on 17 Nov ended at loss 0.9211 to 0.9251.

WHAT THREE SEEDS CANNOT SHOW. They cannot prove that this design swings less than another one: three seeds fix a spread only to within a factor of about 0.5 to 6. They can show that nothing swings more than ordinary luck, and that the gains are there on average.

### Compared against

All existing runs, new tests, from D:/Code_secondary/llm-demo/research/492m/test50m/analysis/pack/models.json.

1. The same model, seed 1, trained 26 Nov (t50_sink_engram_once): confident made-up answers 26.0, facts average 31.7 (seen 166 times: 40.2), far-back 60.8 (72.3 at 100 back, 49.4 at 400), right with the right note 56.9, never-seen people right with the note 14.0, right note made it wrong 2.9, copies a wrong note 11.8, loss 0.7244. It is the reference for 'the same recipe and seed, trained twice'.

2. The same model without the Engram, seed 1 (t50_D_local_sink): confident made-up answers 34.6, facts 24.2, far-back 60.8, loss 0.7246. This is what the Engram has to beat on made-up answers; no such run exists yet for seeds 2 and 3.

3. For confident made-up answers: all 11 expert runs without an Engram (32.8-41.4, mean 35.8), among them 512 + sink without an Engram on seeds 1 and 2 (t50_sink512_noengram and _s2: 36.9 / 33.4). All 24 runs with an Engram: 25.8-35.0, mean 29.2. The other one-read run, whole text, seed 2 (t50_whole_engram_once): 29.4.

4. For far-back: look back 256 without a sink, seeds 1 and 2 (t50_C_local, t50_C_s2: 43.0 / 48.2); 512 + sink without an Engram (40.7 / 41.7); the other two 256 + sink runs, both seed 1 (t50_D_local_sink 60.8, t50_sink_engram_loops 56.9); the 20 Engram runs at 512 + sink (mean 54.7, seed 1 runs 47.0-65.0).

5. For how much is ordinary luck: the 9 seed pairs in D:/Code_secondary/llm-demo/research/492m/test50m/analysis/pack/seed_pairs.md. Luck per run: confident made-up answers 2.1, facts average 6.9 (7.5 with an Engram), facts seen 166 times 8.3, far-back 6.3 (3.5 without an Engram, 7.8 with), loss 0.0006. For the 16 ways of asking: the same 9 pairs, counted from questions.json (average move per way 6.6-25.1; largest move 26-82).

6. Not compared with: the run with notes in the training text (its note numbers come from the test's own sentence), and the plain pico-style 50M as a design (one seed, about eight settings different); its rare facts (19.3) and loss (0.7024) are shown only as the known price of the looped design.

## Candidates

The final design is a merge: the model of designer-consistent-first, inside the two-step test structure of designer-everything-proven, with both skeptics' changes. I rechecked every number below with node.

1. designer-everything-proven (256 + sink, Engram 6.9% read once at rate 0.11; three seeds on the test bed as it is and three with the facts inside ordinary text). KEPT IN PART.
- Kept: its structure. An arm on the known test bed, comparable with all 38 runs, and a separate arm for the practice-text repair on the same seeds, with nothing from the repair counted as a gain.
- Changed: the Engram rate. 0.11 with one read at 256 + sink has never been run; every rate step was measured with a read in every loop at 512 + sink, and each is inside luck. The design now uses 0.055, the rate this form was trained at (26.0 and 29.4 confident made-up answers). 0.11 stays a one-key follow-up.
- Changed: its pass lines. Lines on every seed fail a sound design too often. My simulation: its lines A1-A4 are all met only 46 to 76 times in 100 by a sound design (13 to 19 if luck is 1.5 times bigger). Mean-only lines: 88 to 99 (71 to 85).
- Dropped: the claim that 256 + sink beats 512 + sink by 9.9 with an Engram. The base of that comparison is the lowest of the 15 seed-1 Engram runs at 512 + sink (47.0; their mean is 55.8). Against the mean the gain is 3.1, which is luck. With this design's Engram, 256 is a choice by the 500M's ratio.
- Changed: the repair arm is no longer trained straight away. The 500M skeptic is right that a scoring pass must come first, and my own check today supports that: the existing numbers cannot tell 'the kind of text in front decides' from 'the wording decides' (people only ever shown value-first still rise from 37.5 to 80.0 with a name-first sentence in front).
- Changed: its rule for carrying the Engram rate to the 500M (see for_500m).

2. designer-consistent-first (the same model at rate 0.055; all three seeds trained with the facts inside ordinary text). KEPT IN PART.
- Kept: the model, as it is. It is the better-supported setting, its seed 2 and 3 plan files already exist, and its fallback (the three trainings with no code change) is now the main test.
- Kept: its reading rules (judge on confident made-up answers, the note floors and loss from few seeds; facts and far-back only from three or more) and its honest recount that the stored-facts finding holds for book, partly for year, and not for town and job.
- Dropped: training all three seeds on the repaired text only. That would leave the model with no result on the known test bed, and its marks for made-up answers and far-back were set from runs on the old layout.
- Dropped: its gate 1 (every way of asking within 6 points on average and none above 25, in all three pairs of seeds). It cannot be met even if the diagnosed cause is fully removed: after the shared part is taken out, a book or year way of asking still moves about 16 points per run. My recount of the 9 pairs gives 6.6-25.1 and 26-82, so no existing pair meets it either. And its reading of a miss ('spend no more runs on this route') would have thrown away a repair that worked.
- Dropped: its level-free reading. Agreement between seeds must come with a floor on the level, or a collapse of recall would count as a cure.

3. Candidate C, the suggestion made in chat (Engram 9.5% at rate 0.11 read in every loop, 2 key/value sets, 256 + sink). DROPPED. It was a quick suggestion and it does not hold up.
- Its 'closest seed pair' is not steadiness. For the 2 key/value sets pair, 25.5% of the 7,200 answers about people seen 166 times changed between the seeds; one book wording fell 42 points and one year wording rose 47, and they cancel in the average. The closest of 5 Engram pairs lands that close about 1 time in 3 by luck.
- Its far-back lead came from the top of a table of single runs: 65.0 on seed 1 is the best of all 38; seed 2 gave 56.5.
- A read in every loop leaned worse than one read on the proven ability in both matched pairs (+1.8 and +5.9 confident made-up answers).
- A 9.5% share leaned worse than 6.9% (bigger shares: +0.9 to +3.5 in 6 of 6), and the 500M plan uses 7.0%.
- 2 key/value sets for 6 heads is 3 heads per set, which cannot be built with the 500M's 20 heads.
- It copies a wrong note more (14.6 and 25.1 against about 11), and its four settings have never been trained together.
- One thing survives as a later one-change test, not as a reason to build it: in the luck skeptic's fit, 2 key/value sets go with about 5 fewer confident made-up answers than rate and share explain. That rests on 2 runs and was found after the fact. If it is followed up, test fewer sets in a form the 500M can build (4 or 5 heads per set), on two or more seeds.

THE SKEPTICS' REQUIRED CHANGES
Taken: Engram rate 0.055; marks on the mean of the three seeds, with the worst seed and the spread shown; the 9.9 far-back claim dropped; the repair read by the shared part of the swing and called 'a steadier facts average', never 'two trainings answer alike'; a floor on the level in the repair's marks; the repair trained on the same seeds as the unrepaired runs, with seeds 4 and 5 before a cure is called; the scoring-only check before any repair training; the same model without an Engram on the repaired text; the Engram-off scoring (left to the owner, whose rule is 'only when asked'); the 500M's Engram rate tested both ways; the sink marked as untested for the 500M's first two text-length phases; a LoopPack pair at a low main rate before the 500M.
Not taken as written, and why:
- The luck skeptic wanted the 26 Nov seed-1 run reused as seed 1. I train seed 1 again: the code changed on 27 Nov, code edits have moved single runs before, and the old run shown beside the new one answers a question nobody has measured at 50M (does the same seed give the same model twice). The old run is kept, not thrown away.
- The 500M skeptic wanted the runs without an Engram on the repaired text with no condition attached. I attach one: they are trained only if the repair runs were trained, since otherwise they have nothing to be compared with.
- The luck skeptic wanted the repair graded on the shared move of the book and year ways of asking. It is reported, but the graded mark stays the spread of facts seen 166 times: in my simulation the shared-move mark tells luck from a cure no better (three seeds within 12: 22 times in 100 by luck, 66 if cured) than the plain spread (within 8: 22 by luck, 79 if cured).

## If it fails

A missed mark gets a diagnosis and a repair-and-retest first. A part is dropped only if it is then shown to be of no use.

IF THE THREE TRAININGS MISS A MARK
1. Confident made-up answers, mean above 31.0. The Engram's proven gain did not show in this form (one read, 256 + sink, rate 0.055).
- Diagnose first: train the same model without the Engram on seeds 2 and 3 (run_D.json with the seed changed; two runs), because today only seed 1 has that partner (34.6). If the model is at least 3.8 below them on the mean, the gain is there and the line was unlucky.
- Repair: one key, engram_lr 10 (table rate 0.11, the rate of the two-seed proof), on the same three seeds. If the mean is then at most 31.0, the design stands with that rate.
- Only if both fail: the Engram does not earn its 6.9% in this form, and it goes back to being an open test for the 500M (the plan's test 4), not a settled part.
2. Far-back average, mean below 48.0. The far-back gain of the sink at look back 256 did not repeat on new seeds.
- Diagnose: read far-back 100 and 400 apart, and train the same model without the Engram on seeds 2 and 3 (the same two runs as above). If those reach 48 and the Engram runs do not, the one-read Engram lowers far-back on other seeds; if neither does, the sink's gain was seed-1 luck.
- Consequence for the 500M: the sink stays undecided until the plan's own test. Nothing else in the design depends on it.
3. A number swings more than its line (confident made-up answers beyond 7, loss beyond 0.0020, far-back beyond 26). Train seeds 4 and 5 (the s2 plan with the seed changed) before relying on that number. With five seeds the spread is known about twice as well.
4. The facts mean is below 25, or 'right note made a right answer wrong' is above 5.0 on a seed. Flags only. Report them; the first means the Engram's facts gain is not there in this form, the second that this model is worse than every scored run on the owner's rule.
5. A run is broken (size count, loss above 0.7270, sightings outside 160-172, a crash). Repair the cause and train that seed again. After a crash or a freeze, ask the owner before starting again.

IF THE SCORING CHECK DOES NOT MEET ITS MARK
Then the kind of text in front is not shown to be the cause, and the practice-text repair is not trained. The next smallest step is one run, not three: train one seed of the model while saving its weights at 85, 90, 95 and 100% of the run (2 lines in nls_lab.py, in the block that already runs every 5%), and score all four. If the set of ways of asking that work still changes between 90% and 100%, the end of training is part of the cause, and two existing-practice repairs are worth a pair of runs each: an average of the last tenth of the weights (about 12 lines) and stopping the experts' balance bias for the last tenth (1 line, loopslot5.py line 698, as DeepSeek-V3 does). If the set is already fixed at 85%, they cannot help, and I would stop looking for a model-side cure at 50M.

IF THE REPAIR RUNS MISS THEIR MARKS
- R1 missed: the change did not take effect. Check the code; do not read anything else from those runs.
- R2 missed (facts fell by more than 12): the layout lowered recall at the start of a text. It is then not a cure, whatever the spread looks like.
- R3 missed (more than 12 between three seeds, or more than 10 between five): the shared swing is still there. Keep the test bed as it is, and go to the weights-at-85-to-100% run above.

IF NO CURE IS FOUND
Then the plain statement to work with is: at 50M, facts asked in new words are a lottery that no setting controls. In practice:
- Choose between designs on the mean of four or more seeds. A gap in the facts average counts from about 10 points with four seeds each, and from about 20 with one seed each.
- Rank on the numbers that hold from few seeds: confident made-up answers and loss; right with the right note and never-seen people right with the note for large gaps only.
- Carry no choice to the 500M that rests on a facts score from one or two runs.
- The model of this design still stands on what it was picked for: the made-up gain on every seed, and the 500M's own ratios.

## For the 500M

The 500M plan: D:/Code_secondary/llm-demo/research/492m/LOOPED_4P11_DESIGN.md (22 layers x 1,280, 20 heads, 10 key/value sets, Engram 7.0%, 16 experts with 4 used, look back 1,024 of 4,096). This design uses the same ratios, so nothing in the plan's shape has to change. What follows is what the 50M evidence supports, how each setting must be written, and what it does not support.

WHAT CARRIES, AND HOW TO WRITE IT
1. Engram: keep it. 65,521 rows (7.0%), in front of layer 2, read once, no weight decay on the table. 'Before layer 2, once' is one of the plan's own test-4 options; the 50M data calls once against every loop a tie, and once leaned better on the proven gain.
2. Engram rate: write it in the plan as an explicit number for each run, and compare two values in the full-size test run: 5 x the main rate (about 0.01 at a main rate of 0.002) and 0.055.
   A correction. Earlier advice (the committee report, workflow 2, and the audit in this workflow) said to write it as a fixed number of 0.055 or more, because 5 x the 500M's main rate lands near the 0.011 that did worst here. That was too firm. The 500M makes 76,300 updates against 8,000 here. The table's total movement is about rate x updates: 0.055 to 0.11 here is 440 to 880; 5 x the main rate at the 500M is about 763, inside that range, and it is the Engram paper's own recipe (Adam, rate scaled 5 x, no weight decay; arXiv 2601.07372, read today). The number 0.055 at the 500M is about 4,200, five times more than anything ever run. The one bad run here (0.011) had a total of 88. Neither rule has been tested past 8,000 updates, so the test run has to decide.
3. Look back: a quarter of the text (1,024 of 4,096) in the local layers, with the last block of every loop and the last layer seeing the whole text. Chosen by ratio and memory (97 MB against 231 MB on the phone at 4,096 pieces), with a small real loss gain; not a measured ability gain.
4. Sink: keep it in the plan's test, not as settled. It rests on one seed at a quarter look back (the three trainings add two). No run ever had a sink with whole-text layers only, which is what the 500M's first 25B pieces are; from 25B to 50B the look back is half the text, the ratio where the sink lowered far-back here on both seeds without an Engram. Only the 50-78B phase matches the one helpful pair. The test run must score far-back with and without the sink.
5. Far-back distances: restate them as shares of the look back. 100 and 400 here are 0.39 and 1.56 look backs, so 400 and 1,600 pieces at the 500M. Add a question asked in other words than the planted sentence, and a distance beyond 1,600; here 900 back was at guessing in all 38 runs.
6. Experts: 16 with 4 used, as planned. That is the owner's choice and a cost choice (34.6% of the plain model's training maths). The 50M tests show no ability gain or loss from experts beyond luck; dense was better on loss only. The plain pico-style 50M run tested here was dense, so these tests say nothing about experts in that design.
7. Key/value sets: 10 for 20 heads (2 heads per set), as planned.
8. Rate shape: end at 0, as all 38 practice runs did. The plan's 'cosine to 10% of the peak' (line 89) has never been tested, and it leaves the weights still moving when they are saved. If 10% is kept for other reasons, add an average of the last weights.
9. Main rate: add about 0.006 to the planned sweep of 0.0015 / 0.002 / 0.003. Every LoopPack 50M result is at 0.011 at width 384; the committee's width rule puts the same step at about 0.006 for width 1,280 (reasoning, not tested, and the 500M's batch is 32 times bigger).

WHAT DOES NOT CARRY
- The sizes of the effects. Everything here was measured at 5.4 pieces per weight, 8,000 updates and a main rate of 0.011; the 500M has 160 pieces per weight, 76,300 updates and a main rate several times lower.
- 'The smallest Engram share is best.' That is a 50M finding. The Engram paper found its best split with 20-25% of the not-always-used weights (experts plus table) in the table, with far more training; at the 500M the table is about 12% of those weights.
- The made-up-answers gain cannot be checked at the 500M at all: its text has no made-up people. A 120M run with made-up people is the last place to measure it, and the Engram costs 69.7 MB of the 397 MB file for a gain that at 50M means 'fewer confident wrong guesses', not 'knows what it does not know'.
- Any facts result. The facts swing at 50M sits where the practice text gives the model no guidance. If the repair route works, the rule for later practice runs (120M) is to write the made-up facts inside ordinary text. The 500M's real text already has facts inside running text, but its mix still keeps documents by kind (web 39.5%, code 11.9%, maths 9.5%, questions and answers 4.9%), so a softer form of the same switch could form there. Unknown either way.
- Steadiness. The 500M is one run. No seed test is possible there.

TWO CHEAP CHECKS BEFORE THE 500M (existing settings, not part of this test)
- One pair of this model at a main rate of 0.002 to 0.003, seeds 1 and 2. No LoopPack run exists at the 500M's kind of rate, and it would show whether the plain pico-style run's lead on rare facts (19.3 against at most 14.8) and loss (0.7024 against at best 0.7166) is a main-rate effect.
- The Engram rate both ways in that pair (5 x that main rate, and 0.055).

## Not solved

1. The seed swing itself. No part of any model reduces it, and this design does not either. On facts seen 166 times one run sits 8.3 points from its design's average; between two trainings of one design 20-36% of the answers about the best-known people change. This is the main requirement and it is open.

2. The lottery of each way of asking. Even if the practice-text repair removes the shared part of the swing, a book or year way of asking still moves about 16 points per run on its own. Which ways of asking work will still differ between two trainings by tens of points. Nothing on the table is aimed at it.

3. The cause of the swing is narrowed, not found. Known: every run stores the facts, ordinary text in front switches recall off in every run, and a training-style sentence about the person switches it on. Not known: whether the kind of text in front decides (curable in the practice text) or the wording does (no cure known). Also not known: whether the pattern of working wordings is fixed early or late in a run, because no weights are saved before the end.

4. Even the same seed may not give the same model twice. The speed audit found that two fresh runs of one forward and backward pass do not always give the same last bits (cause not found; D:/Code_secondary/llm-demo/research/492m/test50m/audit/fixes.md lines 1121-1126), and six runs logged with identical settings and seed on 17 Nov ended at different losses (0.9211 to 0.9251; a small model, 1,400 rounds). For the 50M model the size of this is unmeasured until seed 1 is trained again in this test.

5. 'A right note made a right answer wrong' is 0.6-4.6 per 100 in all 38 runs, and the Engram runs lean higher (2.6 against 1.9). The owner's rule asks for 0. No candidate brings it down.

6. Using a note. Never-seen people are right with a note in only 10-23 of 100 questions in every expert model, and the 256 + sink family sits at 12-14. The only thing that raised it (notes in the training text) was a test shortcut that also made the model copy a wrong note 47% of the time. A real cure would need notes in forms the test never shows, and a decision by the owner on how the model should treat a note that may be wrong.

7. Rare facts and loss stay behind the plain pico-style 50M (19.3 against at most 14.8; 0.7024 against at best 0.7166; one seed, about eight settings different). Which of those settings gives the lead is untested.

8. What the made-up number means. It counts confident wrong guesses at the very start of a text. The same share shows on wrong answers about known people, so it does not show the model knows what it does not know. Where the gain comes from is unmeasured: the Engram-off scoring has never been run.

9. Far-back beyond the look back. 900 back is at guessing in every run; the test only asks in the planted sentence's own words and scores the first piece of the name. Whether read-once avoids the extra far-back swing of Engram runs (11.5 against 3.9 per run at 400 back) stays open: three seeds can clear it but not prove it.

10. Scale. Every LoopPack number is from main rate 0.011 and 8,000 updates. For the 500M the main rate, the rule for the Engram rate, the Engram share, the sink in the first two text-length phases and the rate's ending are all untested, and the made-up-people tests cannot be run there.

11. The luck sizes come from 9 seed pairs and could be 0.7 to 1.8 times off. The test's own weak spots remain too: 16 ways of asking carry the facts number, the third wording is close to a training phrase, a decade or one title word is enough to win a year or book question, and settings have been picked on the same 3,200 people throughout.

12. Experts. The owner keeps them and the cost case is clear, but no 50M run shows an ability gain from them, and no run measured them in the plain pico-style design.

## Code

THE MODEL AND THE THREE TRAININGS: no code change. Every setting exists and has been trained.

THE FOLLOW-UP needs two small pieces of code. Neither is part of the model. I wrote both by reading the code and could not run them (this job is read-only), so each comes with a check that must pass before its results are used.

1. THE ONE TRAINING-SIDE CHANGE: the practice facts written inside ordinary text. 22 lines in two files (14 + 4 + a 4-line check), behind a new plan key 'facts_inline'. With the key absent nothing changes. It adds no weights and changes no test.

(a) D:/Code_secondary/llm-demo/research/nls/facts.py, class FactSource: a new method right after next() (lines 174-188), before the '# ---- scoring ----' line (190). 14 lines:

    def sprinkle(self, chunk, per_row):
        # facts_inline: whole fact documents written into rows of ordinary text (per_row a row on average), each at a
        # random place in its own equal slice of the row, instead of rows made of fact documents only
        for r in range(chunk.shape[0]):
            n = int(per_row) + int(self.rng.random() < per_row % 1)
            width = chunk.shape[1] // max(n, 1)
            for k in range(n):
                if self.cursor == len(self.docs):
                    self._deal()
                i, attrs, t, _ = self.docs[self.cursor]
                self.cursor += 1
                at = k * width + int(self.rng.integers(0, width - len(t) + 1))
                chunk[r, at:at + len(t)] = torch.from_numpy(t)
                self.seen[i, attrs] += 1

(b) D:/Code_secondary/llm-demo/research/nls/nls_lab.py, batch_now() (lines 126-134). The loop header on line 128 changes, and 3 lines are added in front of line 129:

        for src_name, (src, share) in sources.items():
            if src_name == 'facts' and cfg.get('facts_inline'):   # fact documents inside ordinary rows, not rows of their own
                src.sprinkle(chunk, cfg['facts_inline'])
                continue

(c) The check, in facts.py's own CPU check (python -P research/nls/facts.py check), after line 333. 4 lines:

    c = torch.zeros(8, 1025, dtype=torch.long)
    had = int(src.seen.sum())
    src.sprinkle(c, 2.07)
    assert ((c > 0).sum(1) > 20).all() and int(src.seen.sum()) > had, 'sprinkle: every row holds whole fact documents'

What it does. Today about 3.2 of the 32 rows of an update are replaced by rows made of fact documents only (nls_lab.py lines 129-132). With the key on, no row is replaced: every row of ordinary text gets 2 documents (3 in about 7 rows of 100) written over a random stretch of it. The people, facts and training sentences are the same, dealt the same way.

Why 2.07. One pass over the facts is about 318,750 documents (6,000 people x 25.5 repeats on average x 2.083 documents per repeat; facts.py lines 125-136). Today's runs log 166.43 sightings for the most-shown facts on seed 1 and 165.88 on seed 2 (runs.jsonl), which is about 530,500 whole documents in 8,000 updates, or 2.07 per row at 32 rows. A document is about 47 word pieces, so fact text stays about 10% of all pieces. Each run confirms it: the log line 'exposures level 100' must read 160-172.

Checked by reading: the row table is 32 x 1,025 whole numbers in the processor's memory when the documents are written (lab.py line 133; nls_lab.py line 127), the documents are 64-bit arrays (facts.py line 171), each lands wholly inside its own slice (512 or 341 pieces wide, far longer than a document), and the scoring loader ignores plan keys it does not know (evals.py lines 47-49).

2. THE SCORING-ONLY CHECK: no training, a new file of 36 lines, no existing file touched. D:/Code_secondary/llm-demo/research/492m/test50m/evals2_lead.py. Diagnosis only, never for ranking. For the 450 people seen 166 times it asks the 16 ways of asking (4 kinds x 4 new wordings) twice: bare, as the facts test does, and with one whole training-style document about ANOTHER well-known person in front, so that the question sits where a new fact document would start inside a training fact row.

    import json
    import sys
    from pathlib import Path
    import numpy as np
    import torch
    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    import evals2 as e2  # noqa: E402

    def main(names):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(e2.ROOT / 'data' / 'pieces' / 'bpe4096' / 'tokenizer.json'))
        encode = lambda texts: [np.array(e.ids, dtype=np.int32) for e in tok.encode_batch(texts)]
        f = e2.fx.Facts(6000, 1000)
        everyone = e2.people(f)
        cands = e2.candidates(f, everyone)                    # the facts test's own 16 answers
        who = [i for i in everyone if f.level[i] == 100]      # the 450 people seen 166 times
        other = {i: who[(k + 1) % len(who)] for k, i in enumerate(who)}
        asks = [(i, a, e2.NEW[a][w].format(n=f.full(i))) for i in who for a in e2.fx.ATTRS for w in range(4)]
        rng = np.random.default_rng(0)
        doc = [' ' + f.sentence(other[i], a, rng, False) + f' (Filed under {f.rare[0]}, {f.rare[1]}.)\n\n' for i, a, _ in asks]
        for name in names:
            m, _ = e2.evals.load(name)
            row = {'name': name}
            for label, lead in (('bare', [''] * len(asks)), ('other document in front', doc)):
                plen = [len(p) for p in encode([l + ' ' + q for l, (_, _, q) in zip(lead, asks)])]
                seqs = encode([l + ' ' + q + ' ' + c for l, (i, a, q) in zip(lead, asks) for c in cands[(i, a)]])
                sc = e2.value_scores(m, seqs, [n for n in plen for _ in range(16)]).reshape(len(asks), 16)
                right = (sc.argmax(1) == 0).reshape(len(who), 4, 4).mean(0)   # kind x wording
                row[label] = {a: [round(float(x), 4) for x in right[k]] for k, a in enumerate(e2.fx.ATTRS)}
            print(json.dumps(row), flush=True)
            with (HERE / 'evals2_lead.jsonl').open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(row) + '\n')
            del m
            torch.cuda.empty_cache()

    if __name__ == '__main__':
        main(sys.argv[1:])

Its built-in check: the 'bare' rows must reproduce numbers that already exist. For the run t50_sink_engram_once they must read, in percent, town 19 16 24 21, year 68 29 82 69, job 8 10 12 13, book 20 66 98 90 (my count from questions.json; the row averages are the 'by kind' numbers at level 100 in evals2.jsonl: 19.9, 61.8, 10.6, 68.5). If they do not, the script is wrong and its other rows are not used. Run it with the same GPU memory cap as work/scratch/evals2_capped.py. About 3 minutes a model.

NOT INCLUDED, ON PURPOSE. Three more code ideas from the consistency investigator have no measurement behind them: an average of the last tenth of the weights (about 12 lines), stopping the experts' balance bias in the last tenth (1 line, loopslot5.py line 698), and saving the weights at 85 / 90 / 95% of a run (2 lines). They are the next thing to try if the practice-text route fails (see if_it_fails).

## Plan change

```json
{"folder":"D:/Code_secondary/llm-demo/research/492m/test50m/","base_plan":"run_sink_engram_once.json","three_trainings_no_code_change":[{"order":1,"seed":2,"plan_file":"run_sink_engram_once_s2.json","status":"exists, use as it is"},{"order":2,"seed":3,"plan_file":"run_sink_engram_once_s3.json","status":"exists, use as it is"},{"order":3,"seed":1,"plan_file":"run_sink_engram_once_s1.json","status":"new: the base plan with this change","set":{"name":"t50_sink_engram_once_s1","config":{"save":"t50_sink_engram_once_s1","seed":1,"engram_lr":5}}}],"follow_up_repair_runs_need_the_code_change":{"for_N_in":[1,2,3],"plan_file":"run_sink_engram_once_inline_sN.json","base":"run_sink_engram_once.json","set":{"name":"t50_sink_engram_once_inline_sN","config":{"save":"t50_sink_engram_once_inline_sN","seed":"N","engram_lr":5,"facts_inline":2.07}}},"follow_up_partner_without_an_Engram":{"for_N_in":[1,2],"plan_file":"run_D_inline_sN.json","base":"run_D.json","set":{"name":"t50_D_inline_sN","config":{"save":"t50_D_inline_sN","seed":"N","facts_inline":2.07}}},"keys_that_must_stay_absent":["args.engram_loops","args.engram_readers","args.exact_share","engram_decay","mix.notes"],"one_key_follow_up_not_in_the_design":{"engram_lr":10}}
```

## Evidence summaries

### Gains auditor

I checked every part tested in the 38 scored models. Only one gain on an ability that matters most is proven beyond luck: the Engram gives fewer confident made-up answers.
- It is lower in 6 of 6 clean same-seed comparisons, and all 20 Engram runs at 512 + sink are below their control on both seeds.
- The pair means are 35.2 without and 26.5 with.
- A higher Engram rate likely adds a little to it: 6 of 6 matched comparisons, -1.5 to -5.4.
- A bigger share likely takes a little away: 6 of 6, +0.9 to +3.5.
- So the 500M's 7.0% share is right, but the rate must be written as a number of 0.055 or more. 5 x the 500M's main rate gives about 0.01, near the one Engram run (0.011, no decay) that was no better than no Engram on made-up answers.

Likely, but not proven:
- **Engram facts gain.** 5 of 6 matched comparisons are up and the group means are 35.6 against 20.6, but the one full two-seed test was +26.2 / -9.5 and the size is unknown. This narrows, not reverses, 'not beyond luck'. The gain sits in book questions and the 'X, birthplace:' style wordings.
- **Sink at look back 256.** Far-back +17.8, 8 of 8 cells, one seed.
- **256 + sink over 512 + sink.** Far-back +20.1 without an Engram and +9.9 with one, both seed 1.
- **Plain pico-style design over LoopPack on rare facts and loss.** Rare facts 19.3 against at most 14.8, loss 0.7024 against at least 0.7166. Pico is likely worse on made-up answers (33.6 against 29.0), one seed, with eight settings differing.

Hurts:
- **Notes in the training text.** It is a confirmed test shortcut (notes.py line 30 against evals2.py line 64) and it copies a wrong note 47% of the time.
- **Sink at 512 without an Engram.** Far-back -3.1 / -10.1.

Luck: Engram share, read once / loops 1-2 / every loop, loop-matched readers, 2 vs 3 key/value sets, exact copies, look back alone, and experts vs dense on every ability that matters (dense wins only on loss).

Untested: global layers (always [6,12,18,24,25]), Engram weight decay on its own, LoopPack at the 500M's pico-like main rate (0.0015-0.003), and 4-5 heads per key/value set.

Things the evidence contradicts:
- The Engram's far-back gain appeared only at 512 + sink, where the sink had made far-back the weakest of all designs. At whole text and 256 + sink it was +7.0 / -2.9 and 0.0 / -3.9.
- The Engram likely makes far-back 400 swing more between seeds: per-run luck 11.5 against 3.9.
- No run brings 'a right note made a right answer wrong' to 0. All 38 are 0.6-4.6 per 100.
- No part shown here reduces the facts seed swing.
- Experts showed no ability gain at 50M, and the pico-style 50M tested here was dense (results_pico_512_tweaks.md line 13), so 'pico has experts' is not reflected in these tests.

Files used: D:/Code_secondary/llm-demo/research/492m/test50m/analysis/pack/models.json, seed_pairs.md and questions.json; D:/Code_secondary/llm-demo/research/492m/test50m/evals2.py; D:/Code_secondary/llm-demo/research/nls/mech/notes.py; D:/Code_secondary/llm-demo/research/nls/facts.py; D:/Code_secondary/llm-demo/research/arch.py; D:/Code_secondary/llm-demo/research/492m/LOOPED_4P11_DESIGN.md; D:/Code_secondary/llm-demo/research/492m/test50m/run_*.json.

### Consistency investigator

Why designs swing: every run stores the same facts, but whether a bare question in new words brings a stored fact out is left open by training and lands differently each time.

The numbers: with one training-style sentence in front, people seen 166 times get the book right 98% of the time in all 37 models (spread 3), Engram or not, either seed. The same question alone: 53% (spread 29). After 100 pieces of ordinary text: 8%, in every model. The loss differs by 0.0006 between seeds while 20-36% of the answers about the best-known facts change, in every pair, including the three whose averages look steady (two of those are opposite moves cancelling).

It is not the seed as such. The same starting weights and data with the Engram rate moved from 0.095 to 0.11 changed facts from 33.2 to 45.6. Two designs on one seed are as far apart (15.4 per wording) as one design on two seeds (14.1). So one-change comparisons on one seed carry the full luck, and the 14 Engram settings tried at 512 + sink cannot be told apart on any number that matters (spread 6.6 on facts against a luck of 7.5).

Most of the swing is one see-saw: a run that answers more from memory uses the text in front less (seed gaps: facts against note 100 words earlier -0.72, against asked-in-training-words -0.80).

Most likely root, medium sure: the test bed trains on rows that are all facts or all ordinary text (nls_lab.py lines 126-134), which builds a switch between two kinds of text; the tests then ask in the undecided spot. Workflow 1 saw the two halves of this; they are one thing.

Nothing tested reduces the swing (smaller Engram rate, weight decay, loop-matched reader, 2 key/value sets). No model-side fix is proven. What I recommend, in order:
1. With the owner's yes, repair the test bed by writing fact documents inside ordinary text rows (about 14 lines, no test wording shown, not a model gain), and check with 2 seeds.
2. Decide on 4 or more seeds per design; with 1 seed each a facts gap under about 20 points is luck.
3. Cheap training-side candidates, unproven: an average of the last 10% of weights (12 lines), freezing the experts' balance bias at the end as DeepSeek-V3 does (1 line), and ending the 500M's rate at 0 as all practice runs did.
A free check comes first: score the saved pairs with one unrelated training-style sentence in front of each question.

One correction to the brief, from pooling instead of one matched pair: across all LoopPack runs with experts the Engram's facts gain is beyond luck (35.4 with, n=23, against 20.8 without, n=9; 5.5 against 2.1 working wordings), though a single Engram run can land at 24 and one no-Engram run reached 35. The pool mixes look-back settings, so it is not a controlled test. The gain is more wordings working, not more stored.

Still unknown: whether the wording pattern is fixed early or late in a run (no weights are saved before the end), whether a plain 50M model or a dense one swings as much (one seed each), whether fix 1 shrinks the swing, and whether the 500M on real text shows any of this.

Files: D:/Code_secondary/llm-demo/research/492m/test50m/analysis/pack/questions.json and models.json; D:/Code_secondary/llm-demo/research/nls/nls_lab.py; D:/Code_secondary/llm-demo/research/nls/facts.py; D:/Code_secondary/llm-demo/research/nls/mech/loopslot5.py; D:/Code_secondary/llm-demo/research/arch.py; D:/Code_secondary/llm-demo/research/nls/logs/runs.jsonl; D:/Code_secondary/llm-demo/research/492m/LOOPED_4P11_DESIGN.md. Nothing was trained or written.

### Test checker

I read evals2.py, facts.py, notes.py, nls_lab.py, the Engram in arch.py and the pack, and checked everything with node over questions.json, evals2.jsonl and the saved 16-answer scores in evals2_q/*.npz (my own small npz reader in the scratchpad). No training, no Python, no project files written.

Biggest shortcuts:
(1) The note test's sentence is a training sentence word for word for all four kinds (evals2.py line 64 = facts.TRAIN[attr][0][0]). That is the reason the notes gain does not count, and it also makes the seen-people note numbers part recall.
(2) The facts number stands on just 16 ways of asking. Every seed pair, including the two whose averages agree, has one way of asking that moves 32-69 points between seeds. Resampling the ways of asking gives 5-8 points of noise against 0.3-0.5 from resampling people.
(3) Facts can only be recalled in a stream of nothing but fact documents. With 100 pieces of book text before the question, all 38 models drop to guessing (4.6-8.3%). Training rows are all facts or all book text, so the facts test measures recall only in its own clean setting.
(4) Wording 2 is a near-copy of training for town, year and book. The 16-choice format gives about 80% for knowing only a year's decade and about 93% for knowing one word of a book title. This is why year and book carry the facts number and most of its seed swing.
(5) A document habit (a fact is never repeated inside a training document) likely holds down the note just before: never-seen people do better with the note 100 pieces earlier in 19 of 38 models, including all 12 LoopPack runs without an Engram.
(6) 'How much a right note helps' and 'seen vs never seen' are mostly the facts number again (r = -0.74 and 0.95).
(7) Far-back repeats the planted words exactly, which an n-piece table helps with; asking in other words is never tested. This is plausible as part of the Engram's far-back gain, but untested.
(8) The best one-seed settings are what the best of 16 lucky draws would look like (spread SD 7.0, no wider than one run's seed luck), as the 45.6 -> 25.2 rerun showed.

Numbers I would trust: loss per letter, and confident made-up answers read as 'confident wrong guesses'. The Engram's drop there is steady (29.0 over 25 runs against 35.2 over 12, seed swing at most 4.8, quiz noise 0.5-0.7). But the number is the same on never-seen people as on any wrong answer, so it does not show that a model knows what it does not know.

Unknown: the Engram-off check was never run (0 rows), so where the Engram's effects come from is unmeasured. Nothing beyond 512 pieces back is tested, so the 500M's look back is untested.

Scratch scripts (not project files): C:/Users/<user>/AppData/Local/Temp/claude/a2bdb1c11baea2e6/0ecefb2d-5df4-445b-8c34-94fea002f7da/scratchpad/a1.js to a6.js and npz.js.
