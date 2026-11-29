# Workflow 2 (design), 28 Nov: the chosen design and its test

5 agents: a best-of-all writer and a steady-first writer (Fable, extra effort), a luck skeptic and a size skeptic (Opus, extra effort), and a final pick (Fable, extra effort). Read only, 33 minutes, no errors. Full results: `wf2_results.json`.

## Final pick

FINAL PICK: the best-of-all writer's design, with both skeptics' changes. Both skeptics chose it independently.

The model: LoopPack as it is, look back 256 + sink + 5 whole-text layers, Engram 6.9% read once in front of layer 2 at rate 0.055, 16 experts with 4 used, 3 key/value sets, plus notes in 5% of the training rows. Size count 48,907,100 (0.015% above 48.9M). No code change: five copies of D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once.json with name, save, seed, mix and a written-out 'engram_lr': 5.0 (the default, same maths).

Why this one. Only two gains in all 38 runs are clearly bigger than luck, and both designs keep them: notes teach the model to use a note (never-seen people right with the note 53.6 against 15.6 / 23.4), and the Engram lowers confident made-up answers (36.9 to 25.8 and 33.4 to 27.2). Everything else that separates the two designs is a tie. This design breaks the ties with the 500M plan's own settings (quarter look back, 7% Engram, 2 heads per key/value set, one read as a plan option). The steady-first design rests on a closeness between two seeds that equal luck gives about 1 time in 3, and on 3 heads per key/value set, which cannot be built with 20 heads.

Tonight: 4 runs, about 3 hours (a fifth if time, about 3.7), one at a time, in this order: notes seed 1; the same design without notes seed 2; notes seed 2; notes seed 3; then without notes seed 3. Every finished step is a usable same-seed pair.

Pass rule, fixed now. Gains on every seed: never-seen people right with the note at least 35; right with the right note up by at least 9.0 on average over the partners; confident made-up answers 3-seed mean at most 30.0 with no seed above 32.0. No damage: facts at least 15, far-back at least 41, right note made it wrong at most 3.8 on every seed, with spreads at most 25 / 26 / 7 (facts / far-back / made-up). One flagged number is a pass with a flag; two, or any missed gain, is a fail. A sound design passes cleanly about 6 times in 10, with a flag about 3 in 10, and fails by luck about 1 in 12.

Corrections carried in. The first draft's 'tightest far-back group' is removed (all seed 1). Facts luck is 6.9 per run, not 8. The Engram table is 1.4 times more crowded at the 500M, not 2.6. engram_lr is at arch.py line 44. Read once is a plan option, not the plan's choice. Notes are synthetic copy practice, an upper bound for real text. And two of the luck skeptic's floors were resized after my recount: 'made-up at most 30 on every seed' would fail a sound design 8-43% of the time, not 2%.

What it will not do: it will not make facts steadier (they move about 7 points per run in every design, the control included), and it will copy a wrong note about half the time. That second point is a behaviour choice for the owner: tonight's notes runs are a 50M measurement only, and the fallback without notes is runs 2 and 5.

For the 500M: write the Engram rate as 0.055 (engram_lr = 0.055 / base rate), add about 0.006 to the base rate sweep, restate the far-back distances as 400 and 1,600 pieces. If the test passes, settle the Engram as 'before layer 2, read once' and keep the sink. Notes go in only after the owner's yes and a 120M check.

Nothing here is new (about 1 out of 10); every part is existing practice and the packing is the owner's own.

Files: D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once.json (base plan), D:/Code_secondary/llm-demo/research/nls/mech/notes.py, D:/Code_secondary/llm-demo/work/scratch/run_queue.sh, D:/Code_secondary/llm-demo/research/492m/test50m/analysis/pack/models.json, D:/Code_secondary/llm-demo/research/492m/LOOPED_4P11_DESIGN.md.

## The design

**Look back 256 + sink, Engram 6.9% read once, 16 experts with 4 used, and notes in 5% of the training text, on seeds 1, 2, 3, with same-seed partner runs without notes (the best-of-all writer's design with both skeptics' changes)**

Base plan: D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once.json. This is the plan of the existing run t50_sink_engram_once (seed 1, trained 26 Nov): LoopPack, 26 layers x 384 wide, 16 experts with 4 used at 67 wide, 3 key/value sets, look back 256 + sink + 5 whole-text layers, Engram 5,791 rows (6.9%) read once in front of layer 2 at rate 0.055. Both skeptics picked this design over the steady-first one. Nothing of the steady-first model is merged in (its 2 key/value sets, 9.5% Engram and look back 512 cannot or will not be built at the 500M); what is taken from it is its test structure: same-seed partners without notes and a fallback without notes.

Size count: 48,907,100 for every run, the figure D:/Code_secondary/llm-demo/work/scratch/tools/check_plans_cpu.py line 7 expects for this base plan. That is 220 above the 48,906,880 of the design without Engram and sink, and 0.015% above 48.9M: far inside 'a little bit'. Of it the Engram is 3,360,512 (6.9%) and the sink 156 (6 heads x 26 layers). Notes change the training text, not the model, so the design runs and the partner runs have the same count. Stored file about 37.4 MB (committee design.md, 6.9% row). Each run: about 37 minutes of training plus about 7 of scoring, 4.15 GB (the base run: 36.6 minutes, 4.15 GB). Four runs are about 3.0 hours; with the fifth about 3.7 hours (last night's six took about 4.5).

Code change: None. Every setting exists and has been trained before.
- Notes: D:/Code_secondary/llm-demo/research/nls/mech/notes.py exists (48 lines, with the empty evaluate() on line 47 that the harness needs before saving). D:/Code_secondary/llm-demo/research/nls/nls_lab.py lines 113-119 load any mix name from research/nls/mech/<name>.py. It was trained and scored once (run t50_sink512_engram_share98_lr10_notes).
- Read once: no engram_loops key in args means one read in loop 1 (D:/Code_secondary/llm-demo/research/nls/mech/loopslot5.py line 436).
- Engram rate: 'engram_lr': 5.0 is the default of arch.Cfg (D:/Code_secondary/llm-demo/research/arch.py line 44); base.py line 196 multiplies it by the main rate 0.011, giving 0.055. Writing it out changes nothing in the maths.
- Seeds: the seed feeds torch.manual_seed, the fact source, the notes source, the mix draw (1000 + seed) and the text windows (2024 + seed): nls_lab.py lines 84-85 and 113-122.
- Runner: the existing D:/Code_secondary/llm-demo/work/scratch/run_queue.sh (last night's) does the CPU check, trains, scores with the old and new tests and stops at the first failure. No change to it.

### Parts

| Part | Why | Evidence | Carries to the 500M |
|---|---|---|---|
| Notes in 5% of the training rows ('mix': {'facts': 0.1, 'notes': 0.05}; research/nls/mech/notes.py) | The only measured fix for the one ability every other model lacks: using an answer that sits in the text in front. It costs no weights. Kept at 5%, the only dose ever tested. | One run, seed 1 (t50_sink512_engram_share98_lr10_notes) against the same design without notes on seeds 1 / 2 (t50_sink512_engram_share98_lr10, _s2). Never-seen people right with the note: 53.6 against 15.6 / 23.4 (luck 3.2 per run; all 37 other runs are 10.4-31.8). My recount from questions.json: it holds in all 4 question kinds (54.0 / 56.5 / 54.0 / 50.0, against at most 46.5 / 16.5 / 19.0 / 16.0 on either seed without notes). Right with the right note: 80.0 against 58.6 / 63.1 (luck 4.5). Right note made a right answer wrong: 1.4 against 1.9 / 3.1 (within luck). Confident made-up answers 24.0 against 25.8 / 27.2: within luck, so NOT counted as a reason. Costs in the same run: copies a wrong note 47.0 against 10.1 / 9.3 (far past luck); facts 29.1 against 45.6 / 25.2 and far-back 400 27.2 against 35.5 / 42.5 (both within luck); loss 0.7258 against 0.7226 / 0.7240. What was run is synthetic copy practice: a made-up fact, 0-6 other sentences, the same fact again in other training words. It is related to search-native pretraining (arXiv 2611.26809, papers.md) but is not that method: the loss is not masked on the note (nls_lab.py lines 124-131), nothing is retrieved, and about a quarter of the training notes use the quiz's own note sentence (notes.py line 30 takes facts.TRAIN[attr][0], whose first form equals evals2.py line 64). Existing practice (Toolformer 2023 family). | As an idea, likely; as measured, no. It is data and costs no size, and the paper reports the same gain and the same catch (follows wrong evidence more, slightly worse without evidence) on 360M-3.3B models. But the 50M gain repairs a gap of this test bed (no training row ever shows the answer in front), so it is an upper bound for real text. The 500M text has no made-up people, so it needs its own notes source: real text with evidence, with the loss masked on the evidence as in the paper. The dose has no carry rule yet: 5% of pieces is 4.0B pieces at the 500M, 0.27 pieces per weight is 134M, the same count is 13.1M. The 120M check has to separate these. Nothing goes into the 500M text without the owner's yes on behaviour. |
| The Engram: 5,791 rows (6.9% of the size count), read once in front of layer 2, table rate 0.055 as an absolute number, no weight decay | Kept for confident made-up answers, the one Engram gain that held on both seeds of last night's control. 6.9% because no bigger share helped anything and it matches the 500M plan's proportion. Read once because once against every loop is a tie and once is the simpler form. | Same design with and without an Engram (512 + sink): confident made-up answers 36.9 to 25.8 on seed 1 and 33.4 to 27.2 on seed 2 (luck 2.1 per run; extra_runs.md). In the form used here (read once): 34.6 to 26.0 at 256 + sink, seed 1 (t50_D_local_sink to t50_sink_engram_once), and 33.4 to 29.4 at whole text, seed 2. My recount from models.json: all 20 LoopPack runs with an Engram at rate 0.055 or more have 24.0-31.9, all 11 expert runs without one have 32.8-41.4. Facts are NOT a reason: last night's control showed the Engram's facts gain is not beyond luck (+26.2 on seed 1, -9.5 on seed 2). Once against every loop, 2 same-seed pairs: made-up -5.9 and -1.8, far-back +3.9 and +9.9, facts -8.6 and -2.4; only the -5.9 passes luck, so it is a tie. Share: steps between 6.9% and 13.7% move facts by -13.3 to +18.1 with no order (wf1_summary.md line 44). Rate: 0.055 and 0.11 are not separable on two-seed means (26.6 against 26.5 and 29.0). Existing practice (DeepSeek's Engram, arXiv 2601.07372). | Likely in direction. The proportions match the plan: Engram as a share of unused experts + Engram is 3.36M of 27.4M = 12.3% here and 34.9M of 286M = 12.2% there; possible piece pairs per row are 2,897 here and 4,097 there (1.4 times more crowded there). 'In front of layer 2, once' is one of the plan's own test options (LOOPED_4P11_DESIGN.md line 130), not yet its choice, and one read does not depend on the late switch-on of loops 2-4. What does NOT carry as written is the rate: base.py line 196 multiplies engram_lr by the main rate, so the default would give 5 x 0.002 = 0.01 at the 500M, the range where the same-seed test was worse (rate 0.011: made-up 35.0 and facts 29.2, against 29.6 and 44.2 at 0.055; t50_sink512_engram_lr1 against t50_sink512_engram_loops). Rule: engram_lr = 0.055 / main rate, swept. 'No bigger share helps' and 'no decay on the tables' are 50M findings (8,000 updates here, 76,294 there; DeepSeek's best share of 20-25% was measured at 2e20-6e20 training FLOPs, committee literature.md). |
| Look back 256 in the local layers, with the sink and 5 whole-text layers (layers 6, 12, 18, 24, 25) | 256 of 1,024 is the 500M's own quarter, and it is the only setting here where the far-back 400 question has to go through the whole-text layers (400 is more than 256), the path the 500M needs in long texts. The sink's one clean far-back gain was measured at 256. | Sink at 256, seed 1: far-back 43.0 to 60.8 (+17.8; +20.3 at 100 back, +15.2 at 400; t50_C_local to t50_D_local_sink). At 512 the sink alone gave no far-back gain on either seed (43.8 to 40.7; 51.8 to 41.7). With the Engram on, 256 against 512 is a tie: 56.9 against 47.0 on the same seed, a gap of 9.9 against a comparison luck of about 11. Far-back 400 with 256 + sink: 43.7, 49.4, 43.7; without the sink at 256: 28.4 / 32.0. Limit, said plainly: all three 256 + sink runs are seed 1, so they say nothing about how far another seed moves. Tonight's seeds 2 and 3 are the first. Existing practice (sink: StreamingLLM, arXiv 2309.17453; local plus a few whole-text layers: Gemma 3, arXiv 2503.19786; both as cited in wf1_summary.md). | Likely. The plan says the test runs should use 256, the same quarter as its 1,024 of 4,096 (LOOPED_4P11_DESIGN.md line 132). That proportion holds in the 500M's 50B-78B phase and in 4,096-piece use; in the first 25B pieces its local layers see the whole text and in the next 25B half of it (plan line 61), so the sink matters mainly later. Far-back distances carry as multiples of the look back: 100 and 400 here are 0.39 and 1.56 times, so 400 and 1,600 pieces there. The sink costs 156 weights here and 440 there. |
| 16 experts with 4 used per word piece (67 wide) and 3 key/value sets (2 heads per set) | Both are the 500M plan's own settings, and the alternatives showed no gain in this design. | Dense with sink + Engram (t50_sink512_engram_share98_lr10_dense, seed 1) against the same with experts: confident made-up answers 30.5 against 25.8, never-seen people right with the note 10.8 against 15.6; it leads only on loss (0.7166) and far-back 100 (81.1). 2 key/value sets, two seeds: facts 32.6 / 33.7, made-up 25.8 / 27.4, far-back 65.0 / 56.5. On seed 2 all three sit inside the other four seed-2 Engram runs at 512 + sink (25.2-39.4, 26.2-32.9, 40.9-57.1). Its close facts pair (1.1 apart) is what equal luck gives the closest of 5 pairs about 1 time in 3 (both skeptics' arithmetic), and it copies a wrong note more (14.6 / 25.1 against 10.1 / 9.3). | Yes. 16 experts with 4 used gives the plan's training maths (34.6% of the plain 492M, plan line 110), and a dense 500M would undo it. 2 heads per key/value set is the plan's 10 sets for 20 heads. 3 heads per set does not divide 20 heads. |
| LoopPack's core, unchanged (4 loops over 6 stored blocks, one 16-bit number per weight, loops switched on at 25 / 50 / 75%, per-loop rate 2x with decay 0.075, main rate 0.011, weight decay 0.15) | It is the owner's own design and the base of every run compared here. Nothing measured argues for changing it, and changing it would void all the seed evidence. | All 37 LoopPack runs in models.json use it. Its known price against plain storage at the same size count and about 2.5 times the file (t50_pico50, seed 2): rare facts at most 14.8 against 19.3, loss 0.7166-0.7324 against 0.7024. Never compared at equal file size. | Yes by construction (plan sections 5-6). The rates are 50M numbers: main rate about 0.011 x square root of (384 / width), so about 0.0085 at width 640 and about 0.006 at 1,280, as a starting point to sweep because the 500M batch is 32 times bigger (REPORT.md section 4). The per-loop rate (2x) is relative and carries as is. Weight decay 0.15 / 0.075 was tested over 8,000 updates; sweep it with the rate. |
| Left out on purpose | None of these showed a gain bigger than luck on a number that matters, or they cannot be built at the 500M. | Loop-matched reader: facts 31.2 / 39.4, made-up 28.2 / 32.9, far-back 56.3 / 40.9, for +2.4% size. Weight decay on the Engram at rate 0.011: facts 23.7 / 32.7, nothing gained. Engram share above 6.9%: a bigger file, nothing gained. Rate 0.11: lower loss beyond luck, but loss is a health check only and its made-up gain does not show on two-seed means. Dense feed-forward, 2 key/value sets, look back 512: see the parts above. Exact copies: facts -3.5, already dropped by the owner. | Not applicable. Rate 0.11 stays a one-key follow-up ('engram_lr': 10.0) if confident made-up answers miss their limit. |

### Expected

Per-run luck (my recount over the 9 seed pairs in models.json, root-mean-square of the seed differences / 1.41): facts 6.9 (7.5 for Engram designs), confident made-up answers 2.1, far-back 6.3 (7.8 with an Engram), far-back 400 9.0 (11.5), right with the right note 4.5, never-seen people right with the note 3.2, right note made it wrong 1.0, loss 0.0006. They could be 0.6 to 2.2 times off.

Starting point: the same plan without notes, seed 1 (t50_sink_engram_once: facts 31.7, made-up 26.0, right with the right note 56.9, never-seen with the note 14.0, made it wrong 2.9, far-back 60.8, loss 0.7244), plus what notes did at 512. That effect is moved across 4 setting differences (256 not 512, one read not four, rate 0.055 not 0.11, 6.9% not 9.8%), so these are estimates, not measurements.

| Number | Expected, any one seed | Rule it faces | Existing runs to compare with |
|---|---|---|---|
| Never-seen people right with the note | about 48 (35-58) | at least 35 on every seed | 10.4-31.8 in all 37 runs without notes; partner 14.0 |
| Right with the right note | about 76 (66-85) | mean rise over partners at least 9.0 | partner 56.9; all runs without notes 48.8-73.8 |
| Confident made-up answers % | about 26 (22-30) | 3-seed mean at most 30.0, no seed above 32.0 | without an Engram 36.9 / 33.4 (512 + sink) and 34.6 (256 + sink); partner 26.0 |
| Confidence on never-seen people | 0.38-0.42 | reported | 0.454 / 0.442 without an Engram; partner 0.402 |
| Right note made a right answer wrong, per 100 | about 2 (1-4) | at most 3.8 on every seed | partner 2.9; the notes run at 512: 1.4 |
| Far-back, average of 100 and 400 | about 54 (40-68) | at least 41 on every seed | partner 60.8; 512 + sink without an Engram 40.7 / 41.7 |
| Facts, average | about 28 (14-42) | at least 15 on every seed | partner 31.7; a tie with every existing pair unless the 3-seed mean differs by 14 or more |
| Copies a wrong note % | about 45-50 | none: the known cost, reported | partner 11.8; about 10 in models without notes |
| Loss per letter | about 0.727 | at most 0.7300 | partner 0.7244 |

In plain words: clearly better than every earlier model at using a note, level with the best on confident made-up answers, no better than a tie on facts and far-back, and it will copy a wrong note about half the time.

### Why it should be steady

1. The two gains the design rests on are several times bigger than luck, so the worst seed should still show them. Notes: about +30 on never-seen people right with the note against a luck of 3.2 per run. Engram on confident made-up answers: both seeds of last night's control agree (11.1 and 6.2 lower, against a luck of 2.1 per run), it is lower in 4 of 4 matched pairs, and 20 runs with an Engram do not overlap 11 expert runs without.
2. No setting is picked from the top of a table of single runs. Where the data only shows a tie (256 or 512 with the Engram on, one read or four, 6.9% or 9.5%, 2 or 3 key/value sets), the choice was made by a reason that is not luck: it is the 500M plan's own setting.
3. What three seeds can and cannot show. They can show that the gains are there on every seed and that nothing swings more than usual. They cannot show that this design swings less than another: three seeds fix a design's own spread only to within 0.6-4.4 times. The claim 'the tightest far-back group' from the first draft is removed (those three runs were all seed 1).
4. Reading is practised directly on about 12,800 training rows (5% of 32 rows x 8,000 updates) instead of being left to appear by chance. A practised skill should depend less on the seed; that is reasoning, not measured.
5. What it does not fix: facts in new wordings. They move about 7 points per run for every design, including the control without an Engram (15.3 between its two seeds). No tested setting reduces it. The likely fix is several wordings per fact in the training text, which changes the quiz and needs its own baseline, so it is not in tonight's design.
6. The test is built so each result can be read: every notes run has a same-seed partner without notes (seed 1 exists; seed 2 is trained tonight on today's code; seed 3 if the fifth run fits), and the floors are sized so a sound design passes them.

### Risks

1. A behaviour choice the owner has not made. A note-trained model follows any note: 47.0% copied a wrong note against about 10%. The owner's rule as measured (a right note must not make an answer worse) improved (1.4 against 1.9 / 3.1), but this is its other face. Tonight's notes runs are a 50M measurement only.
2. Look back 256 + sink and the one-read Engram have never been run on seed 2 or 3, and that family reads notes least of all groups (never-seen people with the note 12.0-14.0), so notes may lift it less than the +34 seen at 512.
3. Facts may come out lower: the notes run had 29.1 against 45.6 / 25.2, one read gave 2.4 and 8.6 fewer facts than four (within luck), and the note rows overwrite about 5% of the fact rows (166 sightings become about 158).
4. Far-back at 400 fell in the notes run (27.2 against 35.5 / 42.5, within luck). At 256 that question rests on the 5 whole-text layers alone.
5. Confident made-up answers at this design's rate: the nine existing runs at rate 0.055 average 29.1 and the base run's 26.0 is one draw, so the true level may be 27-28 rather than 26.
6. The seed-1 partner was trained on 26 Nov, before the 27 Nov changes to loopslot5.py and base.py. The defaults keep the old maths by the code's own comments, but no rerun has checked it. The seed-2 pair is the clean one.
7. No pair is matched row for row: the second mix draw per batch moves which rows are fact rows (nls_lab.py lines 124-129).
8. Notes rest on one run, one dose and training-style sentences; about a quarter of the training notes use the quiz's note sentence, so part of the gain may be the familiar form.
9. The luck sizes come from 9 seed pairs and could be 0.6 to 2.2 times off.
10. At the 500M the facts, made-up-answer and note tests cannot be run (no made-up people in its text); a 120M check is the last place to measure them.

### New or existing practice

Nothing in this design is new; it is a selection, about 1 out of 10. Every part is existing practice: the Engram (DeepSeek, arXiv 2601.07372), the learned sink (StreamingLLM, arXiv 2309.17453), local layers with a few whole-text layers (Gemma 3, arXiv 2503.19786), experts with a balancing bias (DeepSeek-V3), shared key/value sets (GQA, arXiv 2305.13245), and notes in the training text (Toolformer 2023; search-native pretraining, arXiv 2611.26809). The notes as run are synthetic copy practice, a simpler relative of the paper's method, not the method itself. Papers are cited as given in papers.md, wf1_summary.md and committee literature.md; I did not re-read them. What is the owner's own is LoopPack's packing (4 loops in one 16-bit number per weight), which this design leaves untouched. Note-trained reading together with a looped, packed model has not been run here before, but that is a new combination, not a new idea. The value of this design is that it keeps only what beat luck and is built from the 500M plan's own settings.

## Pass rule (fixed before the results)

Fixed now, before any result. The design is the three notes runs (t50_sink256_engram_once_notes, _s2, _s3). Partners without notes: seed 1 t50_sink_engram_once (exists), seed 2 t50_sink_engram_once_s2 (tonight), seed 3 t50_sink_engram_once_s3 (if the fifth run was done). All numbers from the new tests (evals2).

A. The two gains must show on every seed. Any miss = FAIL.
A1. Never-seen people right with the note: at least 35 on each of the 3 seeds (every model without notes is at 31.8 or below), and at least 10 above the same-seed partner on every seed that has one.
A2. Right with the right note just before: averaged over the seeds that have a partner, at least 9.0 above the partners (two partners) or 7.4 (three), and no seed below its partner.
A3. Confident made-up answers: 3-seed mean at most 30.0 and no seed above 32.0. That puts the mean at least 5.2 under the control without an Engram (36.9 / 33.4, mean 35.2; 3.8 is the gap 3 seeds against 2 need) and every seed under every expert run without an Engram (lowest 32.8).

B. No damage. A number is 'flagged' if one seed misses its floor or its spread (highest seed minus lowest) is over the limit.
B1. Facts average: every seed at least 15; spread at most 25.
B2. Far-back average: every seed at least 41; spread at most 26.
B3. Right note made a right answer wrong: every seed at most 3.8 per 100.
B4. Confident made-up answers: spread at most 7.
Health gate: loss at most 0.7300 on every seed and the size count prints 48,907,100. Otherwise the run is broken and is not judged.

Verdict.
- PASS: A holds and no number is flagged.
- PASS WITH A FLAG: A holds and exactly one number is flagged. The design stands; that number gets seeds 4 and 5 before it is relied on.
- FAIL: any part of A misses, or two or more numbers are flagged.

What counts as steady. All three seeds clear A and B, and the spreads stay within 7 (made-up), 25 (facts) and 26 (far-back). Those limits are the widest spread ordinary luck gives three runs 19 times in 20 (3.3 x the per-run luck of 2.1 / 7.5 / 7.8); a typical spread is 3.6 / 13 / 13. This shows 'good on every seed and no extra swing'. It does not show 'swings less than other designs': three seeds cannot. For the two note numbers no luck size exists at a trained level, so A1 on every seed is the test and tonight's spread is the first measurement.

Reported, not pass or fail.
- The cost of notes inside the pairs: a mean drop against the partners is real only above 15 on facts or 16 on far-back (two partners), 12 or 13 (three). Under that it is a tie.
- Far-back counts as better than the 512 + sink control without an Engram (mean 41.2) only with a 3-seed mean of 53 or more.
- Facts: a tie with every existing pair unless the 3-seed mean differs by 14 or more.
- Copies a wrong note (seen and never-seen people): the known cost, for the owner's behaviour choice.

Two changes to the luck skeptic's numbers, in the skeptic's own spirit (floors a sound design passes). (1) 'Made-up at most 30 on every seed' was said to fail a sound design about 2% of the time. My simulation gives 8% if the true level is 26, 21% at 27 and 43% at 28, and 6 of the 20 existing Engram runs at rate 0.055 or more are above 30 (30.1-31.9). A3 replaces it. (2) 'Right with the right note up by 12.7 on every matched seed': the expected rise is about 19 with a pair luck of 6.4, so one seed would miss 12.7 about 1 time in 6 by luck. A2 uses the mean rise instead.

Odds of this rule (my simulation, 200,000 draws, normal luck, numbers treated as independent; C:/Users/<user>/AppData/Local/Temp/claude/a2bdb1c11baea2e6/0ecefb2d-5df4-445b-8c34-94fea002f7da/scratchpad/final_rule_sim.js). A design exactly as good as expected: clean pass about 6 times in 10, pass with one flag about 3 in 10, fail by luck about 1 in 12 (about 1 in 6 if its true made-up level is 28). A design with no Engram gain (made-up 35) or no notes gain fails every time. A design that really lost 10 on facts and 12 on far-back is flagged or failed 96 times in 100.

Fallback without notes (if the owner's yes on note-following is missing): judge t50_sink_engram_once, _s2, _s3 by A3, B1, B2 and B4 only. B3 is reported only there, because without notes the level sits near 2.9.

## Compared against

All existing runs, new tests, from D:/Code_secondary/llm-demo/research/492m/test50m/analysis/pack/models.json.

1. Same-seed partners (the main comparison): the same design without notes. Seed 1, t50_sink_engram_once: facts 31.7, confident made-up 26.0, confidence on never-seen people 0.402, right with the right note 56.9, never-seen people right with the note 14.0, right note made it wrong 2.9, copies a wrong note 11.8, far-back 60.8 (72.3 at 100, 49.4 at 400), loss 0.7244. Seeds 2 and 3: tonight's partner runs. Each is one change (the notes), not matched row for row; the seed-1 partner is on older code.

2. The control without an Engram, for confident made-up answers and as the floor for far-back: 512 + sink, t50_sink512_noengram / _s2: made-up 36.9 / 33.4, facts 19.4 / 34.7, far-back 40.7 / 41.7, right with the right note 63.4 / 57.3, never-seen with the note 16.6 / 10.9. And 256 + sink without an Engram, seed 1, t50_D_local_sink: made-up 34.6, facts 24.2, far-back 60.8.

3. The only other model trained with notes: 512 + sink, Engram 9.8% at rate 0.11 read in every loop, seed 1 (t50_sink512_engram_share98_lr10_notes): never-seen with the note 53.6, right with the right note 80.0, made-up 24.0, made it wrong 1.4, copies a wrong note 47.0, facts 29.1, far-back 46.8, loss 0.7258. Its pair without notes (t50_sink512_engram_share98_lr10 / _s2): 15.6 / 23.4, 58.6 / 63.1, 25.8 / 27.2, 1.9 / 3.1, 10.1 / 9.3, 45.6 / 25.2, 50.3 / 57.1.

4. The steady-first design's base, for reference: 512 + sink, Engram 9.5% at rate 0.055, 2 key/value sets (t50_sink512_engram_kv2 / _s2): facts 32.6 / 33.7, made-up 25.8 / 27.4, far-back 65.0 / 56.5, right with the right note 60.6 / 51.2, never-seen with the note 19.6 / 19.6.

5. Whole families, for the floors: every model without notes on never-seen people right with the note (10.4-31.8, best expert model 23.4); all 11 expert runs without an Engram on confident made-up answers (32.8-41.4).

How much better counts: one same-seed comparison needs about 2.8 x the per-run luck (never-seen with the note 10, right with the right note 12.7, made-up 5.9, facts 19-21, far-back 18-22); a 3-seed mean against a 2-seed mean needs about 1.8 x (made-up 3.8, facts 14, far-back 12-14); two 3-seed means need about 1.6 x (facts 12, far-back 13).

## For the 500M

Needed whatever tonight shows (carry rules, changes to D:/Code_secondary/llm-demo/research/492m/LOOPED_4P11_DESIGN.md):
1. Engram rate as an absolute number. Write 0.055 and set engram_lr = 0.055 / base rate (36.7 at 0.0015, 27.5 at 0.002, 18.3 at 0.003, 9.2 at 0.006), because the code multiplies (base.py line 196). Sweep 0.0275 / 0.055 / 0.11 in the full-size test run.
2. Base rate sweep (section 6): add about 0.006 (0.011 x square root of 384 / 1,280) to 0.0015 / 0.002 / 0.003. A starting point only: the batch is 32 times bigger.
3. Weight decay 0.15 / 0.075 and no decay on the Engram tables are 50M numbers (8,000 updates against 76,294; rate x decay x updates grows from 13.2 to about 69). Sweep them with the rate.
4. Far-back quiz distances as multiples of the look back: 400 and 1,600 pieces back (0.39 and 1.56 times 1,024).

If the test passes (or passes with a flag):
5. Section 9, test 4 (Engram): settle as 'in front of layer 2, read once'. Keep 65,521 rows (7.0%, which is 12.2% of unused experts + Engram, the same proportion as tested).
6. Section 9, test 3 and section 4: settle as '5 whole-text layers + local layers + sink' (440 weights), with the quarter look back the plan already has.
7. Experts (16 with 4 used) and 10 key/value sets stay as planned.
8. Notes: add nothing to the 500M text yet. Two steps come first. (a) The owner's yes to a model that follows a note, a wrong one included. (b) A 120M check, the last size where facts, made-up answers and the note test can be measured: this design with and without notes, 2 seeds, width 640, base rate about 0.0085, engram_lr 6.5, facts mix cut to about 4.1%. It should separate the three dose rules (5% of pieces = 4.0B pieces at the 500M; 0.27 pieces per weight = 134M; the same count = 13.1M) and use a real-text notes source with the loss masked on the evidence, as in arXiv 2611.26809. The made-up-people notes cannot go into the 500M text.
9. Optional at 120M: one step up in Engram share (toward DeepSeek's 20-25% of unused experts + Engram), because the 50M share sweep ran at far less training compute than the 500M will.

If it fails:
- On the note gains (A1, A2): no notes in the 500M plan; items 5-7 still stand if the three seeds without notes hold A3 and B.
- On confident made-up answers (A3): the Engram's place stays an open test; first try rate 0.11 ('engram_lr': 10.0) on the same plan.
- On two damage flags: keep the plan as it is and test a lower notes dose ('notes': 0.02) before anything else.

## What could make it fail

What could make it fail, most likely first, and what to look at first.

1. Confident made-up answers over the limit (A3). The base run's 26.0 is one draw; the nine existing runs at rate 0.055 average 29.1. Look first at the seed-2 partner without notes. If it is also near or above 30, the base holds less of the gain than seed 1 showed: follow up with one key, 'engram_lr': 10.0. If only the notes runs are high, the notes did it. Check confidence on never-seen people too (luck 0.013).

2. The note gain is smaller here than at 512 (A1, A2). It was measured with look back 512, four reads, rate 0.11 and 9.8%; all four differ here, and 256 + sink runs read notes least (12.0-14.0). Look first at never-seen people right with the note by question kind for seed 1 against its partner (research/492m/test50m/evals2.jsonl). Then two one-field follow-ups on the notes plan: 'local_window': 512, then args 'engram_loops': true.

3. Far-back under 41 on a seed, or a wide spread (B2). 256 + sink has never run on seed 2 or 3, and the sink's +17.8 is one seed. Look at 100 and 400 separately and by the 4 wordings, then at the partner: partner also low means the base, partner fine means the notes (the notes run at 512 lost 8-15 at 400, within luck).

4. Facts under 15 on a seed (B1). Look by the 4 new wordings and by kind, and at 'right with the right note' for people seen in training (what is stored). A drop in some wordings only is the test bed's known flip between seeds, not lost storage. Expect 166 sightings to be about 158.

5. Right note made a right answer wrong above 3.8 (B3). It happens on 1-5% of questions with a luck of 1.0, so one miss is a flag. Recount it per right answer from questions.json.

6. The pairs disagree. If the seed-1 pair (older partner, 26 Nov code) and the seed-2 pair (both trained tonight) point different ways, trust seed 2.

7. A run does not build or start. The CPU check must print size count 48,907,100 for every plan; 'notes' must come after 'facts' in the mix; the notes source check is in wf1_summary.md line 160 (about 3000, about 3000, (2, 1025)).

8. The machine. One run at a time, watchdog on (work/scratch/tools/watchdog.sh; log work/scratch/watchdog.log). After a crash, a NaN or a watchdog kill: stop and leave it for the owner; no automatic restart. Stop the watchdog fully when the queue ends.

9. The luck sizes are themselves uncertain (9 seed pairs, 0.6-2.2 times off), so a result near a limit should be read as near, not as a clear pass or fail.

Two decisions are the owner's and are not settled by this pick: starting GPU runs tonight, and training a note-following model at all (the standing rule is a yes on behaviour before training). If that yes is missing, run the fallback: runs 2 and 5 only, the same design without notes on seeds 2 and 3.

## Plan change

```json
{"base_plan_file":"D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once.json","rule":"Copy the base file once per run into the same folder. Change only the fields listed under set. Every other field stays exactly as in the base file.","runs_in_order":[{"order":1,"what":"the design, seed 1","new_file":"D:/Code_secondary/llm-demo/research/492m/test50m/run_sink256_engram_once_notes.json","set":{"name":"t50_sink256_engram_once_notes","config.save":"t50_sink256_engram_once_notes","config.seed":1,"config.mix":{"facts":0.1,"notes":0.05},"config.engram_lr":5.0}},{"order":2,"what":"partner: the same design without notes, seed 2 (required)","new_file":"D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once_s2.json","set":{"name":"t50_sink_engram_once_s2","config.save":"t50_sink_engram_once_s2","config.seed":2,"config.engram_lr":5.0}},{"order":3,"what":"the design, seed 2","new_file":"D:/Code_secondary/llm-demo/research/492m/test50m/run_sink256_engram_once_notes_s2.json","set":{"name":"t50_sink256_engram_once_notes_s2","config.save":"t50_sink256_engram_once_notes_s2","config.seed":2,"config.mix":{"facts":0.1,"notes":0.05},"config.engram_lr":5.0}},{"order":4,"what":"the design, seed 3","new_file":"D:/Code_secondary/llm-demo/research/492m/test50m/run_sink256_engram_once_notes_s3.json","set":{"name":"t50_sink256_engram_once_notes_s3","config.save":"t50_sink256_engram_once_notes_s3","config.seed":3,"config.mix":{"facts":0.1,"notes":0.05},"config.engram_lr":5.0}},{"order":5,"what":"partner: the same design without notes, seed 3 (last; leave it out if the night is short)","new_file":"D:/Code_secondary/llm-demo/research/492m/test50m/run_sink_engram_once_s3.json","set":{"name":"t50_sink_engram_once_s3","config.save":"t50_sink_engram_once_s3","config.seed":3,"config.engram_lr":5.0}}],"must_stay_as_in_base":{"size":"1m-bpe4096-1g","config":{"layers":26,"width":384,"heads":6,"ffn":1072,"kv_heads":3,"attn_gate":true,"ctx":1024,"accum":4,"lr":0.011,"muon":true,"qknorm":true,"rope":true,"swiglu":true,"rounds":8000,"mech":"loopslot5","wd":0.15,"experts":16,"expert_k":4,"local_window":256,"global_layers":[6,12,18,24,25],"attn_sink":true,"engram":[1],"engram_slots":5791,"engram_hashes":4,"engram_dim":64,"args":{"mode":"slot","shared":4,"private":11,"start":0.5,"every":1,"stored":6,"passes":4,"wdensity":true,"fast_muon":true,"grow":[0.25,0.5,0.75],"fade":0.05,"grow_copy":"last","round_on_only":true,"loop_sched":true,"d_rate":2.0,"d_wd":0.075,"out_cap":30.0}}},"partner_runs_keep":{"config.mix":{"facts":0.1}},"keys_that_must_not_be_added":["config.engram_decay","args.engram_loops (absent = the Engram is read once, in loop 1: loopslot5.py line 436)","args.engram_readers"],"about_engram_lr":"5.0 is the default (research/arch.py line 44), so the maths is the same as in the base file, which has no such key: table rate = 5.0 x 0.011 = 0.055 (research/nls/mech/base.py line 196). It is written out so each file shows the rate; all five new files carry it, so every pair made tonight differs only in the mix.","mix_order":"facts first, then notes, as in run_sink512_engram_share98_lr10_notes.json","start_with":"bash work/scratch/run_queue.sh final sink256_engram_once_notes sink_engram_once_s2 sink256_engram_once_notes_s2 sink256_engram_once_notes_s3 sink_engram_once_s3","checks":{"cpu_check_must_print_for_every_plan":"size count 48,907,100 (+0.0% of 48.9M), every weight in one group True","one_run_at_a_time":true,"watchdog":"work/scratch/tools/watchdog.sh running for the whole queue; stop it fully when the queue ends","after_a_crash_or_a_watchdog_kill":"stop the queue and leave it for the owner; no automatic restart"},"strict_fallback_without_notes":{"when":"the owner has not said yes to training a model that follows notes","runs":["order 2 (t50_sink_engram_once_s2)","order 5 (t50_sink_engram_once_s3)"],"result":"the same design without notes on seeds 1 (already trained: t50_sink_engram_once), 2 and 3"}}
```

## The two first designs and the skeptics

### Design 1: 256 + sink, Engram 6.9% read once, notes in the training text (runs t50_sink256_engram_once_notes, _s2, _s3)

Per-run luck used below is my recount over all 9 seed pairs now in seed_pairs.md (root-mean-square of the seed differences / 1.41): facts 8, confident made-up answers 2.1, far-back average 6-8, right with the right note 4.5, never-seen people with the note 3.2, right note made it wrong 1.0. Starting point is the same plan without notes, seed 1 (t50_sink_engram_once: facts 31.7, confident made-up 26.0, right with the right note 56.9, never-seen with the note 14.0, far-back 60.8), plus the notes effect measured at 512.

| Number | Expected, any one seed | Floor for the worst seed | Compared with |
|---|---|---|---|
| Never-seen people right with the note | about 48 (38-58) | 35 | 10.4-31.8 in every run without notes; about 5 times the gap 3 seeds need |
| Right with the right note just before | about 77 (68-85) | 68 | 60.4 and 60.9 (two-seed means, 512 + sink without and with Engram); about 2 times the gap needed |
| Note just before helps by | about 50 (40-60) | 40 | 23.6-38.6 for those four runs |
| Right note made a right answer wrong, per 100 | 1-3 | no seed above 3.0 | 1.9-3.4 for those four runs: a tie, a floor only |
| Confident made-up answers % | about 25 (21-29) | 30 | 36.9 / 33.4 without an Engram: about 2.5 times the gap needed; a tie with the Engram pair's 25.8 / 27.2 |
| Confidence on never-seen people | 0.37-0.41 | 0.42 | 0.454 / 0.442 without an Engram |
| Far-back, average of 100 and 400 | about 55 (43-68); far-back 100 about 70, far-back 400 about 40 | 45 | 40.7 / 41.7 without an Engram: at the limit of what 3 seeds can show; a tie with the Engram pair's 50.3 / 57.1 |
| Facts, average of 166 / 50 / 27 | about 28 (15-42); 3-seed mean 22-34 | 19.4 (the worst seed of the design with no Engram) | a tie with 19.4 / 34.7 (no Engram) and not separable from 45.6 / 25.2 (Engram, every loop): 3 seeds need a gap of about 15 |
| Copies a wrong note % | about 45 (35-55) | none: the known cost | about 10 without notes |
| Loss per letter | 0.7255-0.7285 | 0.7290 | 0.7244 for the same plan without notes; fewer book rows |

In plain words: clearly better than every earlier model at using a note, as good as the best on confident made-up answers, in the upper third on far-back, and no better than a tie on facts. Seed 1 has an exact partner already trained (t50_sink_engram_once), so the notes effect at 256 with one Engram read is a one-change comparison. With the facts floor at 19.4 there is roughly a 1 in 5 chance that one seed dips under it by luck alone.

### Design 2: Steady first: the one design that passed the two-seed test with room (look back 512 + sink, Engram 9.5% at rate 0.055 read in every loop, 2 key/value sets, 16 experts with 4 used), kept exactly as measured, plus notes in 5% of the training text

Luck sizes used (my node recount over all 9 seed pairs now in models.json, per run): facts average 6.9, confident made-up answers 2.1, far-back average 6.3 (7.8 for Engram designs), far-back 400 9.0 (11.5), right with the right note 4.5, never-seen people right with the note 3.2, loss 0.0006. They rest on 9 pairs and could be off by about half either way.

Each number below is the base pair's mean, shifted by what the one notes run did on another base, with a range of about 1.5 luck sizes. These are estimates, not measurements.

| Number | Base pair (seeds 1 / 2) | Expected, each of 3 seeds | Floor for every seed |
|---|---|---|---|
| Facts, average | 32.6 / 33.7 | about 30 (22-38) | 25 |
| Rare facts (seen 7 times) | 11.1 / 11.5 | 9-12.5 | none |
| Confident made-up answers % | 25.8 / 27.4 | about 25 (21-29) | at most 30 |
| Confidence on never-seen people | 0.389 / 0.407 | 0.36-0.41 | none |
| Never-seen people right with the note | 19.6 / 19.6 | about 50 (40-60) | 35 |
| Right with the right note just before | 60.6 / 51.2 | about 75 (66-84) | 66 |
| Right note made a right answer wrong % | 1.7 / 3.3 | 1.5-3.5 | at most 3.5 |
| Far-back average | 65.0 / 56.5 | about 54 (42-66) | 45 |
| Far-back 400 | 52.4 / 40.0 | about 36 (22-50) | none |
| Copies a wrong note % (a cost) | 14.6 / 25.1 | 45-60 | none; reported |
| Loss per letter | 0.7254 / 0.7253 | 0.7275-0.7290 | health check only |

Gains I claim, sized against luck with 3 new seeds against 2 old ones:
- Reading a note: never-seen people right with the note about +30 over the base (needs 5.8); right with the right note about +19 (needs 8.2).
- Against the control without an Engram (19.4 / 34.7 facts, 36.9 / 33.4 made-up, 40.7 / 41.7 far-back): confident made-up answers about 9 lower (needs 3.8); far-back about 13 higher (needs 11.5), so this one is close to the limit once the notes cost is counted.
- Facts: no gain claimed. A facts cost from the notes of under about 12 cannot be told from luck even with 3 seeds; the floor of 25 is there so a real loss cannot hide.

Steadiness test (the two-seed limits times 1.5 for three seeds), highest seed minus lowest: facts at most 13.5, far-back at most 16.5, right with the right note at most 21, confident made-up answers at most 9. Judge by the worst seed.

### Luck skeptic

- **best-of-all-writer: look back 256 + sink, Engram 6.9% read once, notes in 5% of the training text (t50_sink256_engram_on**: weakened. Knocked down: Luck sizes used below are my node recount over the 9 seed pairs in models.json (per run): facts 6.9 (7.5 for Engram designs), confident made-up answers 2.1, far-back average 6.3 (7.8 with Engram), far-back 400 9.0 (11.5), right with the right note 4.5, never-seen people right with the note 3.2, right note made it wrong 1.0, loss 0.0006. They match both writers.

1. The base of this design has never been run on seed 2 or 3. Its whole starting point is one run, t50_sink_engram_once (seed 1). Tonight it gets one matched comparison for the notes effect (seed 1). Seeds 2 and 3 have no partner. If those two seeds come out weak, nobody can tell whether the base or the notes caused it.

2. "Look back 256 + sink is the tightest far-back group on record (56.9-60.8 over 3 runs)" is not steadiness. All three runs (t50_D_local_sink, t50_sink_engram_once, t50_sink_engram_loops) are seed 1. They share the starting weights and the text order, so their closeness says nothing about how far seed 2 would move. The claim that 256 "removes a weakness of the 512 runs: far-back 400 swings most there" has no 256 + sink seed pair behind it.

3. With the Engram on, 256 against 512 is a tie, not a gain. Same seed, Engram every loop: far-back 56.9 (t50_sink_engram_loops) against 47.0 (t50_sink512_engram_loops). That is -9.9, and one Engram comparison has a luck of about 11. The 256-and-512 Engram groups average about 59 and 55, a 4-point gap against 7.8 per run. The big gains for 256 (60.8 -> 40.7, made-up +6.3 / +7.6) were measured without an Engram, and the made-up one only without the sink. With sink + Engram, made-up answers went -2.3 (31.87 -> 29.55). Only one comparison stands: the sink's +17.8 at 256 (t50_C_local -> t50_D_local_sink), which is single-seed and has no Engram.

4. Read once rather than every loop is picked from a tie. Two same-seed pairs: made-up -5.9 and -1.8, far-back +3.9 and +9.9, facts -8.6 and -2.4. Only the -5.9 passes luck (one comparison needs about 3 for made-up). Every 512 + sink Engram run, including both Engram seed pairs and the notes run, reads every loop. So the two-seed Engram evidence comes from the other form. The made-up gain for read once rests on one comparison past luck (t50_D_local_sink -> t50_sink_engram_once, -8.6) and one inside it (t50_B2_s2 -> t50_whole_engram_once, -4.1).

5. Two reasons given for notes are inside luck. "The fewest confident made-up answers of all 38" is 24.0 against the pair's 25.8 / 27.2. That is -2.5 from the two-seed mean, about one luck unit, and being the lowest of 38 is the top of a list. "The lowest count on the owner's rule among Engram runs" is 1.38, tied with t50_sink512_engram_share118_lr095 and t50_sink512_engram_share98_lr1wd. It is 1.1 under the pair mean of 2.5, against a luck of 1.0 per run.

6. The design's own odds are wrong. "Roughly 1 in 5 chance that one seed dips under" the facts floor of 19.4: with its own numbers (mean 28, luck 8) a simulation of 3 seeds gives 0.36, about 1 in 3. With luck 7.5 it gives 0.33.

7. The pass/fail floors would fail a sound design by luck alone (simulated, 3 seeds, worst seed):
- far-back 45 (expected 54-55, luck 7.8): 27-33%
- right note made it wrong, no seed above 3.0 (expected 1.5-2.0, luck 1.1): 24-45%
- Together with the other floors, about 55-60% that a design as good as expected still fails at least one.
The base already sits at 2.88 on the made-it-wrong number. The committee's worst-seed rule (REPORT.md line 79) needs floors set about 1.8 luck units under the expected value, because the worst of 3 seeds sits about 0.85 luck units under the mean on average.

8. "Seed 1 has an exact partner" is overstated. Adding notes adds a second random draw per batch (nls_lab.py lines 124-129). After the first batch, the fact rows land in different places, and facts seen 166 times become about 158. The partner was also trained on 26 Nov (models.json trained_at), before the later changes to loopslot5. Whether that plan trains the same way today is unchecked.

9. The size of the notes gain is moved across four settings at once: 256 instead of 512, read once instead of every loop, rate 0.055 instead of 0.11, 6.9% instead of 9.8%. The expected 48 (38-58) is a guess, not a measurement. Survives: 1. Notes teach reading; this is far past luck. Never-seen people right with the note: 53.6 against 15.6 / 23.4 for the same design without notes. The gap to the nearer seed is 30, against about 5 for one comparison. No other run of 37 reaches it (10.4-31.8). My count from questions.json: it holds in all 4 question kinds, at 54.0 / 56.5 / 54.0 / 50.0, against at most 46.5 / 16.5 / 19.0 / 16.0 for either base seed. Right with the right note: 80.0 against 58.6 / 63.1. The cost is just as real: copies a wrong note 47.0 against 10.1 / 9.3, about 9 luck units. Both have to be put to the owner.

2. The Engram's gain on confident made-up answers survives in direction for every form. At 512 + sink on two seeds: 36.9 -> 25.8 and 33.4 -> 27.2, which are 3.7 and 2.1 comparison-luck units. In 4 of 4 matched pairs it is lower. All 20 Engram LoopPack runs at rate 0.055 or more sit at 24.0-31.9, and all 11 expert runs without one at 32.8-41.4 (I rechecked this). The one exception to watch is t50_A_dense: 27.85 with no Engram.

3. Parts that carry to the 500M for reasons that are not luck:
- Look back 256 is the plan's own quarter (LOOPED_4P11_DESIGN.md line 132).
- 6.9% is the plan's 7.0%.
- Read once before layer 2 is the plan's own test option (line 130).
- 3 key/value sets means 2 heads per set, the same as the plan's 10 sets for 20 heads.
- 16 experts with 4 used is the plan's setting.

4. Facts are reported, not used to pass or fail, with "a gap under about 15 is a tie". That is the right size: the gap between two 3-seed means has a luck of about 6.1, so 15 is about 2.5 units.

5. Size count 48,907,100 (check_plans_cpu.py line 6). The base file exists. No code change.

6. Honest novelty (about 1 in 10, every part existing practice). Must change: 1. Add a partner run without notes on seed 2: copy run_sink_engram_once.json to run_sink_engram_once_s2.json and set name and save to t50_sink_engram_once_s2 and seed to 2; mix stays {"facts": 0.1}. This gives the base its first seed pair and the notes effect a second matched comparison. It costs about 44 minutes. Order: notes seed 1, base seed 2, notes seed 2, notes seed 3. If the night is cut short, every finished step is still a matched pair.

2. Judge the notes effect inside each matched pair, not against absolute floors. On every matched seed, never-seen people right with the note must rise by at least 10, and right with the right note by at least 12.7; these are wf1's one-comparison sizes.

3. Keep only the floors a sound design passes:
- Confident made-up answers at most 30 on every seed (false-fail about 2%).
- Never-seen people right with the note at least 35 (about 0%).
- Far-back, facts and right-note-made-it-wrong: report the 3-seed mean, the per-seed values and the luck size. Or move the floors to expected minus 1.8 luck units: far-back 41, made-it-wrong at most 3.8, facts 15.

4. Correct the facts odds to about 1 in 3.

5. Remove "tightest far-back group" from the steadiness case (all seed 1).

6. Say "one-change comparison, not row-matched, partner trained on older code" instead of "exact partner".

7. Do not call the result "steady" from 3 seeds. Three seeds estimate a design's own spread only to within 0.58-4.4 times (90% range, 2 degrees of freedom). They can show that the big gains appear on every seed, not that this design swings less than another.
- **steady-first-writer: look back 512 + sink, Engram 9.5% at rate 0.055 read every loop, 2 key/value sets, 16 experts with **: weakened. Knocked down: 1. The premise, "the one design that passed the two-seed test with room", falls under luck.
- The facts gap of 1.1 is the smallest of 5 Engram pairs. A simulation with the same luck for every Engram design (7.5 per run) gives a 0.35 chance that the closest of 5 pairs lands within 1.1. The writer's own "1 in 3" is right, and it means the steadiness is not evidence.
- An average Engram design passes the four limits (facts 9, made-up 6, far-back 11, right note 14) with chance about 0.6 x 0.68 x 0.98 x 0.97 = 0.39. So 1-2 passing pairs out of 5 is what equal luck predicts. Observed: t50_sink512_engram_kv2, with t50_sink512_engram_share98_lr1wd at the limit.
- Two seeds cannot measure one design's own spread at all (1 degree of freedom).

2. The "steadiness is not only in the averages" points do not add evidence. Facts by wording moving 6.6, the log-probability moving 0.01-0.13, and 45.8% right on both seeds are other views of the same two runs. They go together with the facts average.

3. The same pair moved on other numbers:
- Copies a wrong note 14.6 -> 25.1. That is 10.5 against a pair-difference luck of about 5. Its two-seed mean of 19.9 is above the rate-0.11 pair's 9.7 by about 2.5 luck units, which is worse; the number is minor in real use.
- Right with the right note 60.6 -> 51.2. The 51.2 is the second-lowest of 38, tied with t50_C2_s2.
- Far-back 400 52.4 -> 40.0.
The best worst-seed on ranking points (6.5) is the top of a list of 6 designs with 2 seeds each: chosen from luck.

4. 2 key/value sets: the gain over 3 sets is not separated and is inside luck. Against t50_sink512_engram_share98 (seed 1): made-up -5.2 and far-back +12.5, against comparison luck of about 3 and 11. Three settings change at once. It also does not carry: 3 heads per set does not divide the 500M's 20 heads, and 4 heads per set is untested.

5. Look back 512 is the half proportion. The 500M's final phase is the quarter (plan line 132), so the 50M test does not test the 500M's shape. The sink's far-back gain is absent at 512 on both seeds (43.8 -> 40.7, 51.8 -> 41.7), which the writer states.

6. The judging rule would fail a sound design almost every time (simulated, 3 seeds):
- facts floor 25 with expected 30-33: 37-58% that some seed falls under it
- spread limit facts at most 13.5: 41%
- spread limit far-back at most 16.5: 29%
- far-back floor 45: 33%
- made-it-wrong at most 3.5: 24-45%
Together, roughly 85-90% that a design as good as expected fails at least one test. The "two-seed limits times 1.5" has no basis: the expected spread of 3 seeds is 1.69 luck units, and the 95% level about 3.3.

7. Same as the other design: "same seeds as the existing pair" is not row-matched. The second mix draw per batch (nls_lab.py lines 124-129) moves the fact rows. The writer states this in risk 8, but still counts it as "two same-seed comparisons".

8. The notes gain is moved across 3 settings: 2 key/value sets, rate 0.055 instead of 0.11, 9.5% instead of 9.8%. The expected about 50 is a guess. Survives: 1. Notes teach reading, far past luck, with the cost named. Same numbers as the other design: 53.6 against 15.6 / 23.4, all 4 question kinds, copies a wrong note 47.0. The strict fallback without notes, until the owner says yes on behaviour, is a sound safeguard.

2. The Engram's gains at 512 + sink hold on both seeds against the new control.
- Made-up answers 25.8 / 27.4 against 36.9 / 33.4.
- Far-back 65.0 / 56.5 against 40.7 / 41.7.
- I rechecked "20 of 21 Engram runs at 512 + sink below both control seeds on made-up and above both on far-back". It holds. The exceptions are t50_sink512_engram_lr1 (34.95) and t50_sink512_engram_share98_loopmatched_s2 (40.86). Of the 5 seed-2 runs, 5 of 5 are below on made-up and 4 of 5 above on far-back.

3. No facts gain is claimed. Tonight's control showed it is not beyond luck (+26.2 / -9.5 seed for seed).

4. The sink lowers loss at 512 on both seeds (-0.0021 and -0.0022, against a comparison luck of about 0.0009). Loss is a health check only.

5. The design is the better experiment. Two partners already exist (t50_sink512_engram_kv2 and _s2), so tonight gives two matched notes comparisons. The optional seed-3 base run would make three. After tonight the base family has 5 runs, against 4 for the other design without changes.

6. Honest about its own luck ("1 in 3", "seed 3 is the real test") and about novelty. The size count of 48,906,844 is the figure in check_kv2_cpu.py line 11. No code change. Must change: 1. Drop the "steadiest" claim and the design's reason to exist that rests on it. Two seeds landing close is expected about 1 time in 3 for any Engram design here.

2. Make the seed-3 run without notes (t50_sink512_engram_kv2_s3) required, not optional. It turns tonight into three matched notes comparisons.

3. Replace the spread limits and the facts floor of 25:
- Judge the notes effect inside each matched pair: never-seen with the note at least +10, right with the right note at least +12.7 on every seed.
- Keep made-up at most 30 and never-seen with the note at least 35 as floors.
- Report facts, far-back and made-it-wrong with mean, per-seed values and luck, or put floors at expected minus 1.8 luck units: facts about 17, far-back about 40, made-it-wrong at most 4.

4. Either show 2 key/value sets helps with a same-seed 3-set partner at rate 0.055, or say plainly that it is kept only because the pair was trained with it and does not carry to 20 heads.

5. State that 512 does not test the 500M's final quarter proportion, and that a 256 + sink + Engram seed pair is the first follow-up.

Better design: Better of the two: the best-of-all writer's design (look back 256 + sink, Engram 6.9% read once in front of layer 2, rate 0.055, notes at 5%, on run_sink_engram_once.json), with the changes below.

Why. Under the luck lens, both designs keep the same two gains that are clearly bigger than luck:
- Notes in the training text for reading a note: never-seen people right with the note 53.6 against 15.6 / 23.4, in all 4 question kinds.
- The Engram for confident made-up answers: 36.9 -> 25.8 and 33.4 -> 27.2 at 512 + sink, and lower in 4 of 4 matched pairs.

Everything else that separates the two designs is a tie inside luck: 256 against 512 with the Engram on, read once against every loop, 6.9% against 9.5%, 2 against 3 key/value sets. With all of that tied, the deciding points are these:
- The best-of-all design's tied settings were chosen for a reason that is not luck. They are the 500M plan's own settings (quarter look back, plan line 132; 7.0%; read-once option, line 130; 2 heads per key/value set).
- The steady-first design's reason to exist is a steadiness reading that equal luck produces about 1 time in 3 (0.35 by simulation). Its distinguishing setting, 2 key/value sets with 3 heads per set, cannot be built at 20 heads.
- The steady-first judging rule would fail a sound design about 85-90% of the time. The best-of-all rule would fail one about 55-60% of the time.

The steady-first design's real strength is that it already has partner runs. The best-of-all design gets the same with one extra run.

Changes:
1. Add a seed-2 partner without notes, existing settings only: copy research/492m/test50m/run_sink_engram_once.json to run_sink_engram_once_s2.json, set name and save to t50_sink_engram_once_s2 and seed to 2, and keep mix {"facts": 0.1}. Run order, one job at a time with the watchdog: t50_sink256_engram_once_notes (seed 1), t50_sink_engram_once_s2, t50_sink256_engram_once_notes_s2, t50_sink256_engram_once_notes_s3. That is about 4 x 44 minutes, about 3 hours, similar to the steady-first design with its optional run.

2. Pass/fail tests, sized so a sound design passes:
- On each matched seed (1 and 2), never-seen people right with the note rise by at least 10, and right with the right note by at least 12.7.
- On every seed, confident made-up answers at most 30, and never-seen people right with the note at least 35.

3. Report without pass/fail: facts, far-back, far-back 400 and right-note-made-it-wrong, each as the 3-seed mean, the per-seed values and the per-run luck (facts 7.5, far-back 7.8, made-it-wrong 1.0). A gap counts only above about 2.5 luck units between 3-seed means: facts about 15, far-back about 14.

4. Report copies a wrong note as a known cost (about 47 against about 10). Notes do not go into the 500M without the owner's yes on behaviour.

5. Wording: call the partner \"one change, not row-matched\" (nls_lab.py lines 124-129; partner trained 26 Nov). Do not call the design steady from 3 seeds: three seeds show whether the big gains appear on every seed, not that one design swings less than another (90% range for its own spread 0.58-4.4 times the measured one).

Size count 48,907,100 for every run. Nothing new: every part is existing practice, and the packing is the owner's own.

### Size skeptic

- **best-of-all-writer: look back 256 + sink, Engram 6.9% read once at rate 0.055, 3 key/value sets, 16 experts with 4 used,**: weakened. Knocked down: 1. Notes, "carries: likely, as data; does not depend on the model's shape". It does depend on the data, and the data is exactly what changes at the 500M. (a) The notes are made-up people written in the quiz's own training forms: notes.py builds the note from facts.TRAIN[attr][0]. The quiz's note is facts.TRAIN[attr][0][0] word for word ("{n} was born in {v}.", evals2.py line 64 against facts.py lines 59-67), so about a quarter of the training notes use the quiz's exact note sentence. The 500M text has no made-up people. (b) The loss covers every piece, the note included: nls_lab.py batch_now returns chunk[:, :-1] and chunk[:, 1:] with no mask. The cited paper masks the evidence and uses retrieved passages (papers.md lines 7-8). So what was run is synthetic copy practice that is related to search-native pretraining but is not the same method. (c) The +30 to +38 gain fixes a gap in the test bed: no 50M training row ever shows the answer in the text in front, and wf1_summary.md lines 282-284 say this "will not carry to the 500M as such". On real text at 160 pieces per weight it is an upper bound. (d) The 5% share has no rule for carrying it. 5% is 13.1M note pieces, or 0.27 per weight. At the 500M that becomes 4.0B pieces if kept as a share, 134M if kept per weight, or 13.1M if kept as a count: a 300-fold range. The cost (copies a wrong note 47.0 against 10.1 / 9.3) has published support at 360M-3.3B (papers.md line 12), so the cost is likelier to carry than the size of the gain. There is no fallback either, although wf1_summary.md lines 164 and 186 say note-following must not enter a design before the owner chooses it.
2. Look back 256 + sink, "Likely". A quarter is the 500M's proportion only for 28B of its 80B pieces (the 50-78B phase) and in 4,096-piece use. For the first 25B pieces its local layers see the whole 1,024 text, and for the next 25B they see half (plan line 61). The sink's +17.8 is one seed at 256, and it is absent at 512 on two seeds (40.7 / 41.7 against 43.8 / 51.8, extra_runs.md). So the sink's value depends on the window-to-text ratio, which changes three times during the 500M run. The "tightest far-back group" (56.9-60.8) is three seed-1 runs with the same data order, so it shows nothing about seed luck.
3. The Engram rate is "written as the number 0.055" in the prose, but the plan forbids the key and relies on the default. base.py line 196 sets the table rate to engram_lr x main rate, so the plan as written gives the 500M 5 x 0.0015-0.006 = 0.0075-0.03. That is the range where the same-seed 512 + sink 6.9% comparison was worse: rate 0.011 (t50_sink512_engram_lr1) had 34.95 confident made-up answers and facts 29.2, against 29.55 and 44.2 at 0.055 (t50_sink512_engram_loops). The rule is not in anything a 500M builder would copy. Citation slip: engram_lr is arch.py line 44, not 42.
4. "Table about 2.6 times more crowded" is the figure for 10,463 rows (phase1_parts.json: 4,096^2/10,463 = 1,603 possible pairs per row, against 16,384^2/65,521 = 4,097). For this design's 5,791 rows it is 2,897 against 4,097, so 1.4 times. The writer understated its own case.
5. "No bigger share helped". By my arithmetic the ratio does carry: the Engram's share of (unused experts + Engram) is 3.36M / 27.4M = 12.3% here and 34.9M / 286M = 12.2% in the 500M plan. But the 50M share sweep ran at about 3e16 training FLOPs (6 x 21M active weights x 262M pieces). DeepSeek's U-curve, whose best point gives 20-25% of the sparse budget to the Engram, was measured at 2e20-6e20 FLOPs (literature.md lines 9-11). The 500M is about 1e20 (6 x about 0.21B active x 80B). So "no bigger share helps" is a 50M finding, and the published evidence at the 500M's compute points the other way.
6. No weight decay on the tables, and decay 0.15 / 0.075 elsewhere, were tested over 8,000 updates. The 500M has 76,294 (80B / 2^20), with each row hit 16 times per update per table against 5.7 here. The only decay test was at rate 0.011. Total decay, rate x decay x updates, is 13.2 here and 68.7 at rate 0.006 (my arithmetic). These are 50M numbers.
7. "Read once is the plan's first option". Plan section 9, test 4 lists none / once / every loop as options to test, not a decision. It is a tie.
8. Luck for facts is "8 per run". My recount over the 9 pairs in seed_pairs.md gives 6.9 (sum of squares 864 over 9, square root, divided by 1.41).
9. Against anything that has a seed 2 or 3, two things change at once (look back 256 and notes), and t50_sink_engram_once has no seed 2. If seed 2 misses a floor, the cause cannot be split. Survives: - Every structural setting maps one to one onto the 500M plan. The Engram's share of unused experts + Engram is 12.3% here against 12.2% there, with crowding only 1.4 times higher. Two heads per key/value set matches the plan's 10 sets for 20 heads. 16 experts with 4 used is the plan's 34.6% training cost (plan line 110). The 5 whole-text layers are the last block of every loop plus the last layer (global_layers [6,12,18,24,25], which matches block E + layer 22 in plan section 2). The Engram sits in front of layer 2. The sink is 156 weights here and 440 there.
- Look back 256 is the only setting where the far-back 400 question must go through the whole-text layers (400 > 256). That is the path the 500M's 4,096-piece use needs beyond 1,024 back. There, 256 + sink has far-back 400 of 43.7-49.4, against 28.4 / 32.0 at 256 without the sink (t50_C_local, t50_C_s2) and 32.3 / 27.5 at whole text. At 512 the question sits inside the local window.
- One Engram read does not depend on the late switch-on of loops 2-4.
- The Engram's gain on confident made-up answers holds. I recounted it: 24.0-31.9 for the 20 LoopPack runs with rate 0.055 or more, against 32.8-41.4 for the 11 expert runs without an Engram, with no overlap, and both seeds of tonight's control agree. It carries in direction: the 27B Engram model shows long-context gains (phase3_scaling.json, RULER Multi-Query NIAH 97.0 against 84.2).
- It states that the main rate falls with width (about 0.006 at 1,280, REPORT.md section 4) and that a 120M check is needed.
- Size count 48,907,100 (check_plans_cpu.py), +220 weights; inside the allowance. Must change: 1. Add a strict fallback. If the owner has not said yes to a model that follows notes, the mix stays {"facts": 0.1} and the runs become seeds 2 and 3 of t50_sink_engram_once (wf1_summary.md lines 164 and 186).
2. Add an optional fourth run, about 44 minutes, after the three, one at a time. File research/492m/test50m/run_sink_engram_once_s2.json, copied from run_sink_engram_once.json with name and save t50_sink_engram_once_s2, seed 2 and mix {"facts": 0.1}. It gives the 256 + sink + Engram family its first seed pair and a same-seed notes comparison on seed 2.
3. Write the Engram rate as a rule for carrying it. At 50M, "engram_lr": 5.0 (the same maths as leaving it out), marked as the absolute rate 0.055. At 120M and 500M, engram_lr = 0.055 / main rate (6.5 at 0.0085, 9.2 at 0.006, 27.5 at 0.002), swept around that value (for example 0.0275 / 0.055 / 0.11).
4. Write every setting in a form that carries:
- Engram share as its share of unused experts + Engram (12.2%), with a sweep upward toward DeepSeek's 20-25% at 120M.
- Look back as a quarter of the text, saying it matches the 500M only in its 50-78B phase and in use.
- Far-back distances as multiples of the look back: 100 and 400 are 0.39x and 1.56x, so 400 and 1,600 at the 500M.
- Key/value as heads per set (2).
- Notes as a dose with three candidate rules (5% of pieces, 0.27 per weight, 13.1M pieces) for the 120M check to separate.
- Main rate as 0.011 x sqrt(384 / width).
- Weight decay and table decay to be swept together with the rate.
5. Correct these claims: crowding is 1.4 times, not 2.6; engram_lr is at arch.py line 44; facts luck is 6.9 per run; read once is "a plan option", not the plan's choice. Notes should be described as synthetic copy practice related to search-native pretraining (loss not masked, quiz sentence forms), and their gain as an upper bound for real text.
- **steady-first-writer: the 2 key/value set pair kept as measured (look back 512 + sink, Engram 9.5% read every loop at rat**: weakened. Knocked down: 1. The central claim (keep the one steady bundle exactly) has no path to the 500M. The writer says nothing shows which of its three settings (2 key/value sets, 8,293 rows, 67-wide experts) gives the steadiness, and none of the three can be kept at the 500M:
- 3 heads per set does not divide 20 heads (500M) or 10 (120M).
- 9.5% is not the plan's 7.0%. Its share of unused experts + Engram is 16.2% (4.64M / 28.7M) against 12.2%, and its file share is about 24% against the 500M's 17.5% (69.7 / 397.1 MB).
- Look back 512 is the half proportion. It matches the 500M's 25-50B phase only, never its 4,096-piece use.
Changing any one of them voids the pair's evidence, so the steadiness is a property of the 50M only.
2. The steadiness is also a single observation. I checked the writer's arithmetic: with per-run luck of 7.5, a gap of 1.1 or less happens 8.3% of the time per pair, and 1 - 0.917^5 = 0.35 across five pairs, about 1 in 3.
3. On seed 2 the 2 key/value sets lost their lead. kv2_s2 has facts 33.7, confident made-up answers 27.4 and far-back 56.5, all inside the other seed-2 Engram runs at 512 + sink (25.2-39.4, 26.2-32.9 and 40.9-57.1, models.json). It also copies wrong notes more (14.6 / 25.1). The 500M step of 4 heads per set frees 18.0M weights (I checked: 5 x 2 x 64 x 1,280 x 22), but it cuts the key/value part by 50% against the 33% tested. Untested.
4. Far-back of 65.0 / 56.5 at 512: the 400 question sits inside the local window, so it does not test the whole-text-layer path that the 500M needs beyond 1,024 in a 4,096 text. The design has no measurement of that path (far-back 900 is at guessing everywhere, 6.8-16.4).
5. Crowding: 8,293 rows give 2,023 possible pairs per row against 4,097 at the 500M, 2.0 times. The 6.9% table is 1.4 times. The every-loop read is a plan option, a tie with once.
6. Notes have the same data problems as in the other design: the quiz's own sentence forms (notes.py against evals2.py line 64), loss not masked (nls_lab.py batch_now), and a gain that fixes a gap in the test bed (wf1_summary.md lines 282-284). The per-weight figure (134M pieces, 0.17% of 80B) is the right kind of statement, but it is one of three candidate rules (5% of pieces = 4.0B; 13.1M as a count). "The loss cost should nearly vanish" is reasoning.
7. The same Engram-rate problem: keys_left_out leaves engram_lr at 5 x the main rate (base.py line 196), which gives 0.0075-0.03 at the 500M.
8. The same 50M-only parts as the other design: no table decay over 76,294 updates against 8,000, and the share result at about 3e16 FLOPs against DeepSeek's 20-25% best point at 2e20-6e20. Survives: - Honest scoping. It says its exact numbers are 50M numbers, that 3 heads per set does not divide 20, that the quarter look back has no seed pair and is the first follow-up, and that its steadiness may be luck. It gives a per-weight notes dose.
- The best experimental structure of the two. The notes effect gets same-seed partners on seeds 1 and 2 (t50_sink512_engram_kv2, _s2). Notes are moved across fewer differences from the one notes run (rate, share and key/value; same look back and same every-loop read) than in the other design (4 differences). It has a strict fallback and an optional seed-3 run without notes.
- The sink at 512 lowers loss on two seeds (0.7271 to 0.7250 and 0.7283 to 0.7261, both past 0.0017) and lowers confident made-up answers (39.1 to 36.9 and 41.4 to 33.4).
- The Engram's gain on made-up answers on both control seeds (I checked: 20 of 21 runs at 512 + sink below both control seeds), the experts and the LoopPack core.
- Size count 48,906,844 (check_kv2_cpu.py line 11). Must change: 1. If it is run, call it the 50M steady anchor, not a 500M candidate. For each of its three bundle settings, state what the 500M will use instead (10 sets of 2, Engram 7.0% = 12.2% of unused experts + Engram, a quarter look back), and say that the pair's steadiness evidence does not transfer.
2. Write the Engram rate as the carry rule: engram_lr = 0.055 / main rate at 120M and 500M, swept.
3. Say that its far-back numbers do not test the 500M's path beyond the window, because 400 < 512.
4. Give the notes dose as three candidate rules for the 120M check, not as 0.17% alone.
5. Run the optional fourth run (seed 3 without notes) only after the three, one at a time.

Better design: The better of the two is best-of-all-writer's design (256 + sink, Engram 6.9% read once, 3 key/value sets, notes), once its required changes are made. Through the size lens it is the only one whose every structural setting is what the 500M will build:
- Engram 6.9% is 12.3% of unused experts + Engram, against 12.2% for the plan's 7.0%, and its table is only 1.4 times less crowded than the 500M's (2,897 against 4,097 possible pairs per row).
- Two heads per key/value set matches the plan's 10 sets for 20 heads.
- A quarter look back matches the 500M's 4,096-piece use and its 50-78B phase, and it is the only setting where the far-back 400 question must go through the whole-text layers.
- One Engram read does not depend on the late switch-on of the loops.
So whatever its 3 seeds show tonight is evidence that can carry. steady-first-writer's defining property, its steadiness, lives in three settings the 500M cannot or will not use (3 heads per set, 9.5%, a half look back), and its own author cannot say which one causes it.

The winner's weak spots:
- The 256 + sink and read-once evidence is seed 1 only. Tonight's seeds 2 and 3 test it directly.
- Notes are moved across 4 setting differences from the one notes run.

Changes it must take:
1. A strict fallback: mix {"facts": 0.1} if the owner has not said yes to a model that follows notes. The runs are then seeds 2 and 3 of t50_sink_engram_once.
2. An optional fourth run, about 44 minutes, one run at a time: research/492m/test50m/run_sink_engram_once_s2.json, copied from run_sink_engram_once.json with name and save "t50_sink_engram_once_s2", seed 2 and mix {"facts": 0.1}. This gives a same-seed notes comparison on seed 2 and the family's first seed pair.
3. The Engram rate as an absolute 0.055, with engram_lr = 0.055 / main rate at 120M and 500M (base.py line 196 multiplies), swept.

How each setting should be written so it carries to the 500M:
- Main rate: 0.011 x sqrt(384 / width), so about 0.0085 at 640 and about 0.006 at 1,280. Sweep it, because of the 32x batch.
- Per-loop rate (d_rate 2.0): it is relative and carries as is.
- Weight decay 0.15 and 0.075, and no decay on the tables: 50M numbers. Total decay grows from 13.2 to about 69 over 76,294 updates, so sweep them with the rate.
- Engram share: as a share of unused experts + Engram (12.2%). DeepSeek's best point at the 500M's compute is 20-25%, so sweep upward at 120M.
- Look back: as a quarter of the text, noting the 500M's text-length schedule (whole, half, quarter, 1/16).
- Far-back distances: as multiples of the look back (0.39x and 1.56x, so 400 and 1,600 pieces at the 500M).
- Key/value: as heads per set (2).
- Facts mix: cut to about 4.1% at 120M (REPORT.md section 4).
- Notes: a dose with three candidate rules for the 120M check to separate (5% of pieces, 0.27 per weight, 13.1M pieces). At the 500M they need a real-text source with masked evidence, as in arXiv 2611.26809. The made-up-people notes cannot be used there.

Novelty: every part is existing practice, and the notes as run are synthetic copy practice rather than the paper's method. About 1 out of 10, as both writers say.

