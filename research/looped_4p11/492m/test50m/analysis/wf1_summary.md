# Workflow 1 (analysis), 27 Nov: what helped, luck and trust, why, gaps

5 agents (4 analysts in parallel, then a summary), read-only, 25 minutes. Full results: `wf1_results.json` (every analyst in full).

## Summary

SUMMARY of the four analyses, checked against the data pack. Read only: nothing was trained, edited or run in Python. I re-counted the analysts' key numbers from models.json and questions.json with node, and they reproduce: the group averages; facts right in at least 3 of the 4 new wordings (4.9-11.4 for all 10 runs without an Engram, 11.6-41.4 for all 21 LoopPack runs with one); people seen 166 times right with no note / right note / wrong note (34.4 / 79.8 / 68.9 without an Engram, 45.4 / 76.0 / 67.1 with); the correlations -0.74 (facts against using a note 100 words earlier) and -0.82 ("how much a right note helps" against the no-note score). I also checked the sink's far-back gain wording by wording: it holds in all 4 wordings at both distances (t50_C_local -> t50_D_local_sink).

EARLIER CLAIMS THAT WERE WRONG. The committee report of 27 Nov said: (1) the Engram's facts gain is not shown when seeds are matched; (2) the Engram lowers reading back in 8 of 8 numbers; (3) look back raises reading back at 400 by 8-10 points. Those came from the old quiz. On the new tests: (1) facts rise in 4 of 4 same-seed comparisons (+7.5 to +18.5); (2) far-back with an Engram is +7.1, -2.8, 0.0, -3.9, so no harm is shown; (3) look back alone does nothing for far-back (-4.8, +2.7, -4.0, +6.3); the gain belongs to the sink.

HOW GAPS ARE SIZED. "Luck" is how far the same design moves when only the seed changes (6 seed pairs). One same-seed comparison counts only if the gap is at least: facts 19 points (9 between designs without an Engram, 26 between Engram designs), far-back 16, confident made-up answers 5.3, never-seen people right with a note 10, right with the right note 12.7, loss 0.0017. A smaller gap counts only when several comparisons agree. These sizes rest on 3 + 3 pairs and could be 0.6 to 2.2 times off. The two analysts' luck units differ only by definition (gap between two seeds = 1.41 x per-run luck); the thresholds are the same.

WHAT HELPED MOST.
1. The Engram: the biggest help on facts (it makes stored facts reachable from new ways of asking; it does not store more) and a clear help on confident made-up answers. Costs: weaker use of a note 100 words earlier (cause not yet separated from the sink), and runs that swing about 3 times more between seeds.
2. The sink together with local look back: the one clear help for far-back (+17.8, all 4 wordings), and it removes the facts cost of look back alone.
3. A dense feed-forward instead of 16 experts (every word piece uses the whole feed-forward part instead of 4 of 16 small ones): the strongest lead for using a note and for made-up answers, but from one run that had no sink and no Engram.
4. Inside the Engram family almost nothing is settled beyond luck. A rate of 0.055-0.11 is no worse on facts than 0.022 or less and a little better on made-up answers; the smallest share tested (6.9%) is as good as any; once against every loop is a tie; weight decay, the loop-matched reader, reads in loops 1-2 and 512 against 256 show nothing. 2 key/value sets is a promising single run.
5. The two weakest abilities are not caused by any part. No model has learned to read a note (never-seen people right with a note: 10-23% in all 30 expert runs, guessing 6.25), because the training text never shows an answer sitting in the text in front. And which wordings reach a fact flips between seeds. Both are data problems; data fixes cost no size and carry to the 500M.
6. Steadiness: all 3 seed pairs without an Engram pass the two-seed test, all 3 Engram pairs do not. Lowering the Engram rate ten times and adding weight decay did not remove the swing.

WHERE THE ANALYSTS DISAGREED, AND WHAT I FOUND.
- "The Engram raises facts" against "the Engram does not store more": both hold. The facts score in new wordings rises; with a training-style sentence in front the two groups know the same (68.9 against 67.1).
- Base for tonight's dense and notes runs. The gaps analyst chose Engram 11.8%, rate 0.11 for its "steadiest facts". That design is not steady (far-back 400 moved 27.1 between seeds), and its seed 1 is the weakest of all 32 runs on note use (right with the note 48.8, made worse 4.6), so any change would look like a gain there. I use Engram 9.8%, rate 0.11: typical on note numbers, the same Engram table (8,599 rows) as 6 other seed-1 runs and 3 seed-2 runs, and nearer the 500M's 7.0%.
- "Made worse by a right note, per right answer" for Engram 11.8%, rate 0.11 (11.6% and 10.2%) was called a likely real Engram effect. My recount: runs without an Engram range 4.5-12.0% (look back 256 seed 1: 10.5%; look back 512 seed 2: 12.0%). Within luck.
- The notes run as specified would have been lost at the end: nls_lab.py line 230 calls every source's evaluate() before the model is saved, and the inherited facts quiz does not fit the note people. The file below adds an empty evaluate().
- Order of the control: I put seed 1 first. It is matched against 14 Engram runs and gives a second clean sink pair and a 256-against-512 pair; seed 2 is matched against 3.
- Sink size: 156 weights at 50M, 440 at the 500M. Both analysts were right.

TONIGHT: 6 runs in order, one at a time, watchdog on (details in extra_runs): the control (look back 512 + sink, no Engram) on seeds 1 and 2; dense + sink + Engram; notes in the training text; 2 key/value sets seed 2; loop-matched seed 2. About 4.5 hours; the dense run may take up to about 55 minutes.

Optional free step, scoring only (about 14 minutes a model, when no run is training): python -P research/492m/test50m/evals2.py t50_sink512_engram_share98_lr10 t50_sink512_engram_share98_lr10_s2 --engram-off. It shows whether the Engram overrides a working reading skill at quiz time. Leave the loop-matched model out: evals2.py lines 294-299 switch off arch.Engram.forward only, and loopslot5.py lines 831-843 read the table directly in loops 2-4.

Files: D:/Code_secondary/llm-demo/research/492m/test50m/analysis/pack (metrics.md, results_table.md, seed_pairs.md, models.json, questions.json), D:/Code_secondary/llm-demo/research/nls/nls_lab.py, D:/Code_secondary/llm-demo/research/nls/facts.py, D:/Code_secondary/llm-demo/research/nls/mech/loopslot5.py, D:/Code_secondary/llm-demo/research/492m/LOOPED_4P11_DESIGN.md.

## What helped, part by part

| Part or setting | Helps | Hurts | Size against luck | Steady / carries to 500M | How sure |
|---|---|---|---|---|---|
| The Engram (a lookup table keyed on the last 2-3 word pieces; 6.9-13.7% of the size count, taken out of the experts) | Facts in new wordings: up in 4 of 4 same-seed comparisons (+16.1 and +18.5 on whole text seed 2, t50_B2_s2 -> t50_whole_engram_once / t50_whole_engram_loops; +7.5 and +16.1 on look back 256 + sink seed 1, t50_D_local_sink -> t50_sink_engram_once / t50_sink_engram_loops). Facts right in at least 3 of the 4 new wordings: 11.6-41.4 for all 21 LoopPack runs with an Engram, 4.9-11.4 for all 10 runs without. Confident made-up answers: lower in 4 of 4 (-2.2 to -8.6); 29.1 on average against 36.0 for expert runs without. Rare facts 12.0 against 9.1 on average. It does not store more: with a training-style sentence about the person in front, people seen 166 times are right 68.9% without and 67.1% with an Engram, while the bare question gets 34.4% against 45.4%. The gain is reach from new ways of asking. | Using a note 100 words earlier: lower in 4 of 4 (26.7 -> 10.6 / 10.9; 11.6 -> 6.0 / 4.9); 9.8 against 22.2 on average. But 19 of the 20 sink runs also have an Engram, and this number is bent by the test bed (a training row is all facts or all book text). Steadiness: per-run luck on facts 9.1 with an Engram against 3.2 without; far-back 400: 12.1 against 3.0. A right note making a right answer wrong: 2.6 against 1.8 per 100, within luck. File at least 14% bigger. Far-back: no harm shown (+7.1, -2.8, 0.0, -3.9). | Each single facts gain (7.5-18.5) is under the 19 points one comparison needs, but 4 of 4 agree and the two groups do not overlap on facts right in 3 of 4 wordings: beyond luck. Made-up answers: group gap 6.9 against a per-run luck of 1.9: beyond luck. The far-note cost is beyond luck only as a group gap, and its cause (Engram or sink) is open until tonight's control. | steady: no. None of the 3 Engram seed pairs passes the two-seed test (facts moved 20.4 for Engram 9.8% rate 0.11; far-back moved 15.8 for Engram 11.8% rate 0.11; facts moved 9.0 for Engram 9.8% rate 0.011 + weight decay); all 3 pairs without an Engram pass. What moves is which wordings work, not what is stored (right with a right note 58.6 against 63.1 in the pair whose facts moved 20.4). carries to 500M: likely in direction. It is existing practice (DeepSeek's Engram, arXiv 2601.07372, reported up to 27B at equal size, as cited in the pack), and the plan already has 7.0%. It cannot be measured there with this quiz (no made-up people), the rows are about 2.6 times more crowded, and whether the swings shrink at 160 pieces per weight is unknown. | high |
| The sink (one learned 'look at nothing' score per head and layer), used with local look back | Far-back +17.8 in the one clean pair (look back 256, seed 1, t50_C_local 43.0 -> t50_D_local_sink 60.8; +20.3 at 100 back, +15.2 at 400), up in all 4 wordings at both distances. Facts +5.1 (19.1 -> 24.2), which removes the facts cost of look back alone; 24.2 is the best of all runs without an Engram. Against whole text: far-back +13.0, loss -0.0059. All 20 sink runs average 55.8 on far-back against 46.5 for the 11 LoopPack runs without (not matched: 19 of the 20 also have an Engram). | Possibly loose reading of a note: note 100 words earlier 22.9 -> 11.6, never-seen people with the far note 27.3 -> 15.9, never-seen people with the note just before 19.5 -> 12.0. One pair, each number within luck on its own. The likely reason is in the code (arch.py line 313: a head that finds only a weak match writes almost nothing), so exact repeats pass and loose matches are cut. | Far-back +17.8 just clears the 16 points one comparison needs, and it holds in 8 of 8 wording-and-distance cells: beyond luck. Facts +5.1 is within luck. The note costs are one pair, within luck. | steady: unknown. No seed pair exists with a sink and no Engram; tonight's control gives one, plus two more sink pairs at look back 512. carries to 500M: likely. It is existing practice (a learned sink or off-by-one softmax: StreamingLLM, arXiv 2309.17453). The reason is general: a local layer cannot see the first piece, so it needs a 'nothing' spot. It matters less in the first 25B pieces, where texts are 1,024 long and equal the look back (plan line 61), and more in the 4,096 phase. Cost: 440 weights at the 500M. | medium |
| Local look back (256 or 512) without the sink | Loss: lower in 4 of 4 same-seed comparisons against whole text (-0.0016 to -0.0038). GPU memory 3.9-4.1 GB against 6.4-6.8 GB. | Facts: lower in 4 of 4 (-3.1, -8.8, -3.4, -6.1). Far-back is not helped (-4.8, +2.7, -4.0, +6.3). | Each facts drop is under the 9 points one comparison needs, but 4 of 4 agree. Three of the four loss gains pass 0.0017. | steady: yes, on the two-seed test (both look back pairs pass), but at a low facts level. carries to 500M: yes as a pair with the sink. Local layers plus a few whole-text layers is existing practice (Gemma 3, arXiv 2503.19786). Never use it without the sink. | medium |
| Dense feed-forward instead of 16 experts with 4 used (same size count; whole text, no sink, no Engram, seed 1) | Using a note: never-seen people right with the note 31.8 against 16.6 and 16.8 for the two expert runs (t50_A_dense against t50_B2_new and t50_B_experts), and against at most 23.4 in all 31 other runs. Right with the right note 73.8 and note 100 words earlier 44.1 are also the best of all 32. Confident made-up answers 27.9 against 38.2 and 35.1, below all 9 expert runs without an Engram (32.8-41.4). Confidence on never-seen people 0.406 against 0.469 and 0.453. Loss 0.7174 against 0.7305 and 0.7324. | Facts 19.1 against 22.2 and 22.4, and far-back 42.3 against 47.8 and 47.0: both within luck. It copies a wrong note more (26.4% against 10.4%; 35.6% for never-seen people): reading works in both directions. About 4 times the feed-forward work per word piece. | Never-seen people with the note +15 (needs 10), confident made-up answers -7.3 to -10.4 (needs 5.3), confidence -0.047 to -0.063 (needs 0.033), loss -0.013 (needs 0.0017): all beyond luck for one comparison, and two expert runs agree. Still only one dense run. | steady: unknown. One run, one seed, never combined with the sink or an Engram; tonight's run 3 tests that. carries to 500M: uncertain. The direction has published support (Jelassi et al., 'Mixture of Parrots', arXiv 2410.19034: more experts add memorisation, not reasoning), but the 500M's training cost (34.6% of the plain 492M, plan line 110) depends on using 1 expert in 4. A dense 500M would undo that; the practical form would be more experts used per word piece, which is untested. Choosing dense or experts is existing practice. | medium |
| Engram rate (0.011 to 0.11, written as an absolute number) | A higher rate gives fewer confident made-up answers in 6 of 6 seed-1 steps without decay (Engram 6.9%: 35.0 -> 29.6 -> 28.1; Engram 9.8%: 31.0 -> 29.0 -> 28.1 -> 25.8; Engram 11.8%: 31.5 -> 28.9) and lower loss (0.7229 against 0.7253 in the committee report). Rates of 0.055-0.11 average 36.2 on facts against 29.2 for the 4 runs at 0.022 or less. | Nothing measured at 0.055-0.11. Rates of 0.022 or less probably cost facts. | Made-up answers: each step is within luck, but the order holds in 6 of 6. On two-seed means the picture is weaker: Engram 9.8% rate 0.11 has 26.5, rate 0.011 + weight decay 27.9. Facts: the 7-point group gap is about 1.3 standard errors, and within 0.055-0.11 the facts are unordered (30.9, 43.2, 33.2, 45.6): luck. | steady: no setting is. Both rate-0.11 pairs fail the two-seed test; rate 0.011 + weight decay moved 9.0 on facts, at the limit. carries to 500M: write the rate as a number, not as a multiple of the main rate, which falls with width (committee section 4). Sweep it again there: each Engram row gets about 10 times more updates over 80B pieces (the what-helped analyst's arithmetic, not checked by me). | medium |
| Engram share (6.9, 9.8, 11.8, 13.7% of the size count) | A bigger share: nothing measured. Facts steps at a fixed rate and seed: -13.3, +18.1, +4.5, -7.1, +11.2, +3.2. Far-back steps are mixed too. | A bigger share gives slightly more confident made-up answers in 6 of 6 steps (+0.3 to +3.4) and a bigger file (37.4 -> about 42 MB), and it takes width from the experts. | All within luck step by step; only the made-up-answers direction repeats (6 of 6). | steady: not affected by share. Engram 11.8% kept facts (38.5 and 36.4) but moved 27.1 on far-back 400. carries to 500M: the share carries by arithmetic. Nothing here argues for more than the plan's 7.0%; the 50M runs cannot find the best share for the 500M's more crowded table. | medium |
| Engram reads: once, in loops 1-2, or in every loop | Every loop against once: facts +2.4 (whole text, seed 2) and +8.6 (look back 256 + sink, seed 1). | Every loop against once: confident made-up answers +1.8 and +5.9; far-back -9.9 and -3.9. Right with the right note is unchanged (66.1 -> 63.6; 56.9 -> 58.1). Reads in loops 1-2 sits between (facts -4.2, far-back +8.4 against every loop). | All within luck except one made-up-answers gap (5.9 against the 5.3 needed). The direction repeats in 2 of 2. | steady: unknown, no seed pair differs only in this. carries to 500M: uncertain. The reads in loops 2-4 switch on late with the loop schedule (25 / 50 / 75%), which may act differently over 80B pieces. A tie today. | low |
| Loop-matched Engram (a reader per loop over the shared table; the Engram learns at rate 0.022 with decay 0.075 on the loops' schedules; size count 50,086,556, +2.4%) | Asked in training words: 68.1 at 166 sightings, the highest of all 32 runs (minor in real use). Right with the right note 64.6, the highest of the 21 Engram LoopPack runs. Loss 0.7236. | Nothing measured beyond luck. Facts are strong only for some ways of asking (42.5 / 18.8 / 22.1 / 41.4 over the 4 new wordings; facts right in 3 of 4 wordings 20.5 against a median near 26 for Engram runs). It uses most of the allowed extra size. | Against its seed-1 neighbours at the same share: facts 31.2 against 23.7 (rate 0.011 + weight decay), 30.9 (rate 0.055), 45.6 (rate 0.11); confident made-up answers 28.2 against 29.6, 31.0, 25.8. All within luck. Its lead on the old facts quiz (56.4) came from that quiz's single wording. | steady: unknown, one seed; tonight's run 6 gives the second. carries to 500M: nothing measured says so. It is tied to LoopPack's loop schedule, and its rate must be written as a number. A reader per loop over one shared table appears to be new (no paper found by the analysts), but new is not yet better. | medium |
| Weight decay 0.15 on the Engram tables at rate 0.011 (Engram 9.8%, two seeds) | Nothing beyond luck. Against rate 0.011 without decay (Engram 6.9%, seed 1): confident made-up answers 35.0 -> 29.6, but the share changes too. | Facts are a little lower than rate 0.11 without decay on two-seed means (28.2 against 35.4): the low-rate cost, within luck. | Within luck on every number that matters. | steady: no. Facts moved 9.0 between seeds (23.7 and 32.7), at the 9-point limit, and a right note made a right answer wrong went 1.4 -> 4.0. The tested fix for the swing did not work. carries to 500M: not reliably; decay on a lookup table depends on how many updates each row gets, which is about 10 times more there. | low |
| 2 key/value sets instead of 3 (the freed room moved to the experts, 64 -> 67 wide; Engram 9.5%) | One run (t50_sink512_engram_kv2, seed 1) against Engram 9.8% rate 0.055: confident made-up answers 31.0 -> 25.8; confidence on never-seen people 0.423 -> 0.389, the lowest of all 32 runs; far-back 52.5 -> 65.0, the highest of all 32 (far-back 400: 29.6 -> 52.4); facts 30.9 -> 32.6. | Nothing measured. | Confidence on never-seen people -0.034 just passes the 0.033 needed; confident made-up answers -5.2 is just under 5.3; far-back +12.5 is under 16. Three settings changed at once, and the top of a table of single runs is inflated by luck. | steady: unknown, one seed; tonight's run 5 gives the second. carries to 500M: plausible and cheap. Shared key/value sets are existing practice (GQA, arXiv 2305.13245); the plan has 10 sets for 20 heads, so the same step there would be fewer sets. The gain on made-up answers is unproven. | low |
| Look back 512 instead of 256 | Nothing shown. | Without the sink, confident made-up answers rise on both seeds (+6.3 and +7.6); with sink + Engram they do not (-2.3). Loss is slightly worse in 3 of 3 (+0.0004 to +0.0025). With sink + Engram 6.9%, far-back 400 is 43.7 at 256 against 26.5 at 512, within Engram luck. | Only the made-up-answers rise without the sink passes the 5.3 needed, twice. Everything else is within luck. | steady: both look back pairs without a sink pass the two-seed test. carries to 500M: the plan itself says the test runs should use 256, the same quarter of the text as the 500M's 1,024 of 4,096 (plan line 132). All recent runs use 512, a half. Nothing measured supports 512. | low |
| Exact copies of the biggest weights (0.07% kept unrounded) | Loss -0.0039. | Facts -3.5 and never-seen people with the note -6.2 (t50_B2_new -> t50_G_exact), both within luck. | Only the loss gain is beyond luck. | steady: unknown, one run. carries to 500M: unknown and not worth testing; the owner already took exact copies out. | medium |
| LoopPack's packing against plain storage (the pico-style plain design, seed 2, same size count but about 2.3-2.6 times the file: about 98 MB against 37-42 MB) | The plain design leads on facts (43.7, the best seed-2 run; LoopPack seed-2 runs with an Engram have 25.2-39.7), on rare facts (19.3, the best of all 32; next 14.8) and on loss (0.7024 against 0.7218-0.7262 for the Engram LoopPack runs at look back 512 + sink). | The plain design is worse on confident made-up answers (33.6 against 26.2-31.2 for seed-2 LoopPack runs with an Engram), reads notes least of all (never-seen people with the note 13.1, note 100 words earlier 5.0) and is weak on far-back 400 (26.5; it has no sink). | Loss is 12 times the 0.0017 needed. Rare facts +4.5 is just at the 4.5 needed. The facts lead is within luck. One run, about 8 settings different, so no single cause is shown. | steady: unknown, one seed. carries to 500M: the bits argument carries (a looped weight is about 4 bits per loop at any size), so rare facts and loss are where the packing costs. The gap should shrink at 160 pieces per weight, which is reasoning and not measured. The two have never been compared at equal file size. | medium |

## Ranking by real-use value

By value in real use (facts, confident made-up answers, using a note and far-back matter most), with steadiness and carrying to the 500M counted:

1. The Engram, kept. The biggest gain on facts in new wordings (4 of 4 matched comparisons; no overlap on facts right in 3 of 4 wordings) and a clear gain on confident made-up answers (29.1 against 36.0). Carries (existing practice at large size). Price: less steady between seeds, weaker use of a far note (cause still open), a bigger file.
2. The sink together with local look back. The one clear gain on far-back (+17.8, all 4 wordings) and it restores the facts that look back alone costs. A few hundred weights. Carries. Never look back without it.
3. Dense feed-forward, or more experts used per word piece. The strongest lead for using a note (31.8 against at most 23.4) and for made-up answers (27.9 against 32.8-41.4 without an Engram). One run, never tried in the chosen design; uncertain at the 500M and it costs training work. High value if tonight's run confirms it.
4. Engram rate of 0.055-0.11 written as a number. A small, repeated gain on made-up answers and loss; no facts cost. Rates of 0.022 or less probably cost facts.
5. The smallest Engram share (about 7%). As good as any bigger share on everything measured, slightly fewer confident made-up answers, a smaller file, and it is the 500M plan's share.
6. 2 key/value sets. A promising single run (lowest confidence on never-seen people, highest far-back); needs its second seed.
7. Engram once against every loop: a tie (a few facts against made-up answers and far-back).
8. Nothing shown beyond luck: the loop-matched reader, weight decay on the Engram at a low rate, reads in loops 1-2, look back 512 against 256, exact copies.
9. Hurts: look back without the sink (facts, 4 of 4); an Engram rate of 0.022 or less (facts); a bigger Engram share (file, slightly more confident made-up answers).

Outside the ranking, because untested: the training text itself. The mechanism evidence says it is the biggest lever left for the two weakest abilities (reading a note; facts that hold across wordings and seeds), it costs no size, and it carries to the 500M.

## Still unsure

- Whether the Engram, the sink, or both weaken the use of a note 100 words earlier. No run of look back 512 + sink without an Engram exists; the only sink run without an Engram (look back 256, seed 1) is itself low (11.6 against 22.9 without the sink). Tonight's runs 1-2 answer this.
- How big the Engram's facts gain is in the chosen design (512 + sink) at matched seeds. Shown at whole text and at 256 + sink; the lowest Engram run at 512 + sink (23.7) is level with the highest run without an Engram (24.2). Runs 1-2.
- Whether the dense lead on note use and made-up answers survives the sink and an Engram, a second seed, and the 500M. One run so far. Whether more experts used per word piece (for example 8 of 16) keeps most of it at a cost the 500M can pay is untested.
- No Engram design passes the two-seed steadiness test, and the tested fix (rate 0.011 + weight decay) did not help. Whether the swing shrinks with longer training (160 against 5.4 pieces per weight) or with several wordings per fact in the training text is reasoning, not measured.
- The luck sizes rest on 3 seed pairs with an Engram and 3 without; the true values could be 0.6 to 2.2 times the figures used. No design has a third seed.
- Three note numbers are weaker judges than they look. 'How much a right note helps' mostly measures how little the model knew without the note (correlation -0.82). 'Right note made a right answer wrong' happens on 1-5% of questions with a luck of 1.1, so it can only be a floor. 'Note 100 words earlier' and '100 words of other text, no note' are bent by the test bed: a training row is all fact documents or all book text (nls_lab.py lines 126-134), so after book text every one of the 32 models is at guessing (4.6-8.3). The note test also uses one way of asking only.
- Whether notes in the training text teach reading, and what that does to facts and to following a wrong note. Untested until tonight's run 4; a null result at one dose and one wording family would not close the question.
- 2 key/value sets, the loop-matched reader, and Engram once against every loop: each rests on one run or on gaps within luck.
- The single best runs are inflated by luck. Engram 9.8% rate 0.11 seed 1 is the top of 32 on facts (45.6) and its seed 2 has 25.2; the 2-key/value-set run is the top on far-back and on confidence on never-seen people from one seed.
- LoopPack against the plain design at equal file size was never run; the present comparison gives the plain design about 2.3-2.6 times the stored bits, on one seed, with about 8 settings different.
- Engram-off scoring was never run (no engram_off records in evals2.jsonl), so it is unknown whether the Engram overrides a working reading skill at quiz time. For the loop-matched model the switch is incomplete (evals2.py lines 294-299 against loopslot5.py lines 831-843).
- Look back 256 or 512: the 500M plan's own proportion is 256 (plan line 132); all recent runs use 512; no seed pair with sink and Engram at 256.
- At the 500M: the best Engram rate (each row gets about 10 times more updates), the best share for a more crowded table, and how to measure facts at all (the 500M text has no made-up people). A 120M check with and without an Engram is the last size where the quiz works.
- Far-back at 900 is at guessing for every model (6.5-16.4), so nothing here shows what the whole-text layers do at the 500M's 4,096-piece texts.
- Citations: I did not re-read the papers. The figures quoted are the analysts' and the pack's (papers.md says its four were read in the papers themselves).

## Extra runs asked for (run tonight)

### 1. t50_sink512_noengram (seed 1)

**Change:** Copy research/492m/test50m/run_D.json to research/492m/test50m/run_sink512_noengram.json. Change only: top-level "name": "t50_sink512_noengram"; in config: "save": "t50_sink512_noengram", "local_window": 512. Everything else stays ("seed": 1, "ffn": 1184, "experts": 16, "expert_k": 4, "attn_sink": true, "global_layers": [6, 12, 18, 24, 25], no engram keys). No code change. Size count 48,906,880 (the same as run_D). About 36 minutes training + 7 scoring.

**Why:** The one missing cell, asked for by three analysts and the committee: the look back all recent runs use, with the sink, without an Engram. On seed 1 it is matched against 14 Engram runs at 512 + sink, against look back 512 without the sink (t50_C2_local512: a second clean sink pair) and against look back 256 + sink (t50_D_local_sink: 256 against 512 with the sink). How to read it: (a) far-back of 55 or more against 43.8 without the sink confirms the sink at 512. (b) Never-seen people with a note 100 words earlier near 16 (as 256 + sink: 15.9) means the sink trims far-note reading and the Engram is cleared; near 24 (as 512 without the sink: 24.4) means the Engram does it (the 14 Engram runs average 13.9). (c) Facts of 19-24 put the Engram's gain in this design at about +12 (the 14 Engram runs average 35.5). (d) Confident made-up answers of 30 or below would mean the Engram's gain there is not shown in this design (Engram runs average 29.3, runs without 35.8); a rise of 5 or more over 256 + sink (34.6) would repeat the cost of 512 seen without the sink. Carries: the sink and the Engram are both in the 500M plan; this run says what each one costs.

### 2. t50_sink512_noengram_s2 (seed 2)

**Change:** The run 1 plan with, in config, "seed": 2 and "save": "t50_sink512_noengram_s2", and top-level "name": "t50_sink512_noengram_s2"; file research/492m/test50m/run_sink512_noengram_s2.json. Nothing else. Size count 48,906,880.

**Why:** The control's second seed. Matched against the 3 seed-2 Engram runs at 512 + sink (facts 25.2, 36.4, 32.7; note 100 words earlier 24.6, 21.4, 8.6) and against look back 512 without the sink, seed 2 (t50_C2_s2: a third sink pair). It also gives the control its own seed pair. It is steady if the two seeds differ by under 9 on facts, 11 on far-back, 14 on right with the right note and 6 on confident made-up answers; all 3 existing pairs without an Engram pass that test. A steady control is the reference every Engram gap is then judged against, by the worst seed. If far-back at 100 differs by more than 15 between the two seeds, the control is itself unsteady (the committee's stop rule) and the sink's gain has to be restated.

### 3. t50_sink512_engram_share98_lr10_dense (seed 1)

**Change:** Copy research/492m/test50m/run_sink512_engram_share98_lr10.json to research/492m/test50m/run_sink512_engram_share98_lr10_dense.json. In config delete the two keys "experts": 16 and "expert_k": 4 (run_A.json, the dense run, has neither). Set top-level "name" and config "save" to "t50_sink512_engram_share98_lr10_dense". Everything else stays: "ffn": 1024, "seed": 1, "local_window": 512, "attn_sink": true, "engram": [1], "engram_slots": 8599, "engram_hashes": 4, "engram_dim": 64, "engram_lr": 10.0, args "engram_loops": true. No code change (loopslot5.py guards its expert code with 'if c.experts', lines 506 and 694). Size count about 48.74M (-0.3%: the 26 expert pickers of 384 x 16 go). Dense with an Engram is a new combination: if the model fails to build in the first minute, skip to the next run. Dense took 57.7 minutes before the speed fixes, so allow up to about 55.

**Why:** Do the 16 experts cause the weak note use and the higher confident made-up answers in the chosen design? The one dense run had no sink and no Engram. Judge it against the 7 seed-1 runs with the same Engram table (9.5-9.8%), not against its one partner, which is the luckiest run on facts. Their ranges: never-seen people right with the note 13.0-19.6, right with the right note 58.6-64.6, confident made-up answers 25.8-31.0, facts 23.7-45.6. Clear gain: never-seen people with the note of 28 or more and right with the right note of 71 or more. Then the experts cost note use here too, and the next test is more experts used per word piece ("expert_k": 8), because a dense 500M would undo the plan's 1-in-4 saving. No gain: the whole-text result does not survive sink + Engram, and the idea is dropped. A facts cost shows only below about 24. Rare facts of 17 or more and loss of 0.715 or less would say that the plain design's lead is mostly 'dense'. Also watch 'copies a wrong note' (partner 10.1): dense read wrong notes more too. Carries: the direction has published support (arXiv 2410.19034); the cost at the 500M is the catch.

### 4. t50_sink512_engram_share98_lr10_notes (seed 1)

**Change:** ONE NEW FILE, research/nls/mech/notes.py (no other code change: nls_lab.py lines 118-120 load any mix name from research/nls/mech/<name>.py and use its Source class). Exact contents:

# Notes in front of a fact (27 Nov; the smallest form of search-native pretraining, arXiv 2611.26809).
# One document: a fact about a made-up person, then 0-6 sentences about other people, then the same fact again in
# other training words. Every value is drawn fresh for its document, so memory cannot know it: only reading the
# earlier sentence gives it. The people are never the quiz's people; nothing counts as a sighting.
import numpy as np

import facts


class Source(facts.FactSource):
    def __init__(self, tok, ctx, seed=0):
        self.f, self.ctx, self.encode = facts.Facts(3000, 0, seed=777), ctx, facts.tokenizer(tok)
        quiz = set(facts.Facts(6000, 1000).names)   # the quiz's people (FactSource's defaults)
        self.pool = [i for i, n in enumerate(self.f.names) if n not in quiz]
        self.rng = np.random.default_rng(seed + 500)
        self.seen = np.zeros((len(self.f.names), 4), dtype=np.int32)
        self.passes = 0
        self._deal()

    def _line(self, i, attr=None, value=None, skip=None):
        # a name-first training sentence about person i -> (sentence, kind, value, which wording)
        f, rng = self.f, self.rng
        if attr is None:
            attr = facts.ATTRS[int(rng.integers(4))]
            value = {'town': str(rng.choice(f.towns)), 'year': str(rng.integers(1700, 2000)),
                     'job': str(rng.choice(facts.JOBS)),
                     'book': f'The {rng.choice(facts.ADJ)} {rng.choice(facts.NOUN)}'}[attr]
        forms = facts.TRAIN[attr][0]
        k = int(rng.choice([j for j in range(len(forms)) if j != skip]))
        name = f.full(int(i))
        return forms[k].format(n=name, p=name + "'s", v=value), attr, value, k

    def _deal(self):
        rng, texts, owners = self.rng, [], []
        for i in rng.permutation(self.pool):
            note, attr, value, k = self._line(i)
            others = [self._line(j)[0] for j in rng.choice(self.pool, int(rng.integers(0, 7))) if j != i]
            again = self._line(i, attr, value, skip=k)[0]
            texts.append(' ' + ' '.join([note] + others + [again]) + '\n\n')
            owners.append(int(i))
        ids = self.encode(texts)
        self.docs = [(i, [], np.asarray(t, dtype=np.int64), len(t) - 1) for i, t in zip(owners, ids)]
        self.cursor, self.passes = 0, self.passes + 1

    def evaluate(self, model, device, batch=256):
        return {}   # needed: nls_lab.py line 230 calls this before the model is saved; the facts quiz does not fit these people

PLAN: copy research/492m/test50m/run_sink512_engram_share98_lr10.json to run_sink512_engram_share98_lr10_notes.json; in config set "mix": {"facts": 0.1, "notes": 0.05} and "save": "t50_sink512_engram_share98_lr10_notes"; top-level "name" the same; "seed": 1 stays. Size count unchanged.

CHECK ON THE CPU FIRST (when no other Python runs), from D:/Code_secondary/llm-demo: python -P -c "import sys; sys.path[:0]=['research/nls','research/nls/mech','research']; import notes; s=notes.Source('bpe4096',1024,seed=1); print(len(s.pool), len(s.docs), s.next(2).shape)". It must print about 3000, about 3000 and (2, 1025). If it fails, skip this run.

Side effects to report with the result: book text falls from 90% to about 85.5% of rows; the note rows overwrite about 5% of the fact rows after they were counted (166 sightings become about 158); the second random draw per batch shifts which rows are fact rows, so the run is not matched row for row with its seed-1 partner (compare with the family ranges).

**Why:** The why analyst's central finding: no model has learned to read a note (never-seen people right with a note: 10-23% in all 30 expert runs), because training never shows an answer in the text in front. This is the only run that tests the data lever, which costs no size and carries to the 500M as an idea (search-native pretraining, papers.md; close to Toolformer, so not new). I use a 5% share, not the gaps analyst's 3%, so that a null result is less likely to mean 'too little practice'. Reads: never-seen people right with the note of 35 or more (above the dense run's 31.8 and every other run) with 'right note made a right answer wrong' at 1.5 or below means reading can be taught by data. If the 16-name far-back also rises above the family's 47.0-65.0, the skill is general. Under 24 means no transfer at this dose with training wordings only: try varied wordings in the restatement before blaming the architecture. Facts below about 24 would be a cost. Expected catch: 'copies a wrong note' rises (partner: 10.1; never-seen people 15.1). This run only tests; whether the model should follow a note against its own memory is a behaviour choice the owner must make before it enters any design.

### 5. t50_sink512_engram_kv2_s2 (seed 2)

**Change:** Copy research/492m/test50m/run_sink512_engram_kv2.json to run_sink512_engram_kv2_s2.json. In config set "seed": 2 and "save": "t50_sink512_engram_kv2_s2"; top-level "name" the same. Nothing else ("kv_heads": 2, "ffn": 1072, "engram_slots": 8293, no engram_lr key, so rate 0.055). No code change. Size count unchanged from its seed 1 (about 48.9M).

**Why:** The second seed for the most promising single run: 2 key/value sets, seed 1, has the lowest confidence on never-seen people of all 32 runs (0.389), tied-lowest confident made-up answers (25.8) and the highest far-back (65.0), at no facts cost (32.6). The top of a table of single runs is inflated by luck, so it does not count yet. Against the 3 seed-2 Engram runs at 512 + sink (confident made-up answers 26.2-29.0, confidence 0.397-0.415, far-back 47.3-57.1, facts 25.2-36.4): if seed 2 has confident made-up answers of 28 or below, confidence of 0.40 or below, far-back of 55 or more and facts of 25 or more, two seeds agree and 2 key/value sets goes into the design. Confident made-up answers of 31 or more, or far-back under 50, means seed 1 was luck. Carries: sharing key/value sets is existing practice at every size (GQA), cheap and safe; the 500M's matching step would be fewer than its 10 sets.

### 6. t50_sink512_engram_share98_loopmatched_s2 (seed 2)

**Change:** Copy research/492m/test50m/run_sink512_engram_share98_loopmatched.json to run_sink512_engram_share98_loopmatched_s2.json. In config set "seed": 2 and "save": "t50_sink512_engram_share98_loopmatched_s2"; top-level "name" the same. Nothing else (args "engram_readers": true, "engram_lr": 2.0, "engram_decay": true, "ffn": 1024, "engram_slots": 8599). No code change. Size count 50,086,556 (+2.4%, inside the allowed few percent).

**Why:** The owner's newest design has one seed, and on that seed nothing separates it from its neighbours beyond luck (facts 31.2, confident made-up answers 28.2, right with the right note 64.6, far-back 56.3). The open question is steadiness: all 3 existing Engram seed pairs fail the two-seed test. It passes if seed 2 is within 9 of 31.2 on facts, 11 of 56.3 on far-back, 14 of 64.6 on right with the right note and 6 of 28.2 on confident made-up answers, with 'right note made a right answer wrong' at 3 or below. Pass: the first Engram design that is steady on two seeds, so a candidate for the design workflow and a reason for its extra 2.4%. Fail: learning the Engram on the loops' schedule does not fix the swing, and the extra size is not earned. Compare also with tonight's control on seed 2 and with Engram 9.8% rate 0.11 seed 2 (facts 25.2). Carries: the readers would exist at the 500M as they are, but the rate 0.022 must be written as a number, because engram_lr is a multiple of the main rate, which falls with width.

## Design hints for workflow 2

- Keep, as measured: LoopPack's core (the loop schedule and the 2x per-loop rate are settled), local look back always together with the sink, and an Engram taken out of the experts. Those three carry to the 500M and are all existing practice; what is the owner's own is the packing.
- Engram settings that cost nothing measured: share near the 500M plan's 7.0% (no bigger share helped), rate 0.055-0.11 written as an absolute number, no weight decay on the tables. Do not spend more runs tuning share, rate or decay for steadiness: the data cannot tell them apart and the tested fix did not work.
- Do not spend size on parts that showed nothing: an Engram share above about 10%, exact copies, and the loop-matched reader unless tonight's seed 2 passes the steadiness test. If the size goes up a few percent, the measured candidates for it are the feed-forward part (dense or wider experts), not the Engram.
- Trade-off 1, experts against reading: 16 experts with 4 used give the 500M its training saving (34.6% of the plain 492M); the one dense run reads notes about twice as well and gives fewer confident made-up answers. After tonight's run 3 the design must choose between 4 of 16, more experts used per word piece, or dense, and say what it costs at the 500M.
- Trade-off 2, memory against reading: across all 32 runs, the more a run answers from its weights, the less it uses the text in front (correlation -0.74). Experts, the Engram, Engram reads in every loop and the sink all push toward memory. No setting is best at both ends at 50M; the design should break the trade with the training text, not with another setting.
- The training text is part of the design. Three data changes target the weakest points, cost no size and carry to the 500M: (a) notes in front of a share of the fact documents, so reading a note is practised (tonight's run 4); (b) several wordings and question forms per fact, so reaching a fact no longer depends on a lucky run (this changes what the 'new wordings' quiz means, so the baseline must be re-run with it); (c) fact documents placed inside ordinary book rows, so the fact memory is not tied to all-fact rows.
- A behaviour choice for the owner before any note-trained design: a model that reads notes also follows wrong notes more (the dense run copies a wrong note 26.4% against about 10%; the search-native paper reports the same). The owner's rule covers a right note making an answer worse; what to do when a note and the memory disagree is not yet decided.
- Trade-off 3, facts against steadiness: designs without an Engram are steady on two seeds but hold 19-24 on facts; Engram designs hold about 35 on average and move 9-20 points between seeds. The design should keep the Engram and get steadiness from the data and from more seeds, and must state a floor per ability so a real loss cannot hide inside luck.
- How to judge the design (existing practice, the one-standard-error rule): 3 seeds (1, 2, 3) for any candidate, judged by its worst seed; a facts or far-back gap counts only if it holds in at least 3 of the 4 new wordings; needed gaps with 3 seeds are facts 11 (15 between Engram designs), far-back 9.4, right with the right note 7.3, never-seen people with the note 5.8. From one run trust only loss (0.0017), confident made-up answers (5.3) and confidence on never-seen people (0.033).
- Change the 'using what is in front' part of the dashboard ranking: 'how much a right note helps' rewards models that know less. Use 'right with the right note' and 'never-seen people: right with the note' to rank, and keep 'right note made a right answer wrong' as a floor (no seed above about 3%), not as a ranking number. Show facts with a training-style lead-in (what is stored) next to facts in new wordings (what can be reached).
- Still open for the design to settle with evidence, not by default: Engram read once or in every loop (a tie today; once is simpler, and learned gates per loop as in Model Carving would let training decide); look back 256 or 512 (the 500M plan's own proportion is 256, plan line 132); 2 or 3 key/value sets (after tonight's run 5).
- For the 500M: write every rate as an absolute number and sweep it again there (the main rate falls with width; each Engram row gets about 10 times more updates); restate the far-back distances relative to the look back of 1,024; expect the sink to matter mainly in the 4,096-piece phase; re-measure luck at each size. Because the 500M text has no made-up people, a 120M check of the final design with and without the Engram, at the same pieces per weight, is the last place where facts, made-up answers and the note test can be measured.
- The packing has a known price: against plain storage at the same size count, LoopPack is behind on rare facts (at most 14.8 against 19.3) and on loss. If the design wants rare facts, the room has to come from parts stored at full 16 bits or from finer per-loop changes; a comparison at equal file size has never been run and would say how much of the gap is the packing.

## The four analysts (summaries)

### helped

WHAT HELPED, from the 32 scored 50M models on the new tests. Read only: nothing was trained or changed. I used node to read models.json, questions.json and evals2.jsonl.

How I measured luck. A "luck unit" is the typical gap between two seeds of the same design: the root-mean-square of the seed-2 minus seed-1 differences in seed_pairs.md. The gap is much bigger in designs with an Engram:
- Facts average: 4.5 points without an Engram (3 pairs), 12.9 with one (3 pairs), 9.7 over all 6 pairs.
- Confident made-up answers: 2.7.
- How much a right note just before helps: 13.3.
- Note 100 words earlier: 8.5 without an Engram, 16.3 with one.
- Never-seen people right with the note: 2.7 without, 6.6 with.
- Far-back average: 5.7 without, 10.0 with.
- Far-back 400: 4.3 without, 17.1 with.
- Loss: 0.0008.
Each figure rests on only 3 pairs, so it could be off by a factor of about 2 either way. Most changes were trained once, so a single comparison has to be about 2 luck units before it means much. Where many runs agree, I say so.

Two new checks from questions.json, both less dependent on how a question is worded:
- "Robust facts": the share of person-and-fact pairs answered right in at least 3 of the 4 new wordings. Guessing gives about 0.1%.
- Facts log-probability: how much belief the model puts on the right answer (closer to 0 is better).

Main findings:
1. The Engram is the biggest help on facts, and it also helps made-up answers.
   - In all 4 same-seed comparisons where only the Engram was added, facts rose: +16.1, +18.5, +7.5, +16.1.
   - Every one of the 21 LoopPack runs with an Engram is above all 10 runs without one, on both robust facts (11.6-41.4 vs 4.9-11.4) and facts log-probability.
   - Confident made-up answers fell 4 of 4 times (29.1 vs 36.0 averaged over all runs).
   - Earlier the committee said the Engram's facts gain was "NOT shown when seeds are matched". That came from the old quiz, and the new tests overturn it.
   - The committee also said the Engram lowers reading back (far-back) in 8 of 8 numbers. On the new far-back test this is not shown: +7.0, -2.9, 0.0, -3.9.
   - Costs: it is weaker at using a note 100 words back (4 of 4 lower; 9.8 vs 22.2 averaged over all runs). A right note turns a right answer wrong slightly more often (4 of 4, each within luck). Runs swing about 3 times more between seeds.
2. The sink is the one clear help for far-back: +17.8 (3.1 luck units). It also removes the facts cost of local look back. Local look back alone costs facts (4 of 4 lower) and does not help far-back on the new test.
3. A dense feed-forward instead of 16 experts (one run, same size count) is much better at using a note. Never-seen people right with the note: 31.8, against at most 23.4 in all 31 other runs. It is also better on made-up answers (27.9 vs 32.8-41.4 for every expert run without an Engram) and on loss. It is no worse on facts beyond luck.
4. Inside the Engram family, settings mostly do not matter beyond luck:
   - Engram share (6.9-13.7%) has no effect on facts or far-back. More share gives slightly more confident made-up answers (6 of 6 steps).
   - A higher Engram rate gives fewer confident made-up answers (in the same order in all 3 chains of runs, 6 of 6 steps). Rates of 0.022 or less probably cost some facts (about 1.3-1.6 standard errors).
   - Reading the Engram in every loop instead of once is a trade: a few more facts (within luck) against worse made-up answers and far-back (2 of 2 each).
   - Weight decay at rate 0.011, the loop-matched Engram (+2.4% size count) and reads in loops 1-2 did nothing beyond luck.
   - 2 key/value sets is a promising single run: made-up answers -5.1 (2.4 luck units), far-back +12.5.
5. The pico-style plain design leads on facts (especially rare facts: 19.3, the best of all runs) and on loss (by 24-31 loss luck units). It is worse on made-up answers and on using a note. It is not a fair test of looping, though: at the same size count it stores about 3 times as many numbers (48.9M against about 16.4M for LoopPack), and knowledge goes with stored weights.
6. The facts score depends heavily on wording. Within one model the 4 wordings differ by 3-5 times, and the question form "In which ... ? The answer is" is the weakest. The loop-matched Engram's strength is mainly the training wording (48.1%, the highest of all runs; minor importance).

What likely carries to the 500M: the Engram (published at the same size count by DeepSeek at 5.7B-27B), the sink and local look back (existing practice up to 27B), and higher Engram rates with the rate written as an absolute number (to be swept again, because each Engram row gets about 10 times more updates at the 500M). The dense-vs-experts trade has published support (Mixture of Parrots); its size at the 500M is unknown. Nothing here argues for a share above the plan's 7.0%, for the loop-matched reader, or for exact copies.

### luck

LUCK AND TRUST on the new 27 Nov tests. I read the files only; nothing was trained and no Python was run. I wrote three node scripts in C:\Users\<user>\AppData\Local\Temp\claude\a2bdb1c11baea2e6\0ecefb2d-5df4-445b-8c34-94fea002f7da\scratchpad (luck.js, wording.js, seeds.js plus wnoise.js). They recompute every number from questions.json, and the recomputed values match models.json to 0.01 (checked on t50_A_dense and both seeds of Engram 9.8%, rate 0.11).

How the noise was measured:
- **Seed luck.** Per-run seed luck (sigma) = root-mean-square of the 6 seed-pair differences / sqrt 2.
- **Quiz noise.** Resampled 1,000 times with node. I redrew people (facts and notes) and fillers (far-back), and kept the same draw for both models, so the noise of a difference is paired.
- **Wording-choice noise.** Taken as the spread of a gap over the 4 new wordings, divided by 2.

Main findings:
1. **Seed luck is far bigger than quiz noise.** Facts average: seed luck is 6.8 points per run (3.2 without Engram, 9.1 with Engram). The quiz adds only 0.37 to a difference between two models. Far-back average: luck 5.8, quiz 1.1 on a difference. Note help: luck 9.4, quiz 1.6. More questions would not help; more seeds would.
2. **The way of asking is the second-biggest source of noise.**
   - Across the 4 new wordings, the same model's facts average spreads a median of about 26 points (7 to 46). Far-back spreads about 30 (15 to 48).
   - Rank agreement between wordings is 0.34-0.79 for facts and -0.01 to 0.55 for far-back. Among the 17 Engram runs on look back 512 + sink it is 0.26-0.75.
   - The training wording barely agrees with the new ones (-0.49 to 0.01 among those Engram runs).
   - A different choice of 4 wordings would move a gap between two runs by about 5 points (median; 8 at the 90th percentile). This partly overlaps with seed luck.
   - At least one wording reverses the order of two runs in 83-100% of pairs whose average gap is under 6 points, 70% at 6-10 points, 32% at 10-15 and 14% above 15.
3. **Rule of thumb for seeds.** To trust a gap G between two designs with n seeds each, G must be at least 2 x sigma x sqrt(2/n). That is 2.83 sigma with 1 seed, 2 sigma with 2 and 1.63 sigma with 3. For facts this means about 19 points from 1 run, 14 from 2 and 11 from 3. Among Engram designs it is 26, 18 and 15.
4. **Only a few numbers can rank designs from a single run:**
   - Loss per letter: luck 0.0006.
   - Confident made-up answers: luck 1.9, so a 5.3-point gap is enough.
   - Confidence on never-seen people: luck 0.012, so a 0.033 gap is enough.

   Facts and far-back need 3 or more seeds.
5. **Two note numbers measure the wrong thing, and one is too rare to rank.**
   - "How much a right note helps" is tied to the no-note score (correlation -0.82 across 32 runs) and to facts (-0.66). It mostly measures how little the model already knew.
   - "Right note made a right answer wrong" happens on only 1-5% of questions and has a luck of 1.1. It can only work as a floor check at 50M, not for ranking.
6. **The note test and the made-up-answer numbers have gaps in coverage.** The note test uses only one way of asking (wording 0), so its wording dependence is not measured. questions.json stores only the picked answer, not the confidence, so the made-up-answer numbers could not be resampled. Their quiz noise is estimated from the question count (8,000 never-seen questions) at about 0.5-1 point.
7. **The size of the luck estimates is itself uncertain.** Every sigma comes from 6 pairs (3 with Engram, 3 without). The true value could be about 0.6x to 2.2x the figure given.

Carry to the 500M:
- The quiz-size results carry: about 1,800 questions per facts level is plenty. The 50 far-back fillers are the weak point (2.5 points of noise on a single model's score).
- The seed-luck sizes do not simply carry. The 500M trains at 160 pieces per weight against 5.4, with a 32 times bigger batch, so it may be steadier. However:
  - PolyPythias (https://arxiv.org/abs/2503.09543) does not show that seed spread shrinks with size.
  - McCoy et al. 2019 (https://arxiv.org/abs/1911.02969) shows the same pattern as ours: 100 seeds scored 83.6-84.8% on the ordinary test but 0-66.2% on an off-pattern test.

  New-wording transfer is that off-pattern kind of skill, so expect it to keep swinging. Luck must be measured again at 120M/500M, as the committee said. The 500M plan has no made-up people, so the facts quiz itself does not carry as planned.

### why

WHY the results look the way they do (read-only analysis: code, models.json, questions.json via node; no file changed, nothing trained).

Five things explain most of the patterns:

1. The facts are stored about equally well in every LoopPack model; what differs is which WAYS OF ASKING can reach them. Put any training-style sentence about the person in front of the question (even one stating a WRONG value) and people seen 166 times are answered right 68.9% (9 no-Engram expert runs), 67.1% (21 Engram LoopPack runs), 74.3% (pico-style), against 34.4 / 45.4 / 44.5 for the bare question. So the Engram's facts gain is "reach from new wordings", not "more stored". It gives every name a key that does not depend on the words around it.

2. No model has learned to READ a note. For people never seen in training (only the note can give the answer) a right note just before gives 10-23% right in all 30 expert models (guessing 6.25), with or without Engram (15.4 vs 16.3 on average); only the dense run reaches 31.8. Training never once showed an answer sitting in the text in front (a fact document never states a fact twice: facts.py lines 125-136). Most of "how much a right note helps" for seen people is the note's training-style sentence unlocking the stored fact, so that number mixes two things.

3. The test bed's data layout switches the fact memory off after ordinary text. A training row is either all fact documents or all book text (nls_lab.py lines 126-134, facts.py lines 174-188). So after 100 pieces of book text every one of the 32 models is at guessing (4.6-8.3), and there a right note helps people seen 166 times no more than never-seen people (28.3 vs 26.4). This is a property of the 50M training data, not of any design, and will not carry to the 500M as such.

4. There is one trade-off running through all 32 runs: the more a run answers from its weights, the less it uses text in front (facts average vs right-with-a-note-100-words-earlier: correlation -0.74 over 32 runs, -0.57 inside the 17 Engram 512+sink runs, -0.43 inside the 10 no-Engram runs). Experts, the Engram, Engram reads in every loop and the sink each push toward "answer from memory / copy only exact matches". Far-back survives because it is an exact repeat of the planted words, the one kind of copying ordinary text teaches and the sink sharpens.

5. What swings between seeds is not the stored knowledge but whole wordings switching on or off (Engram 9.8% rate 0.11: question-form wording 37 -> 11, label-form 48 -> 19 between seeds, while right-with-a-right-note is 58.6 vs 63.1 and still-right-despite-a-wrong-note 46.4 vs 45.6). The Engram 9.8% rate 0.011 + weight decay pair still swings 9.0 points on facts, in the opposite seed order, and sits lower on average (28.2 vs 35.4, within luck): the high Engram rate without decay is not the main cause of the swing.

Also: the sink is the one architecture part whose gain on far-back is beyond luck (+20.3 / +15.2 in the one controlled pair; 20 sink runs average 72.5 / 39.1 against 62.6 / 30.5 for 11 runs without). The Engram's harm to far-back seen on the old quiz is NOT shown on the new one (it was largely the old quiz's story names). Pico-style holds more of the rarely seen facts (seen 7 times, with a wrong note in front: 26.8% right vs 18.7 / 15.3) and it stores about 2.5 times more bits for the same size count; its low copying of a wrong note is the same thing as its low reading of a right note (never-seen people: 13.1 right with a right note, 10.9 copies a wrong one), not a separate virtue.

For a design that keeps the best of all: the two biggest weaknesses (reading a note; reach from new wordings; fact memory tied to all-fact rows) are DATA problems that no setting sweep can fix, and data fixes carry to the 500M; the Engram and sink are worth keeping for reach, confident made-up answers and exact far-back; the swing should shrink with training length (5.4 vs 160 pieces per weight) but that is reasoning, not measured.

Limits: almost every design was trained once; dense, pico-style, loop-matched and the sink-without-Engram control are single runs; there is still no 512 + sink run without an Engram. Mechanisms are read from code and per-question answers, not from looking inside the models.

### gaps

GAPS analysis (read only; nothing trained, edited or run in Python; numbers from the pack's results_table.md, seed_pairs.md and models.json, plus a node count over questions.json).

WHAT THE EXISTING RUNS CANNOT ANSWER (most important first)
1. Is it the Engram or "512 + sink" that weakens note use? No run of 512 + sink without an Engram exists. The committee called this the biggest hole (REPORT.md section 1), and the new tests make it sharper.
 - Note 100 words earlier: the 17 Engram runs with 512 + sink average 10.2 points of help. Look back without the sink and with no Engram averages 23.6 (8 runs).
 - The sink alone may do part of this. Look back 256 + sink, no Engram, seed 1 gets only 11.6, against 22.9 for the same design without the sink (one-change pair). Its never-seen far note is 15.9 against 27.3.
 - Right with the right note just before: 58.0 on average for the Engram 512 + sink family, 63.0 for the no-Engram expert runs. This is a gap of about 5 points, near luck.
 - The owner's rule, measured as made worse by a right note per right answer without the note (my count from questions.json): Engram 11.8%, rate 0.11 is 11.6% and 10.2% on its two seeds. Whole text with no Engram is 5.3% and 5.2%. Look back 256 + sink with no Engram is 5.9%. A two-seed gap, so likely real for that setting. The Engram family as a whole is 8.8% against 7.5% for no-Engram runs, which is within luck.
 - At matched seed 2 with whole text, the Engram clearly lowers the far note: no Engram 26.7, against 10.6 with the Engram read once and 10.9 with it read every loop. So the Engram does it there; whether the sink adds to it at 512 is unknown.
2. A correction to the committee. It said the Engram's facts gain is "not shown" at matched seeds (REPORT.md section 3). On the new tests it is shown, at least with whole text:
 - seed 2, whole text: no Engram 21.2, against 37.3 (Engram once) and 39.7 (Engram every loop). That is 16-18 points, against seed luck of about 7.
 - The lowest Engram 512 + sink run (23.7) is about level with the highest no-Engram run (24.2).
 - The control (512 + sink, no Engram) is still needed to put a size on the gain for the chosen design.
3. Do the experts cause weak note use and more confident made-up answers? Only one dense run exists, and it is far from the chosen design (whole text, no sink, no Engram, seed 1).
 - Against the expert version it is clearly better at using a note. Never-seen people with the note: 31.8 against 16.6 (higher than all other 31 models; their best is 23.4). Note help: 50.1 against 38.4. Note 100 words earlier: 44.1 against 25.0.
 - It also gives fewer confident made-up answers (27.9 against 38.2) and a better loss (0.7174 against 0.7305, about 20 times luck).
 - Facts are 3 points lower (within luck).
 - This matches a published finding: in "Mixture of Parrots" (ICLR 2025, https://arxiv.org/abs/2410.19034), adding experts keeps raising memorisation, but reasoning levels off, and a slightly wider dense model solves graph problems that any number of experts cannot.
 - Never tested with sink + Engram.
 - Cost caveat: the 500M plan's training maths (34.6% of a plain 492M, LOOPED_4P11_DESIGN.md line 110) depends on using 1 in 4 experts. A dense 500M may be impractical, so the practical form of a win would be more experts used per word (for example 8 of 16), which would need its own test.
4. Where do pico-style's strengths come from? It has the best rare facts (19.3, against at most 14.8 for any LoopPack run) and the best loss (0.7024), on one seed (seed 2).
 - Not the slow Engram rate: pico's rate works out to 0.01, while LoopPack at 0.011 is weak on facts (29.2; 23.7 and 32.7).
 - Not whole text: LoopPack with whole text + Engram has rare facts of 13.4 and 14.2, and loss of 0.729.
 - "Dense" explains part of the loss gap (dense LoopPack 0.7174). What is left is plain storage versus LoopPack's packing (8-bit and width 512 are unlikely causes, but untested). Settling that properly needs several pico ablations; run 3 settles the dense part.
5. Steadiness of the Engram settings. Only 3 Engram seed pairs exist:
 - Engram 9.8%, rate 0.11: facts 45.6 then 25.2.
 - Engram 11.8%, rate 0.11: facts steady (38.5 and 36.4), but far-back 400 moved 27 points.
 - Engram 9.8%, rate 0.011 + weight decay: facts 23.7 and 32.7.
 - Without an Engram, facts moved 1.0, 6.7 and 3.7 between seeds. So Engram designs swing more (2 of 3 pairs over 9 points). The loop-matched design has one seed.
6. Would notes in the training text fix note use? Search-native pretraining (arXiv 2611.26809) suggests so; never tried.
7. Engram switched off at quiz time (committee step 0) was never scored. evals2.jsonl has no record with engram_off true.
 - There is also a bug for the loop-matched model. evals2.py lines 294-299 switch the Engram off by replacing arch.Engram.forward. But loopslot5.py lines 835-843 (_engram_read) read the table directly for loops 2-4 when engram_readers is on.
 - So on the loop-matched model only loop 1's read would be switched off. Fix: also set m._engram_read = lambda x, idx, p: x on loopslot5 models.
8. The look back does not match the 500M's proportion. At 50M, 512 is 1/2 of the 1,024 window; the 500M uses 1,024 of 4,096, which is 1/4. The 256 + sink + Engram runs match the 500M's proportion and score higher on far-back 400 (43.7 and 49.4, against 26.5 for 512 at the same Engram setting).
9. Does the Engram's cost to reading back shrink with size or longer training? DeepSeek's 27B Engram does better at finding planted items (97.0 against 84.2, arXiv 2601.07372 Table 2, via committee phase3_scaling.json).
10. Measurement caveats for the design workflow:
 - "How much a right note helps" subtracts the no-note score, so models strong on facts have less room. Use "right with the right note" and made worse per right answer as well.
 - "Gap only" is at guessing for every model (5-6%), so 100 words of book text alone wipes out even well-known facts. "Note 100 words earlier" therefore mixes copying with coming back from a break in the text; never-seen people with a far note is the cleaner number.
 - The plan run_sink512_engram_share98_lr10wd.json exists but was never trained.

FREE STEP BEFORE OR BETWEEN THE RUNS (scoring only, no training)
python -P research/492m/test50m/evals2.py t50_sink512_engram_share98_lr10 t50_sink512_engram_share98_lr10_s2 --engram-off
This is about 14 minutes a model, because it scores each model both on and off. It settles whether the Engram is overriding a working copying skill (seed 2 reads well with the Engram off) or the skill itself is weak. Leave the loop-matched model out until the fix in item 7 is made.

SIX RUNS, IN ORDER OF VALUE (details in runs)
1-2. The control, 512 + sink with no Engram, seed 2 then seed 1. A one-field change to run_D.json; the size count is the same 48,906,880.
3. Dense LoopPack with Engram 11.8%, rate 0.11, seed 1. One change against an existing seed-1 run.
4. Notes in the training text (search-native pretraining) on the same base, seed 1. Needs one new file.
5. Loop-matched, seed 2.
6. Dense, seed 2, if run 3 shows a gain; otherwise the control on seed 3.
Each is about 36 minutes of training plus 7 of scoring, so about 4.5 hours in all. The runs on Engram 11.8%, rate 0.11 use the setting with the steadiest facts (two seeds). Its seed 1 is also the worst Engram run on the owner's rule (4.6), which makes it the most sensitive base for a note fix.

PAPERS NOT TURNED INTO RUNS
- Model Carving saves compute, not stored weights, and needs real code work.
- DeepCrossAttention's gain shrinks to 2.3% perplexity at 449M and is about loss, not note use. It belongs to an existing family.
- MemOnce is for texts far longer than ours.
- The notes run is close to existing practice (Toolformer-style inserted evidence, synthetic recall data); it is not new.

SIZE CHECK BEFORE THE 500M (120M, same pieces per weight, about 3.5-4.5 hours a run)
Needed, for three reasons:
(a) The 500M plan has no made-up people in its training text, so 120M is the last size where facts, made-up answers and the note test can be measured.
(b) It shows whether the Engram's cost to note use and reading back shrinks with size and longer training; the skeptics require this before deciding Engram or no Engram.
(c) It checks the width rules: main rate about 0.0085 at width 640, facts mix cut to about 4.1% so facts are still seen about 166 times, and the Engram rate written as a number.
Minimum: the final design with and without the Engram on the same seed, about 7-9 hours; a later night, after tonight's control. If the control shows the Engram costs nothing on note use, one 120M run of the final design is enough. A cheaper option for the training-length question alone is a 50M seed pair trained 4 times longer (about 2.4 hours a run).

Sources:
- [Mixture of Parrots (arXiv 2410.19034)](https://arxiv.org/abs/2410.19034)
- [ICLR 2025 proceedings entry](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5bc3356e0fa1753fff7e8d6628e71b22-Abstract-Conference.html)

