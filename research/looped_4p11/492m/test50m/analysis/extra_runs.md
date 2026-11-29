# Tonight's extra runs (27-28 Nov), asked for by workflow 1

Each group: the new run(s) first, then the runs it is judged against. New tests; out of 100 unless stated.

## 1-2. The control: 512 + sink, no Engram (seeds 1 and 2)

| Run | Seed | Status | Facts 166 | Facts 50 | Facts 27 | Rare facts 7 | Confident made-up % (lower) | Seen vs never seen | Right with the right note | Note just before helps by | Right note made it wrong % (lower) | Note 100 words earlier helps by | Never-seen people right with the note | Copies a wrong note % (lower) | Far-back 100 | Far-back 400 | Training wording | Loss per letter (lower) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 + sink, no Engram (`t50_sink512_noengram`) | 1 | scored | 21.7 | 19.8 | 16.6 | 10.0 | 36.9 | 0.697 | 63.4 | 38.6 | 2.2 | 15.6 | 16.6 | 9.1 | 63.2 | 18.1 | 12.1 | 0.7250 |
| 512 + sink, no Engram (`t50_sink512_noengram_s2`) | 2 | scored | 40.0 | 36.1 | 28.1 | 13.1 | 33.4 | 0.823 | 57.3 | 26.5 | 3.4 | 16.1 | 10.9 | 4.6 | 56.9 | 26.5 | 8.1 | 0.7261 |
| Look back 256 + sink, no Engram (`t50_D_local_sink`) | 1 | scored | 28.3 | 24.4 | 20.0 | 10.6 | 34.6 | 0.768 | 65.3 | 34.4 | 1.8 | 11.6 | 12.0 | 4.6 | 77.8 | 43.7 | 7.8 | 0.7246 |
| Look back 512, no Engram (`t50_C2_local512`) | 1 | scored | 22.0 | 18.6 | 15.8 | 8.8 | 39.1 | 0.703 | 60.8 | 37.4 | 1.9 | 20.6 | 14.6 | 7.6 | 57.3 | 30.3 | 9.0 | 0.7271 |
| Look back 512, no Engram (`t50_C2_s2`) | 2 | scored | 18.2 | 14.6 | 12.6 | 7.7 | 41.4 | 0.608 | 51.2 | 29.8 | 2.6 | 20.3 | 13.3 | 7.5 | 69.0 | 34.7 | 9.2 | 0.7283 |
| Engram 9.8%, rate 0.11 (`t50_sink512_engram_share98_lr10`) | 1 | scored | 56.4 | 45.7 | 34.8 | 14.8 | 25.8 | 0.862 | 58.6 | 23.6 | 1.9 | 3.4 | 15.6 | 10.1 | 65.1 | 35.5 | 15.6 | 0.7226 |
| Engram 9.8%, rate 0.11 (`t50_sink512_engram_share98_lr10_s2`) | 2 | scored | 31.5 | 24.6 | 19.6 | 10.1 | 27.2 | 0.737 | 63.1 | 38.3 | 3.1 | 24.6 | 23.4 | 9.3 | 71.8 | 42.5 | 32.7 | 0.7240 |

## 3. Dense feed-forward with the Engram

| Run | Seed | Status | Facts 166 | Facts 50 | Facts 27 | Rare facts 7 | Confident made-up % (lower) | Seen vs never seen | Right with the right note | Note just before helps by | Right note made it wrong % (lower) | Note 100 words earlier helps by | Never-seen people right with the note | Copies a wrong note % (lower) | Far-back 100 | Far-back 400 | Training wording | Loss per letter (lower) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Engram 9.8%, rate 0.11, dense (no experts) (`t50_sink512_engram_share98_lr10_dense`) | 1 | scored | 50.5 | 42.6 | 32.5 | 14.0 | 30.5 | 0.852 | 60.8 | 23.6 | 2.6 | 3.3 | 10.8 | 7.3 | 81.1 | 37.2 | 7.8 | 0.7166 |
| Engram 9.8%, rate 0.11 (`t50_sink512_engram_share98_lr10`) | 1 | scored | 56.4 | 45.7 | 34.8 | 14.8 | 25.8 | 0.862 | 58.6 | 23.6 | 1.9 | 3.4 | 15.6 | 10.1 | 65.1 | 35.5 | 15.6 | 0.7226 |
| Whole text, dense (no experts) (`t50_A_dense`) | 1 | scored | 22.8 | 18.9 | 15.6 | 9.9 | 27.9 | 0.688 | 73.8 | 50.1 | 1.1 | 44.1 | 31.8 | 26.4 | 59.1 | 25.4 | 8.2 | 0.7174 |
| Whole text, no Engram (`t50_B2_new`) | 1 | scored | 25.2 | 22.4 | 18.8 | 10.2 | 38.2 | 0.717 | 66.9 | 38.4 | 1.5 | 25.0 | 16.6 | 10.4 | 63.3 | 32.3 | 10.1 | 0.7305 |

## 4. Notes in the training text

| Run | Seed | Status | Facts 166 | Facts 50 | Facts 27 | Rare facts 7 | Confident made-up % (lower) | Seen vs never seen | Right with the right note | Note just before helps by | Right note made it wrong % (lower) | Note 100 words earlier helps by | Never-seen people right with the note | Copies a wrong note % (lower) | Far-back 100 | Far-back 400 | Training wording | Loss per letter (lower) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Engram 9.8%, rate 0.11, + notes in the training text (`t50_sink512_engram_share98_lr10_notes`) | 1 | scored | 36.6 | 29.2 | 21.6 | 10.8 | 24.0 | 0.788 | 80.0 | 49.3 | 1.4 | 25.5 | 53.6 | 47.0 | 66.4 | 27.2 | 24.9 | 0.7258 |
| Engram 9.8%, rate 0.11 (`t50_sink512_engram_share98_lr10`) | 1 | scored | 56.4 | 45.7 | 34.8 | 14.8 | 25.8 | 0.862 | 58.6 | 23.6 | 1.9 | 3.4 | 15.6 | 10.1 | 65.1 | 35.5 | 15.6 | 0.7226 |
| Engram 9.8%, rate 0.11 (`t50_sink512_engram_share98_lr10_s2`) | 2 | scored | 31.5 | 24.6 | 19.6 | 10.1 | 27.2 | 0.737 | 63.1 | 38.3 | 3.1 | 24.6 | 23.4 | 9.3 | 71.8 | 42.5 | 32.7 | 0.7240 |

## 5. 2 key/value sets, seed 2

| Run | Seed | Status | Facts 166 | Facts 50 | Facts 27 | Rare facts 7 | Confident made-up % (lower) | Seen vs never seen | Right with the right note | Note just before helps by | Right note made it wrong % (lower) | Note 100 words earlier helps by | Never-seen people right with the note | Copies a wrong note % (lower) | Far-back 100 | Far-back 400 | Training wording | Loss per letter (lower) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Engram 9.5%, rate 0.055, 2 key/value sets (`t50_sink512_engram_kv2_s2`) | 2 | scored | 41.7 | 33.5 | 25.8 | 11.5 | 27.4 | 0.819 | 51.2 | 31.8 | 3.3 | 8.0 | 19.6 | 25.1 | 73.0 | 40.0 | 17.6 | 0.7253 |
| Engram 9.5%, rate 0.055, 2 key/value sets (`t50_sink512_engram_kv2`) | 1 | scored | 39.9 | 32.5 | 25.4 | 11.1 | 25.8 | 0.791 | 60.6 | 33.1 | 1.7 | 8.6 | 19.6 | 14.6 | 77.7 | 52.4 | 27.8 | 0.7254 |

## 6. Loop-matched Engram, seed 2

| Run | Seed | Status | Facts 166 | Facts 50 | Facts 27 | Rare facts 7 | Confident made-up % (lower) | Seen vs never seen | Right with the right note | Note just before helps by | Right note made it wrong % (lower) | Note 100 words earlier helps by | Never-seen people right with the note | Copies a wrong note % (lower) | Far-back 100 | Far-back 400 | Training wording | Loss per letter (lower) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (`t50_sink512_engram_share98_loopmatched_s2`) | 2 | scored | 47.4 | 40.1 | 30.6 | 13.4 | 32.9 | 0.843 | 65.3 | 27.9 | 2.5 | 14.5 | 18.6 | 12.0 | 61.0 | 20.7 | 64.8 | 0.7223 |
| Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (`t50_sink512_engram_share98_loopmatched`) | 1 | scored | 39.4 | 31.0 | 23.2 | 10.0 | 28.2 | 0.778 | 64.6 | 30.9 | 2.4 | 16.3 | 17.6 | 15.1 | 74.9 | 37.6 | 68.1 | 0.7236 |

## New seed pairs (seed 2 minus seed 1)

| Design | Facts 166 | Facts 50 | Facts 27 | Rare facts 7 | Confident made-up % (lower) | Seen vs never seen | Right with the right note | Note just before helps by | Right note made it wrong % (lower) | Note 100 words earlier helps by | Never-seen people right with the note | Copies a wrong note % (lower) | Far-back 100 | Far-back 400 | Training wording | Loss per letter (lower) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 + sink, no Engram | +18.3 | +16.2 | +11.5 | +3.1 | -3.5 | +0.126 | -6.1 | -12.1 | +1.2 | +0.6 | -5.8 | -4.6 | -6.3 | +8.3 | -4.0 | +0.0011 |
| Engram 9.5%, rate 0.055, 2 key/value sets | +1.9 | +1.0 | +0.4 | +0.4 | +1.6 | +0.028 | -9.4 | -1.3 | +1.6 | -0.6 | +0.0 | +10.5 | -4.8 | -12.4 | -10.2 | -0.0001 |
| Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) | +8.0 | +9.2 | +7.4 | +3.4 | +4.8 | +0.065 | +0.8 | -3.0 | +0.1 | -1.8 | +1.0 | -3.1 | -13.8 | -16.9 | -3.2 | -0.0013 |

## What tonight's six runs showed (written 28 Nov 04:40, from the tables above; luck sizes from wf1_summary.md line 11)

1. **Engram vs no Engram, same design (512 + sink), two seeds each.** This is the first true seed pair for the no-Engram control.
   - Facts seen 166 times: no Engram 21.7 / 40.0; Engram 9.8%, rate 0.11: 56.4 / 31.5. Facts average (166/50/27): 19.4 / 34.7 against 45.6 / 25.2. The no-Engram design alone swings 18.3 between seeds, about twice the "9 without an Engram" luck size workflow 1 used. Seed for seed the Engram is +34.7 on seed 1 and -8.5 on seed 2. **The Engram's facts gain is NOT shown beyond luck.** This overturns workflow 1's "biggest help on facts".
   - Confident made-up answers: no Engram 36.9 / 33.4; Engram 25.8 / 27.2. That is -11.1 and -6.2, both past the 5.3 luck size. **The Engram's made-up-answer gain holds on both seeds.**
   - Far-back 400: no Engram 18.1 / 26.5; Engram 35.5 / 42.5. That is +17.4 and +16.0, at the 16 luck size on both seeds. Far-back average: 40.7 / 41.7 against 50.3 / 57.1. **The Engram helps far-back on both seeds.**
   - Using notes: no Engram 38.6 / 26.5 (note just before helps by); Engram 23.6 / 38.3. No steady difference.
2. **Dense feed-forward with the Engram (one seed).**
   - Facts 50.5; confident made-up 30.5 (the expert pair: 25.8 / 27.2); note just before helps by 23.6; note 100 words earlier 3.3.
   - Far-back 100 81.1 (the best of 38 models); loss 0.7166 (the best of 38).
   - The big note-use gain dense gave the whole-text no-Engram model (50.1 against 38.4) **did not carry over** to the Engram model. Workflow 1's "dense is a strong lead for note use and made-up answers" does not hold with the Engram on. Dense still gives the best loss and far-back 100.
3. **Notes in the training text (5% of the mix, one seed).**
   - Never-seen people right with the note: 53.6 (the pair 15.6 / 23.4; luck size 10).
   - Right with the right note just before: 80.0 (58.6 / 63.1; luck size 12.7). Note just before helps by 49.3. Note 100 words earlier helps by 25.5.
   - Right note made it wrong: 1.4%. Confident made-up: 24.0% (the best of 38).
   - **Cost: copies a wrong note 47.0% (the pair 10.1 / 9.3).** It trusts any note. Facts 36.6 (inside the pair's range); far-back 400 27.2 (below the pair's 35.5 / 42.5).
   - The gains in using a right note are far past luck. So is the cost in trusting a wrong one.
4. **2 key/value sets, seed 2.**
   - Facts seen 166 times: 39.9 / 41.7 (1.8 apart, the steadiest Engram design on facts). Facts average 32.6 / 33.7.
   - Confident made-up 25.8 / 27.4. Far-back 400 52.4 / 40.0.
   - Copies a wrong note 14.6 / 25.1 (worse than the 9.8%, rate 0.11 pair's 10.1 / 9.3).
   - Ranking points: 7.4 (3rd of 38) / 6.5 (12th).
5. **Loop-matched Engram, seed 2.**
   - Facts 39.4 / 47.4. Confident made-up 28.2 / 32.9. Far-back 400 37.6 / 20.7 (16.9 apart).
   - Ranking points 6.2 / 5.6. Nothing beyond luck against the plain Engram 9.8%, rate 0.11 design.

Current ranking, top 4 by points (facts 40%, confident made-up 30%, using what's in front 30%):
- Engram 9.8%, rate 0.11, seed 1: 8.1.
- Engram 9.8%, rate 0.08: 7.8.
- 2 key/value sets, seed 1: 7.4.
- Dense with the Engram: 7.0.

The notes run is 7th (6.9). Seed 2 of Engram 9.8%, rate 0.11 is 23rd (5.7).

## Added 04:50: the sink at look back 512, and workflow 1's reading rules for runs 1-2

Look back 512 without an Engram, with and without the sink, seed for seed:

| Number | sink, seed 1 | no sink, seed 1 (t50_C2_local512) | sink, seed 2 | no sink, seed 2 (t50_C2_s2) |
|---|---|---|---|---|
| Far-back average | 40.7 | 43.8 | 41.7 | 51.8 |
| Far-back 100 | 63.2 | 57.3 | 56.9 | 69.0 |
| Far-back 400 | 18.1 | 30.3 | 26.5 | 34.7 |
| Never-seen people, note 100 words earlier | 19.4 | 24.4 | 22.1 | 21.9 |
| Facts average | 19.4 | 18.8 | 34.7 | 15.1 |
| Confident made-up % | 36.9 | 39.1 | 33.4 | 41.4 |

What this shows:
- **At look back 512 the sink does NOT help far-back without an Engram** (-3.1 and -10.1 on the average). Workflow 1's rule (a) needed 55 or more; the runs got 40.7 and 41.7. The sink's +17.8 was measured at look back 256 only (t50_C_local 43.0 -> t50_D_local_sink 60.8). That overturns "the sink is the one clear far-back help" for 512.
- **Far-back in the Engram runs at 512 + sink comes from the Engram.** 50.3 / 57.1 against 40.7 / 41.7, the same seeds.
- **Rule (b): the Engram trims far-note reading, not the sink.** Never-seen people with a note 100 words earlier are 19.4 / 22.1 here, nearer 24 than 16. The 14 Engram runs at 512 + sink average 13.9.
- **Rule (c): this rule does not settle facts.** It expected facts of 19-24; seed 1 is 19.4, but seed 2 is 34.7.
- **Rule (d): the Engram's made-up gain is shown in this design.** Confident made-up answers are 36.9 / 33.4, above 30.
- **Steadiness: the control fails the two-seed test on facts.** The facts average moved 15.3 between seeds, above the 9 allowed, so "all pairs without an Engram pass" no longer holds. Far-back moved 1.0; right with the right note moved 6.1; confident made-up answers moved 3.5.
