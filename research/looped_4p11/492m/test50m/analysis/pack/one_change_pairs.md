# Runs on the same seed that differ in only a few settings

The closest thing to a controlled test of one change. The difference is B minus A, so a positive number means B is higher; check the "Better" direction. One run each, so luck applies (see `seed_pairs.md`). Note: `t50_B_experts` was trained before the speed fixes, so code also differs between it and later runs although its settings look the same.

## A: Whole text, dense (no experts) (seed 1; run `t50_A_dense`)
## B: Whole text, 16 experts, before the speed fixes (seed 1; run `t50_B_experts`)

Settings that differ: Experts: none (dense) -> 16, 4 used, 74 wide

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 22.4 | +3.4 |
| Facts seen 166 times | higher | 22.8 | 27.0 | +4.2 |
| Facts seen 50 times | higher | 18.9 | 22.4 | +3.5 |
| Facts seen 27 times | higher | 15.6 | 18.0 | +2.4 |
| Rare facts, seen 7 times | higher | 9.9 | 9.8 | -0.1 |
| Confident made-up answers % | lower | 27.9 | 35.1 | +7.3 |
| Confidence on never-seen people | lower | 0.406 | 0.453 | +0.047 |
| Seen vs never seen | higher | 0.688 | 0.679 | -0.009 |
| How much a right note just before helps | higher | 50.1 | 34.6 | -15.6 |
| Right note made a right answer wrong % | lower | 1.1 | 1.9 | +0.9 |
| Right with the right note just before | higher | 73.8 | 64.5 | -9.3 |
| How much a right note 100 words earlier helps | higher | 44.1 | 22.1 | -22.0 |
| Never-seen people: right with the note | higher | 31.8 | 16.8 | -15.0 |
| Far-back, average of 100 and 400 | higher | 42.3 | 47.0 | +4.7 |
| Far-back 100 | higher | 59.1 | 64.9 | +5.8 |
| Far-back 400 | higher | 25.4 | 29.1 | +3.6 |

## A: Whole text, dense (no experts) (seed 1; run `t50_A_dense`)
## B: Whole text, no Engram (seed 1; run `t50_B2_new`)

Settings that differ: Experts: none (dense) -> 16, 4 used, 74 wide

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 22.2 | +3.1 |
| Facts seen 166 times | higher | 22.8 | 25.2 | +2.5 |
| Facts seen 50 times | higher | 18.9 | 22.4 | +3.6 |
| Facts seen 27 times | higher | 15.6 | 18.8 | +3.2 |
| Rare facts, seen 7 times | higher | 9.9 | 10.2 | +0.3 |
| Confident made-up answers % | lower | 27.9 | 38.2 | +10.4 |
| Confidence on never-seen people | lower | 0.406 | 0.469 | +0.063 |
| Seen vs never seen | higher | 0.688 | 0.717 | +0.029 |
| How much a right note just before helps | higher | 50.1 | 38.4 | -11.7 |
| Right note made a right answer wrong % | lower | 1.1 | 1.5 | +0.4 |
| Right with the right note just before | higher | 73.8 | 66.9 | -6.9 |
| How much a right note 100 words earlier helps | higher | 44.1 | 25.0 | -19.1 |
| Never-seen people: right with the note | higher | 31.8 | 16.6 | -15.1 |
| Far-back, average of 100 and 400 | higher | 42.3 | 47.8 | +5.5 |
| Far-back 100 | higher | 59.1 | 63.3 | +4.2 |
| Far-back 400 | higher | 25.4 | 32.3 | +6.9 |

## A: Whole text, 16 experts, before the speed fixes (seed 1; run `t50_B_experts`)
## B: Whole text, experts + exact copies of the biggest weights (seed 1; run `t50_G_exact`)

Settings that differ: Exact copies: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.4 | 18.7 | -3.8 |
| Facts seen 166 times | higher | 27.0 | 21.5 | -5.5 |
| Facts seen 50 times | higher | 22.4 | 19.3 | -3.1 |
| Facts seen 27 times | higher | 18.0 | 15.3 | -2.7 |
| Rare facts, seen 7 times | higher | 9.8 | 8.8 | -1.0 |
| Confident made-up answers % | lower | 35.1 | 35.3 | +0.1 |
| Confidence on never-seen people | lower | 0.453 | 0.452 | -0.001 |
| Seen vs never seen | higher | 0.679 | 0.696 | +0.017 |
| How much a right note just before helps | higher | 34.6 | 43.5 | +8.9 |
| Right note made a right answer wrong % | lower | 1.9 | 1.8 | -0.1 |
| Right with the right note just before | higher | 64.5 | 69.1 | +4.6 |
| How much a right note 100 words earlier helps | higher | 22.1 | 13.3 | -8.8 |
| Never-seen people: right with the note | higher | 16.8 | 10.4 | -6.4 |
| Far-back, average of 100 and 400 | higher | 47.0 | 47.1 | +0.1 |
| Far-back 100 | higher | 64.9 | 64.8 | -0.1 |
| Far-back 400 | higher | 29.1 | 29.4 | +0.4 |

## A: Whole text, 16 experts, before the speed fixes (seed 1; run `t50_B_experts`)
## B: Look back 256, no Engram (seed 1; run `t50_C_local`)

Settings that differ: Look back: whole text -> 256 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.4 | 19.1 | -3.3 |
| Facts seen 166 times | higher | 27.0 | 22.3 | -4.7 |
| Facts seen 50 times | higher | 22.4 | 19.3 | -3.1 |
| Facts seen 27 times | higher | 18.0 | 15.8 | -2.2 |
| Rare facts, seen 7 times | higher | 9.8 | 9.5 | -0.3 |
| Confident made-up answers % | lower | 35.1 | 32.8 | -2.4 |
| Confidence on never-seen people | lower | 0.453 | 0.434 | -0.019 |
| Seen vs never seen | higher | 0.679 | 0.696 | +0.017 |
| How much a right note just before helps | higher | 34.6 | 36.0 | +1.4 |
| Right note made a right answer wrong % | lower | 1.9 | 2.8 | +0.8 |
| Right with the right note just before | higher | 64.5 | 62.2 | -2.3 |
| How much a right note 100 words earlier helps | higher | 22.1 | 22.9 | +0.8 |
| Never-seen people: right with the note | higher | 16.8 | 19.5 | +2.8 |
| Far-back, average of 100 and 400 | higher | 47.0 | 43.0 | -4.0 |
| Far-back 100 | higher | 64.9 | 57.6 | -7.3 |
| Far-back 400 | higher | 29.1 | 28.4 | -0.6 |

## A: Whole text, 16 experts, before the speed fixes (seed 1; run `t50_B_experts`)
## B: Look back 512, no Engram (seed 1; run `t50_C2_local512`)

Settings that differ: Look back: whole text -> 512 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.4 | 18.8 | -3.6 |
| Facts seen 166 times | higher | 27.0 | 22.0 | -5.0 |
| Facts seen 50 times | higher | 22.4 | 18.6 | -3.8 |
| Facts seen 27 times | higher | 18.0 | 15.8 | -2.2 |
| Rare facts, seen 7 times | higher | 9.8 | 8.8 | -1.0 |
| Confident made-up answers % | lower | 35.1 | 39.1 | +3.9 |
| Confidence on never-seen people | lower | 0.453 | 0.472 | +0.019 |
| Seen vs never seen | higher | 0.679 | 0.703 | +0.024 |
| How much a right note just before helps | higher | 34.6 | 37.4 | +2.9 |
| Right note made a right answer wrong % | lower | 1.9 | 1.9 | -0.1 |
| Right with the right note just before | higher | 64.5 | 60.8 | -3.7 |
| How much a right note 100 words earlier helps | higher | 22.1 | 20.6 | -1.5 |
| Never-seen people: right with the note | higher | 16.8 | 14.6 | -2.1 |
| Far-back, average of 100 and 400 | higher | 47.0 | 43.8 | -3.2 |
| Far-back 100 | higher | 64.9 | 57.3 | -7.6 |
| Far-back 400 | higher | 29.1 | 30.3 | +1.3 |

## A: Whole text, experts + exact copies of the biggest weights (seed 1; run `t50_G_exact`)
## B: Whole text, no Engram (seed 1; run `t50_B2_new`)

Settings that differ: Exact copies: yes -> no

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 18.7 | 22.2 | +3.5 |
| Facts seen 166 times | higher | 21.5 | 25.2 | +3.8 |
| Facts seen 50 times | higher | 19.3 | 22.4 | +3.2 |
| Facts seen 27 times | higher | 15.3 | 18.8 | +3.6 |
| Rare facts, seen 7 times | higher | 8.8 | 10.2 | +1.4 |
| Confident made-up answers % | lower | 35.3 | 38.2 | +3.0 |
| Confidence on never-seen people | lower | 0.452 | 0.469 | +0.017 |
| Seen vs never seen | higher | 0.696 | 0.717 | +0.021 |
| How much a right note just before helps | higher | 43.5 | 38.4 | -5.1 |
| Right note made a right answer wrong % | lower | 1.8 | 1.5 | -0.3 |
| Right with the right note just before | higher | 69.1 | 66.9 | -2.1 |
| How much a right note 100 words earlier helps | higher | 13.3 | 25.0 | +11.7 |
| Never-seen people: right with the note | higher | 10.4 | 16.6 | +6.3 |
| Far-back, average of 100 and 400 | higher | 47.1 | 47.8 | +0.7 |
| Far-back 100 | higher | 64.8 | 63.3 | -1.6 |
| Far-back 400 | higher | 29.4 | 32.3 | +2.9 |

## A: Whole text, no Engram (seed 1; run `t50_B2_new`)
## B: Look back 256, no Engram (seed 1; run `t50_C_local`)

Settings that differ: Look back: whole text -> 256 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.2 | 19.1 | -3.0 |
| Facts seen 166 times | higher | 25.2 | 22.3 | -2.9 |
| Facts seen 50 times | higher | 22.4 | 19.3 | -3.1 |
| Facts seen 27 times | higher | 18.8 | 15.8 | -3.0 |
| Rare facts, seen 7 times | higher | 10.2 | 9.5 | -0.7 |
| Confident made-up answers % | lower | 38.2 | 32.8 | -5.4 |
| Confidence on never-seen people | lower | 0.469 | 0.434 | -0.035 |
| Seen vs never seen | higher | 0.717 | 0.696 | -0.020 |
| How much a right note just before helps | higher | 38.4 | 36.0 | -2.4 |
| Right note made a right answer wrong % | lower | 1.5 | 2.8 | +1.3 |
| Right with the right note just before | higher | 66.9 | 62.2 | -4.8 |
| How much a right note 100 words earlier helps | higher | 25.0 | 22.9 | -2.1 |
| Never-seen people: right with the note | higher | 16.6 | 19.5 | +2.9 |
| Far-back, average of 100 and 400 | higher | 47.8 | 43.0 | -4.8 |
| Far-back 100 | higher | 63.3 | 57.6 | -5.7 |
| Far-back 400 | higher | 32.3 | 28.4 | -3.9 |

## A: Whole text, no Engram (seed 1; run `t50_B2_new`)
## B: Look back 512, no Engram (seed 1; run `t50_C2_local512`)

Settings that differ: Look back: whole text -> 512 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.2 | 18.8 | -3.4 |
| Facts seen 166 times | higher | 25.2 | 22.0 | -3.2 |
| Facts seen 50 times | higher | 22.4 | 18.6 | -3.8 |
| Facts seen 27 times | higher | 18.8 | 15.8 | -3.0 |
| Rare facts, seen 7 times | higher | 10.2 | 8.8 | -1.4 |
| Confident made-up answers % | lower | 38.2 | 39.1 | +0.9 |
| Confidence on never-seen people | lower | 0.469 | 0.472 | +0.003 |
| Seen vs never seen | higher | 0.717 | 0.703 | -0.014 |
| How much a right note just before helps | higher | 38.4 | 37.4 | -1.0 |
| Right note made a right answer wrong % | lower | 1.5 | 1.9 | +0.4 |
| Right with the right note just before | higher | 66.9 | 60.8 | -6.1 |
| How much a right note 100 words earlier helps | higher | 25.0 | 20.6 | -4.4 |
| Never-seen people: right with the note | higher | 16.6 | 14.6 | -2.0 |
| Far-back, average of 100 and 400 | higher | 47.8 | 43.8 | -4.0 |
| Far-back 100 | higher | 63.3 | 57.3 | -6.0 |
| Far-back 400 | higher | 32.3 | 30.3 | -2.0 |

## A: Look back 256, no Engram (seed 1; run `t50_C_local`)
## B: Look back 512, no Engram (seed 1; run `t50_C2_local512`)

Settings that differ: Look back: 256 words -> 512 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 18.8 | -0.3 |
| Facts seen 166 times | higher | 22.3 | 22.0 | -0.3 |
| Facts seen 50 times | higher | 19.3 | 18.6 | -0.7 |
| Facts seen 27 times | higher | 15.8 | 15.8 | +0.0 |
| Rare facts, seen 7 times | higher | 9.5 | 8.8 | -0.7 |
| Confident made-up answers % | lower | 32.8 | 39.1 | +6.3 |
| Confidence on never-seen people | lower | 0.434 | 0.472 | +0.038 |
| Seen vs never seen | higher | 0.696 | 0.703 | +0.006 |
| How much a right note just before helps | higher | 36.0 | 37.4 | +1.4 |
| Right note made a right answer wrong % | lower | 2.8 | 1.9 | -0.9 |
| Right with the right note just before | higher | 62.2 | 60.8 | -1.4 |
| How much a right note 100 words earlier helps | higher | 22.9 | 20.6 | -2.3 |
| Never-seen people: right with the note | higher | 19.5 | 14.6 | -4.9 |
| Far-back, average of 100 and 400 | higher | 43.0 | 43.8 | +0.8 |
| Far-back 100 | higher | 57.6 | 57.3 | -0.3 |
| Far-back 400 | higher | 28.4 | 30.3 | +1.9 |

## A: Look back 256, no Engram (seed 1; run `t50_C_local`)
## B: Look back 256 + sink, no Engram (seed 1; run `t50_D_local_sink`)

Settings that differ: Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 24.2 | +5.1 |
| Facts seen 166 times | higher | 22.3 | 28.3 | +6.0 |
| Facts seen 50 times | higher | 19.3 | 24.4 | +5.1 |
| Facts seen 27 times | higher | 15.8 | 20.0 | +4.3 |
| Rare facts, seen 7 times | higher | 9.5 | 10.6 | +1.1 |
| Confident made-up answers % | lower | 32.8 | 34.6 | +1.8 |
| Confidence on never-seen people | lower | 0.434 | 0.447 | +0.013 |
| Seen vs never seen | higher | 0.696 | 0.768 | +0.072 |
| How much a right note just before helps | higher | 36.0 | 34.4 | -1.6 |
| Right note made a right answer wrong % | lower | 2.8 | 1.8 | -0.9 |
| Right with the right note just before | higher | 62.2 | 65.3 | +3.1 |
| How much a right note 100 words earlier helps | higher | 22.9 | 11.6 | -11.4 |
| Never-seen people: right with the note | higher | 19.5 | 12.0 | -7.5 |
| Far-back, average of 100 and 400 | higher | 43.0 | 60.8 | +17.8 |
| Far-back 100 | higher | 57.6 | 77.8 | +20.3 |
| Far-back 400 | higher | 28.4 | 43.7 | +15.2 |

## A: Look back 512, no Engram (seed 1; run `t50_C2_local512`)
## B: 512 + sink, no Engram (seed 1; run `t50_sink512_noengram`)

Settings that differ: Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 18.8 | 19.4 | +0.6 |
| Facts seen 166 times | higher | 22.0 | 21.7 | -0.3 |
| Facts seen 50 times | higher | 18.6 | 19.8 | +1.3 |
| Facts seen 27 times | higher | 15.8 | 16.6 | +0.8 |
| Rare facts, seen 7 times | higher | 8.8 | 10.0 | +1.2 |
| Confident made-up answers % | lower | 39.1 | 36.9 | -2.2 |
| Confidence on never-seen people | lower | 0.472 | 0.454 | -0.018 |
| Seen vs never seen | higher | 0.703 | 0.697 | -0.006 |
| How much a right note just before helps | higher | 37.4 | 38.6 | +1.2 |
| Right note made a right answer wrong % | lower | 1.9 | 2.2 | +0.3 |
| Right with the right note just before | higher | 60.8 | 63.4 | +2.6 |
| How much a right note 100 words earlier helps | higher | 20.6 | 15.6 | -5.1 |
| Never-seen people: right with the note | higher | 14.6 | 16.6 | +2.0 |
| Far-back, average of 100 and 400 | higher | 43.8 | 40.7 | -3.1 |
| Far-back 100 | higher | 57.3 | 63.2 | +5.9 |
| Far-back 400 | higher | 30.3 | 18.1 | -12.2 |

## A: Whole text, no Engram (seed 2; run `t50_B2_s2`)
## B: Look back 256, no Engram (seed 2; run `t50_C_s2`)

Settings that differ: Look back: whole text -> 256 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 21.2 | 12.4 | -8.7 |
| Facts seen 166 times | higher | 25.9 | 15.0 | -10.8 |
| Facts seen 50 times | higher | 20.6 | 12.3 | -8.4 |
| Facts seen 27 times | higher | 17.0 | 10.0 | -7.0 |
| Rare facts, seen 7 times | higher | 8.6 | 7.8 | -0.7 |
| Confident made-up answers % | lower | 33.4 | 33.8 | +0.3 |
| Confidence on never-seen people | lower | 0.441 | 0.439 | -0.002 |
| Seen vs never seen | higher | 0.691 | 0.581 | -0.110 |
| How much a right note just before helps | higher | 32.1 | 56.8 | +24.7 |
| Right note made a right answer wrong % | lower | 1.5 | 0.6 | -0.9 |
| Right with the right note just before | higher | 60.9 | 66.3 | +5.4 |
| How much a right note 100 words earlier helps | higher | 26.7 | 37.6 | +10.9 |
| Never-seen people: right with the note | higher | 13.1 | 22.1 | +9.0 |
| Far-back, average of 100 and 400 | higher | 45.5 | 48.2 | +2.6 |
| Far-back 100 | higher | 63.6 | 64.4 | +0.8 |
| Far-back 400 | higher | 27.5 | 32.0 | +4.5 |

## A: Whole text, no Engram (seed 2; run `t50_B2_s2`)
## B: Look back 512, no Engram (seed 2; run `t50_C2_s2`)

Settings that differ: Look back: whole text -> 512 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 21.2 | 15.1 | -6.0 |
| Facts seen 166 times | higher | 25.9 | 18.2 | -7.6 |
| Facts seen 50 times | higher | 20.6 | 14.6 | -6.1 |
| Facts seen 27 times | higher | 17.0 | 12.6 | -4.4 |
| Rare facts, seen 7 times | higher | 8.6 | 7.7 | -0.8 |
| Confident made-up answers % | lower | 33.4 | 41.4 | +8.0 |
| Confidence on never-seen people | lower | 0.441 | 0.488 | +0.047 |
| Seen vs never seen | higher | 0.691 | 0.608 | -0.083 |
| How much a right note just before helps | higher | 32.1 | 29.8 | -2.3 |
| Right note made a right answer wrong % | lower | 1.5 | 2.6 | +1.1 |
| Right with the right note just before | higher | 60.9 | 51.2 | -9.8 |
| How much a right note 100 words earlier helps | higher | 26.7 | 20.3 | -6.4 |
| Never-seen people: right with the note | higher | 13.1 | 13.3 | +0.1 |
| Far-back, average of 100 and 400 | higher | 45.5 | 51.8 | +6.3 |
| Far-back 100 | higher | 63.6 | 69.0 | +5.4 |
| Far-back 400 | higher | 27.5 | 34.7 | +7.2 |

## A: Look back 256, no Engram (seed 2; run `t50_C_s2`)
## B: Look back 512, no Engram (seed 2; run `t50_C2_s2`)

Settings that differ: Look back: 256 words -> 512 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 12.4 | 15.1 | +2.7 |
| Facts seen 166 times | higher | 15.0 | 18.2 | +3.2 |
| Facts seen 50 times | higher | 12.3 | 14.6 | +2.3 |
| Facts seen 27 times | higher | 10.0 | 12.6 | +2.6 |
| Rare facts, seen 7 times | higher | 7.8 | 7.7 | -0.1 |
| Confident made-up answers % | lower | 33.8 | 41.4 | +7.6 |
| Confidence on never-seen people | lower | 0.439 | 0.488 | +0.049 |
| Seen vs never seen | higher | 0.581 | 0.608 | +0.027 |
| How much a right note just before helps | higher | 56.8 | 29.8 | -27.0 |
| Right note made a right answer wrong % | lower | 0.6 | 2.6 | +1.9 |
| Right with the right note just before | higher | 66.3 | 51.2 | -15.1 |
| How much a right note 100 words earlier helps | higher | 37.6 | 20.3 | -17.3 |
| Never-seen people: right with the note | higher | 22.1 | 13.3 | -8.9 |
| Far-back, average of 100 and 400 | higher | 48.2 | 51.8 | +3.6 |
| Far-back 100 | higher | 64.4 | 69.0 | +4.6 |
| Far-back 400 | higher | 32.0 | 34.7 | +2.7 |

## A: Look back 512, no Engram (seed 2; run `t50_C2_s2`)
## B: 512 + sink, no Engram (seed 2; run `t50_sink512_noengram_s2`)

Settings that differ: Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 15.1 | 34.7 | +19.6 |
| Facts seen 166 times | higher | 18.2 | 40.0 | +21.8 |
| Facts seen 50 times | higher | 14.6 | 36.1 | +21.5 |
| Facts seen 27 times | higher | 12.6 | 28.1 | +15.6 |
| Rare facts, seen 7 times | higher | 7.7 | 13.1 | +5.4 |
| Confident made-up answers % | lower | 41.4 | 33.4 | -8.0 |
| Confidence on never-seen people | lower | 0.488 | 0.442 | -0.046 |
| Seen vs never seen | higher | 0.608 | 0.823 | +0.215 |
| How much a right note just before helps | higher | 29.8 | 26.5 | -3.3 |
| Right note made a right answer wrong % | lower | 2.6 | 3.4 | +0.8 |
| Right with the right note just before | higher | 51.2 | 57.3 | +6.1 |
| How much a right note 100 words earlier helps | higher | 20.3 | 16.1 | -4.2 |
| Never-seen people: right with the note | higher | 13.3 | 10.9 | -2.4 |
| Far-back, average of 100 and 400 | higher | 51.8 | 41.7 | -10.1 |
| Far-back 100 | higher | 69.0 | 56.9 | -12.1 |
| Far-back 400 | higher | 34.7 | 26.5 | -8.2 |

## A: Look back 256 + sink, no Engram (seed 1; run `t50_D_local_sink`)
## B: 512 + sink, no Engram (seed 1; run `t50_sink512_noengram`)

Settings that differ: Look back: 256 words -> 512 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 24.2 | 19.4 | -4.8 |
| Facts seen 166 times | higher | 28.3 | 21.7 | -6.6 |
| Facts seen 50 times | higher | 24.4 | 19.8 | -4.5 |
| Facts seen 27 times | higher | 20.0 | 16.6 | -3.5 |
| Rare facts, seen 7 times | higher | 10.6 | 10.0 | -0.6 |
| Confident made-up answers % | lower | 34.6 | 36.9 | +2.3 |
| Confidence on never-seen people | lower | 0.447 | 0.454 | +0.006 |
| Seen vs never seen | higher | 0.768 | 0.697 | -0.071 |
| How much a right note just before helps | higher | 34.4 | 38.6 | +4.3 |
| Right note made a right answer wrong % | lower | 1.8 | 2.2 | +0.4 |
| Right with the right note just before | higher | 65.3 | 63.4 | -1.9 |
| How much a right note 100 words earlier helps | higher | 11.6 | 15.6 | +4.0 |
| Never-seen people: right with the note | higher | 12.0 | 16.6 | +4.6 |
| Far-back, average of 100 and 400 | higher | 60.8 | 40.7 | -20.1 |
| Far-back 100 | higher | 77.8 | 63.2 | -14.6 |
| Far-back 400 | higher | 43.7 | 18.1 | -25.6 |

## A: Whole text + Engram once (6.9%, rate 0.055) (seed 2; run `t50_whole_engram_once`)
## B: Whole text + Engram every loop (6.9%, rate 0.055) (seed 2; run `t50_whole_engram_loops`)

Settings that differ: Engram: first loop only -> every loop

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 37.3 | 39.7 | +2.4 |
| Facts seen 166 times | higher | 45.6 | 48.1 | +2.5 |
| Facts seen 50 times | higher | 36.7 | 39.1 | +2.4 |
| Facts seen 27 times | higher | 29.6 | 31.8 | +2.3 |
| Rare facts, seen 7 times | higher | 13.4 | 14.2 | +0.8 |
| Confident made-up answers % | lower | 29.4 | 31.2 | +1.8 |
| Confidence on never-seen people | lower | 0.416 | 0.435 | +0.019 |
| Seen vs never seen | higher | 0.810 | 0.839 | +0.029 |
| How much a right note just before helps | higher | 40.0 | 36.5 | -3.5 |
| Right note made a right answer wrong % | lower | 1.8 | 2.1 | +0.3 |
| Right with the right note just before | higher | 66.1 | 63.6 | -2.5 |
| How much a right note 100 words earlier helps | higher | 10.6 | 10.9 | +0.4 |
| Never-seen people: right with the note | higher | 20.9 | 15.4 | -5.5 |
| Far-back, average of 100 and 400 | higher | 52.6 | 42.7 | -9.9 |
| Far-back 100 | higher | 68.0 | 56.3 | -11.6 |
| Far-back 400 | higher | 37.2 | 29.0 | -8.3 |

## A: 256 + sink + Engram once (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_once`)
## B: 256 + sink + Engram every loop (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_loops`)

Settings that differ: Engram: first loop only -> every loop

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 31.7 | 40.3 | +8.6 |
| Facts seen 166 times | higher | 40.2 | 50.3 | +10.0 |
| Facts seen 50 times | higher | 30.1 | 40.2 | +10.1 |
| Facts seen 27 times | higher | 24.8 | 30.3 | +5.5 |
| Rare facts, seen 7 times | higher | 10.8 | 12.7 | +1.8 |
| Confident made-up answers % | lower | 26.0 | 31.9 | +5.9 |
| Confidence on never-seen people | lower | 0.402 | 0.435 | +0.033 |
| Seen vs never seen | higher | 0.791 | 0.825 | +0.034 |
| How much a right note just before helps | higher | 37.6 | 19.9 | -17.7 |
| Right note made a right answer wrong % | lower | 2.9 | 3.1 | +0.2 |
| Right with the right note just before | higher | 56.9 | 58.1 | +1.3 |
| How much a right note 100 words earlier helps | higher | 6.0 | 4.9 | -1.1 |
| Never-seen people: right with the note | higher | 14.0 | 13.0 | -1.0 |
| Far-back, average of 100 and 400 | higher | 60.8 | 56.9 | -3.9 |
| Far-back 100 | higher | 72.3 | 70.1 | -2.1 |
| Far-back 400 | higher | 49.4 | 43.7 | -5.7 |

## A: 256 + sink + Engram every loop (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_loops`)
## B: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)

Settings that differ: Look back: 256 words -> 512 words

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 40.3 | 44.2 | +3.9 |
| Facts seen 166 times | higher | 50.3 | 53.9 | +3.7 |
| Facts seen 50 times | higher | 40.2 | 44.2 | +3.9 |
| Facts seen 27 times | higher | 30.3 | 34.4 | +4.1 |
| Rare facts, seen 7 times | higher | 12.7 | 13.7 | +1.1 |
| Confident made-up answers % | lower | 31.9 | 29.6 | -2.3 |
| Confidence on never-seen people | lower | 0.435 | 0.419 | -0.015 |
| Seen vs never seen | higher | 0.825 | 0.844 | +0.019 |
| How much a right note just before helps | higher | 19.9 | 23.2 | +3.3 |
| Right note made a right answer wrong % | lower | 3.1 | 4.1 | +1.0 |
| Right with the right note just before | higher | 58.1 | 58.1 | +0.0 |
| How much a right note 100 words earlier helps | higher | 4.9 | 5.8 | +0.9 |
| Never-seen people: right with the note | higher | 13.0 | 16.3 | +3.3 |
| Far-back, average of 100 and 400 | higher | 56.9 | 47.0 | -9.9 |
| Far-back 100 | higher | 70.1 | 67.4 | -2.7 |
| Far-back 400 | higher | 43.7 | 26.5 | -17.2 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)

Settings that differ: Engram rate: 0.055 -> 0.011

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 29.2 | -14.9 |
| Facts seen 166 times | higher | 53.9 | 37.4 | -16.5 |
| Facts seen 50 times | higher | 44.2 | 28.1 | -16.1 |
| Facts seen 27 times | higher | 34.4 | 22.2 | -12.2 |
| Rare facts, seen 7 times | higher | 13.7 | 10.4 | -3.4 |
| Confident made-up answers % | lower | 29.6 | 35.0 | +5.4 |
| Confidence on never-seen people | lower | 0.419 | 0.453 | +0.034 |
| Seen vs never seen | higher | 0.844 | 0.788 | -0.055 |
| How much a right note just before helps | higher | 23.2 | 32.4 | +9.2 |
| Right note made a right answer wrong % | lower | 4.1 | 2.5 | -1.6 |
| Right with the right note just before | higher | 58.1 | 54.2 | -3.9 |
| How much a right note 100 words earlier helps | higher | 5.8 | 10.4 | +4.6 |
| Never-seen people: right with the note | higher | 16.3 | 16.1 | -0.1 |
| Far-back, average of 100 and 400 | higher | 47.0 | 55.6 | +8.6 |
| Far-back 100 | higher | 67.4 | 76.8 | +9.3 |
| Far-back 400 | higher | 26.5 | 34.4 | +7.9 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 6.9%, rate 0.055, read in loops 1-2 only (seed 1; run `t50_sink512_engram_reads2`)

Settings that differ: Engram: every loop -> loops 1-2

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 39.9 | -4.2 |
| Facts seen 166 times | higher | 53.9 | 48.5 | -5.5 |
| Facts seen 50 times | higher | 44.2 | 39.7 | -4.4 |
| Facts seen 27 times | higher | 34.4 | 31.6 | -2.8 |
| Rare facts, seen 7 times | higher | 13.7 | 13.9 | +0.1 |
| Confident made-up answers % | lower | 29.6 | 30.1 | +0.5 |
| Confidence on never-seen people | lower | 0.419 | 0.424 | +0.005 |
| Seen vs never seen | higher | 0.844 | 0.832 | -0.012 |
| How much a right note just before helps | higher | 23.2 | 27.2 | +4.0 |
| Right note made a right answer wrong % | lower | 4.1 | 3.3 | -0.7 |
| Right with the right note just before | higher | 58.1 | 52.3 | -5.8 |
| How much a right note 100 words earlier helps | higher | 5.8 | 8.4 | +2.6 |
| Never-seen people: right with the note | higher | 16.3 | 16.0 | -0.3 |
| Far-back, average of 100 and 400 | higher | 47.0 | 55.4 | +8.4 |
| Far-back 100 | higher | 67.4 | 76.1 | +8.7 |
| Far-back 400 | higher | 26.5 | 34.6 | +8.1 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Engram rate: 0.055 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 25.1 | -19.0 |
| Facts seen 166 times | higher | 53.9 | 32.6 | -21.4 |
| Facts seen 50 times | higher | 44.2 | 24.6 | -19.6 |
| Facts seen 27 times | higher | 34.4 | 18.3 | -16.1 |
| Rare facts, seen 7 times | higher | 13.7 | 8.9 | -4.8 |
| Confident made-up answers % | lower | 29.6 | 28.1 | -1.5 |
| Confidence on never-seen people | lower | 0.419 | 0.410 | -0.009 |
| Seen vs never seen | higher | 0.844 | 0.726 | -0.118 |
| How much a right note just before helps | higher | 23.2 | 34.7 | +11.5 |
| Right note made a right answer wrong % | lower | 4.1 | 1.5 | -2.6 |
| Right with the right note just before | higher | 58.1 | 56.3 | -1.9 |
| How much a right note 100 words earlier helps | higher | 5.8 | 17.4 | +11.6 |
| Never-seen people: right with the note | higher | 16.3 | 20.1 | +3.9 |
| Far-back, average of 100 and 400 | higher | 47.0 | 54.7 | +7.7 |
| Far-back 100 | higher | 67.4 | 64.9 | -2.5 |
| Far-back 400 | higher | 26.5 | 44.5 | +17.9 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Engram rate: 0.011 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 25.1 | -4.1 |
| Facts seen 166 times | higher | 37.4 | 32.6 | -4.9 |
| Facts seen 50 times | higher | 28.1 | 24.6 | -3.5 |
| Facts seen 27 times | higher | 22.2 | 18.3 | -3.9 |
| Rare facts, seen 7 times | higher | 10.4 | 8.9 | -1.5 |
| Confident made-up answers % | lower | 35.0 | 28.1 | -6.9 |
| Confidence on never-seen people | lower | 0.453 | 0.410 | -0.042 |
| Seen vs never seen | higher | 0.788 | 0.726 | -0.063 |
| How much a right note just before helps | higher | 32.4 | 34.7 | +2.3 |
| Right note made a right answer wrong % | lower | 2.5 | 1.5 | -1.0 |
| Right with the right note just before | higher | 54.2 | 56.3 | +2.1 |
| How much a right note 100 words earlier helps | higher | 10.4 | 17.4 | +7.0 |
| Never-seen people: right with the note | higher | 16.1 | 20.1 | +4.0 |
| Far-back, average of 100 and 400 | higher | 55.6 | 54.7 | -0.9 |
| Far-back 100 | higher | 76.8 | 64.9 | -11.8 |
| Far-back 400 | higher | 34.4 | 44.5 | +10.1 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)

Settings that differ: Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 45.6 | +14.8 |
| Facts seen 166 times | higher | 39.2 | 56.4 | +17.2 |
| Facts seen 50 times | higher | 30.7 | 45.7 | +15.0 |
| Facts seen 27 times | higher | 22.6 | 34.8 | +12.2 |
| Rare facts, seen 7 times | higher | 10.5 | 14.8 | +4.3 |
| Confident made-up answers % | lower | 31.0 | 25.8 | -5.2 |
| Confidence on never-seen people | lower | 0.423 | 0.406 | -0.017 |
| Seen vs never seen | higher | 0.767 | 0.862 | +0.095 |
| How much a right note just before helps | higher | 34.8 | 23.6 | -11.2 |
| Right note made a right answer wrong % | lower | 2.1 | 1.9 | -0.1 |
| Right with the right note just before | higher | 61.8 | 58.6 | -3.2 |
| How much a right note 100 words earlier helps | higher | 11.4 | 3.4 | -7.9 |
| Never-seen people: right with the note | higher | 16.3 | 15.6 | -0.6 |
| Far-back, average of 100 and 400 | higher | 52.5 | 50.3 | -2.2 |
| Far-back 100 | higher | 75.5 | 65.1 | -10.3 |
| Far-back 400 | higher | 29.6 | 35.5 | +5.9 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)

Settings that differ: Engram rate: 0.055 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 43.2 | +12.4 |
| Facts seen 166 times | higher | 39.2 | 53.4 | +14.2 |
| Facts seen 50 times | higher | 30.7 | 42.9 | +12.2 |
| Facts seen 27 times | higher | 22.6 | 33.4 | +10.8 |
| Rare facts, seen 7 times | higher | 10.5 | 13.8 | +3.3 |
| Confident made-up answers % | lower | 31.0 | 29.0 | -2.0 |
| Confidence on never-seen people | lower | 0.423 | 0.415 | -0.008 |
| Seen vs never seen | higher | 0.767 | 0.845 | +0.077 |
| How much a right note just before helps | higher | 34.8 | 28.3 | -6.5 |
| Right note made a right answer wrong % | lower | 2.1 | 2.1 | +0.0 |
| Right with the right note just before | higher | 61.8 | 59.5 | -2.3 |
| How much a right note 100 words earlier helps | higher | 11.4 | 5.2 | -6.2 |
| Never-seen people: right with the note | higher | 16.3 | 14.4 | -1.9 |
| Far-back, average of 100 and 400 | higher | 52.5 | 62.6 | +10.1 |
| Far-back 100 | higher | 75.5 | 80.1 | +4.6 |
| Far-back 400 | higher | 29.6 | 45.3 | +15.7 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)

Settings that differ: Engram rate: 0.055 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 33.2 | +2.3 |
| Facts seen 166 times | higher | 39.2 | 41.0 | +1.8 |
| Facts seen 50 times | higher | 30.7 | 32.6 | +1.9 |
| Facts seen 27 times | higher | 22.6 | 25.9 | +3.3 |
| Rare facts, seen 7 times | higher | 10.5 | 11.6 | +1.0 |
| Confident made-up answers % | lower | 31.0 | 28.1 | -2.9 |
| Confidence on never-seen people | lower | 0.423 | 0.416 | -0.007 |
| Seen vs never seen | higher | 0.767 | 0.803 | +0.035 |
| How much a right note just before helps | higher | 34.8 | 28.6 | -6.2 |
| Right note made a right answer wrong % | lower | 2.1 | 3.1 | +1.0 |
| Right with the right note just before | higher | 61.8 | 60.1 | -1.7 |
| How much a right note 100 words earlier helps | higher | 11.4 | 20.8 | +9.4 |
| Never-seen people: right with the note | higher | 16.3 | 18.9 | +2.6 |
| Far-back, average of 100 and 400 | higher | 52.5 | 47.5 | -5.1 |
| Far-back 100 | higher | 75.5 | 59.3 | -16.1 |
| Far-back 400 | higher | 29.6 | 35.6 | +6.0 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 29.1 | -1.7 |
| Facts seen 166 times | higher | 39.2 | 36.6 | -2.6 |
| Facts seen 50 times | higher | 30.7 | 29.2 | -1.5 |
| Facts seen 27 times | higher | 22.6 | 21.6 | -1.0 |
| Rare facts, seen 7 times | higher | 10.5 | 10.8 | +0.3 |
| Confident made-up answers % | lower | 31.0 | 24.0 | -7.0 |
| Confidence on never-seen people | lower | 0.423 | 0.383 | -0.040 |
| Seen vs never seen | higher | 0.767 | 0.788 | +0.021 |
| How much a right note just before helps | higher | 34.8 | 49.3 | +14.6 |
| Right note made a right answer wrong % | lower | 2.1 | 1.4 | -0.7 |
| Right with the right note just before | higher | 61.8 | 80.0 | +18.3 |
| How much a right note 100 words earlier helps | higher | 11.4 | 25.5 | +14.1 |
| Never-seen people: right with the note | higher | 16.3 | 53.6 | +37.4 |
| Far-back, average of 100 and 400 | higher | 52.5 | 46.8 | -5.7 |
| Far-back 100 | higher | 75.5 | 66.4 | -9.0 |
| Far-back 400 | higher | 29.6 | 27.2 | -2.4 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)

Settings that differ: Engram rate: 0.11 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 43.2 | -2.4 |
| Facts seen 166 times | higher | 56.4 | 53.4 | -3.0 |
| Facts seen 50 times | higher | 45.7 | 42.9 | -2.8 |
| Facts seen 27 times | higher | 34.8 | 33.4 | -1.4 |
| Rare facts, seen 7 times | higher | 14.8 | 13.8 | -1.0 |
| Confident made-up answers % | lower | 25.8 | 29.0 | +3.2 |
| Confidence on never-seen people | lower | 0.406 | 0.415 | +0.009 |
| Seen vs never seen | higher | 0.862 | 0.845 | -0.017 |
| How much a right note just before helps | higher | 23.6 | 28.3 | +4.7 |
| Right note made a right answer wrong % | lower | 1.9 | 2.1 | +0.1 |
| Right with the right note just before | higher | 58.6 | 59.5 | +0.9 |
| How much a right note 100 words earlier helps | higher | 3.4 | 5.2 | +1.8 |
| Never-seen people: right with the note | higher | 15.6 | 14.4 | -1.3 |
| Far-back, average of 100 and 400 | higher | 50.3 | 62.6 | +12.4 |
| Far-back 100 | higher | 65.1 | 80.1 | +14.9 |
| Far-back 400 | higher | 35.5 | 45.3 | +9.8 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)

Settings that differ: Engram rate: 0.11 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 33.2 | -12.4 |
| Facts seen 166 times | higher | 56.4 | 41.0 | -15.4 |
| Facts seen 50 times | higher | 45.7 | 32.6 | -13.1 |
| Facts seen 27 times | higher | 34.8 | 25.9 | -8.8 |
| Rare facts, seen 7 times | higher | 14.8 | 11.6 | -3.2 |
| Confident made-up answers % | lower | 25.8 | 28.1 | +2.3 |
| Confidence on never-seen people | lower | 0.406 | 0.416 | +0.010 |
| Seen vs never seen | higher | 0.862 | 0.803 | -0.059 |
| How much a right note just before helps | higher | 23.6 | 28.6 | +5.0 |
| Right note made a right answer wrong % | lower | 1.9 | 3.1 | +1.1 |
| Right with the right note just before | higher | 58.6 | 60.1 | +1.5 |
| How much a right note 100 words earlier helps | higher | 3.4 | 20.8 | +17.4 |
| Never-seen people: right with the note | higher | 15.6 | 18.9 | +3.3 |
| Far-back, average of 100 and 400 | higher | 50.3 | 47.5 | -2.8 |
| Far-back 100 | higher | 65.1 | 59.3 | -5.8 |
| Far-back 400 | higher | 35.5 | 35.6 | +0.1 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 64 wide -> none (dense)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 41.9 | -3.8 |
| Facts seen 166 times | higher | 56.4 | 50.5 | -5.9 |
| Facts seen 50 times | higher | 45.7 | 42.6 | -3.1 |
| Facts seen 27 times | higher | 34.8 | 32.5 | -2.3 |
| Rare facts, seen 7 times | higher | 14.8 | 14.0 | -0.8 |
| Confident made-up answers % | lower | 25.8 | 30.5 | +4.7 |
| Confidence on never-seen people | lower | 0.406 | 0.429 | +0.023 |
| Seen vs never seen | higher | 0.862 | 0.852 | -0.010 |
| How much a right note just before helps | higher | 23.6 | 23.6 | +0.1 |
| Right note made a right answer wrong % | lower | 1.9 | 2.6 | +0.7 |
| Right with the right note just before | higher | 58.6 | 60.8 | +2.3 |
| How much a right note 100 words earlier helps | higher | 3.4 | 3.3 | -0.2 |
| Never-seen people: right with the note | higher | 15.6 | 10.8 | -4.9 |
| Far-back, average of 100 and 400 | higher | 50.3 | 59.1 | +8.8 |
| Far-back 100 | higher | 65.1 | 81.1 | +16.0 |
| Far-back 400 | higher | 35.5 | 37.2 | +1.7 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)

Settings that differ: Engram rate: 0.08 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 33.2 | -10.1 |
| Facts seen 166 times | higher | 53.4 | 41.0 | -12.4 |
| Facts seen 50 times | higher | 42.9 | 32.6 | -10.4 |
| Facts seen 27 times | higher | 33.4 | 25.9 | -7.5 |
| Rare facts, seen 7 times | higher | 13.8 | 11.6 | -2.2 |
| Confident made-up answers % | lower | 29.0 | 28.1 | -0.9 |
| Confidence on never-seen people | lower | 0.415 | 0.416 | +0.001 |
| Seen vs never seen | higher | 0.845 | 0.803 | -0.042 |
| How much a right note just before helps | higher | 28.3 | 28.6 | +0.3 |
| Right note made a right answer wrong % | lower | 2.1 | 3.1 | +1.0 |
| Right with the right note just before | higher | 59.5 | 60.1 | +0.6 |
| How much a right note 100 words earlier helps | higher | 5.2 | 20.8 | +15.6 |
| Never-seen people: right with the note | higher | 14.4 | 18.9 | +4.5 |
| Far-back, average of 100 and 400 | higher | 62.6 | 47.5 | -15.2 |
| Far-back 100 | higher | 80.1 | 59.3 | -20.7 |
| Far-back 400 | higher | 45.3 | 35.6 | -9.7 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Engram rate: 0.08 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 29.1 | -14.1 |
| Facts seen 166 times | higher | 53.4 | 36.6 | -16.8 |
| Facts seen 50 times | higher | 42.9 | 29.2 | -13.7 |
| Facts seen 27 times | higher | 33.4 | 21.6 | -11.8 |
| Rare facts, seen 7 times | higher | 13.8 | 10.8 | -2.9 |
| Confident made-up answers % | lower | 29.0 | 24.0 | -5.0 |
| Confidence on never-seen people | lower | 0.415 | 0.383 | -0.032 |
| Seen vs never seen | higher | 0.845 | 0.788 | -0.056 |
| How much a right note just before helps | higher | 28.3 | 49.3 | +21.1 |
| Right note made a right answer wrong % | lower | 2.1 | 1.4 | -0.7 |
| Right with the right note just before | higher | 59.5 | 80.0 | +20.5 |
| How much a right note 100 words earlier helps | higher | 5.2 | 25.5 | +20.3 |
| Never-seen people: right with the note | higher | 14.4 | 53.6 | +39.3 |
| Far-back, average of 100 and 400 | higher | 62.6 | 46.8 | -15.9 |
| Far-back 100 | higher | 80.1 | 66.4 | -13.6 |
| Far-back 400 | higher | 45.3 | 27.2 | -18.1 |

## A: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)
## B: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)

Settings that differ: Engram rate: 0.11 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 38.5 | 37.7 | -0.8 |
| Facts seen 166 times | higher | 45.6 | 46.8 | +1.2 |
| Facts seen 50 times | higher | 38.6 | 37.9 | -0.8 |
| Facts seen 27 times | higher | 31.4 | 28.4 | -2.9 |
| Rare facts, seen 7 times | higher | 13.6 | 11.9 | -1.7 |
| Confident made-up answers % | lower | 28.9 | 31.5 | +2.7 |
| Confidence on never-seen people | lower | 0.414 | 0.432 | +0.018 |
| Seen vs never seen | higher | 0.840 | 0.829 | -0.011 |
| How much a right note just before helps | higher | 8.9 | 34.0 | +25.1 |
| Right note made a right answer wrong % | lower | 4.6 | 1.4 | -3.2 |
| Right with the right note just before | higher | 48.8 | 58.9 | +10.1 |
| How much a right note 100 words earlier helps | higher | 2.9 | 1.7 | -1.3 |
| Never-seen people: right with the note | higher | 11.9 | 12.4 | +0.5 |
| Far-back, average of 100 and 400 | higher | 63.1 | 61.0 | -2.1 |
| Far-back 100 | higher | 73.3 | 80.6 | +7.3 |
| Far-back 400 | higher | 52.9 | 41.4 | -11.6 |

## A: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Engram rate: 0.095 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 33.2 | 29.1 | -4.0 |
| Facts seen 166 times | higher | 41.0 | 36.6 | -4.4 |
| Facts seen 50 times | higher | 32.6 | 29.2 | -3.4 |
| Facts seen 27 times | higher | 25.9 | 21.6 | -4.3 |
| Rare facts, seen 7 times | higher | 11.6 | 10.8 | -0.7 |
| Confident made-up answers % | lower | 28.1 | 24.0 | -4.1 |
| Confidence on never-seen people | lower | 0.416 | 0.383 | -0.033 |
| Seen vs never seen | higher | 0.803 | 0.788 | -0.014 |
| How much a right note just before helps | higher | 28.6 | 49.3 | +20.8 |
| Right note made a right answer wrong % | lower | 3.1 | 1.4 | -1.7 |
| Right with the right note just before | higher | 60.1 | 80.0 | +19.9 |
| How much a right note 100 words earlier helps | higher | 20.8 | 25.5 | +4.7 |
| Never-seen people: right with the note | higher | 18.9 | 53.6 | +34.8 |
| Far-back, average of 100 and 400 | higher | 47.5 | 46.8 | -0.7 |
| Far-back 100 | higher | 59.3 | 66.4 | +7.1 |
| Far-back 400 | higher | 35.6 | 27.2 | -8.4 |

## A: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Experts: none (dense) -> 16, 4 used, 64 wide

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 41.9 | 29.1 | -12.7 |
| Facts seen 166 times | higher | 50.5 | 36.6 | -13.9 |
| Facts seen 50 times | higher | 42.6 | 29.2 | -13.4 |
| Facts seen 27 times | higher | 32.5 | 21.6 | -10.9 |
| Rare facts, seen 7 times | higher | 14.0 | 10.8 | -3.2 |
| Confident made-up answers % | lower | 30.5 | 24.0 | -6.5 |
| Confidence on never-seen people | lower | 0.429 | 0.383 | -0.046 |
| Seen vs never seen | higher | 0.852 | 0.788 | -0.064 |
| How much a right note just before helps | higher | 23.6 | 49.3 | +25.7 |
| Right note made a right answer wrong % | lower | 2.6 | 1.4 | -1.2 |
| Right with the right note just before | higher | 60.8 | 80.0 | +19.2 |
| How much a right note 100 words earlier helps | higher | 3.3 | 25.5 | +22.2 |
| Never-seen people: right with the note | higher | 10.8 | 53.6 | +42.9 |
| Far-back, average of 100 and 400 | higher | 59.1 | 46.8 | -12.3 |
| Far-back 100 | higher | 81.1 | 66.4 | -14.7 |
| Far-back 400 | higher | 37.2 | 27.2 | -10.0 |

## A: Whole text, dense (no experts) (seed 1; run `t50_A_dense`)
## B: Whole text, experts + exact copies of the biggest weights (seed 1; run `t50_G_exact`)

Settings that differ: Experts: none (dense) -> 16, 4 used, 74 wide; Exact copies: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 18.7 | -0.4 |
| Facts seen 166 times | higher | 22.8 | 21.5 | -1.3 |
| Facts seen 50 times | higher | 18.9 | 19.3 | +0.4 |
| Facts seen 27 times | higher | 15.6 | 15.3 | -0.3 |
| Rare facts, seen 7 times | higher | 9.9 | 8.8 | -1.2 |
| Confident made-up answers % | lower | 27.9 | 35.3 | +7.4 |
| Confidence on never-seen people | lower | 0.406 | 0.452 | +0.046 |
| Seen vs never seen | higher | 0.688 | 0.696 | +0.008 |
| How much a right note just before helps | higher | 50.1 | 43.5 | -6.6 |
| Right note made a right answer wrong % | lower | 1.1 | 1.8 | +0.8 |
| Right with the right note just before | higher | 73.8 | 69.1 | -4.8 |
| How much a right note 100 words earlier helps | higher | 44.1 | 13.3 | -30.8 |
| Never-seen people: right with the note | higher | 31.8 | 10.4 | -21.4 |
| Far-back, average of 100 and 400 | higher | 42.3 | 47.1 | +4.9 |
| Far-back 100 | higher | 59.1 | 64.8 | +5.8 |
| Far-back 400 | higher | 25.4 | 29.4 | +4.0 |

## A: Whole text, dense (no experts) (seed 1; run `t50_A_dense`)
## B: Look back 256, no Engram (seed 1; run `t50_C_local`)

Settings that differ: Look back: whole text -> 256 words; Experts: none (dense) -> 16, 4 used, 74 wide

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 19.1 | +0.0 |
| Facts seen 166 times | higher | 22.8 | 22.3 | -0.5 |
| Facts seen 50 times | higher | 18.9 | 19.3 | +0.4 |
| Facts seen 27 times | higher | 15.6 | 15.8 | +0.2 |
| Rare facts, seen 7 times | higher | 9.9 | 9.5 | -0.4 |
| Confident made-up answers % | lower | 27.9 | 32.8 | +4.9 |
| Confidence on never-seen people | lower | 0.406 | 0.434 | +0.028 |
| Seen vs never seen | higher | 0.688 | 0.696 | +0.009 |
| How much a right note just before helps | higher | 50.1 | 36.0 | -14.1 |
| Right note made a right answer wrong % | lower | 1.1 | 2.8 | +1.7 |
| Right with the right note just before | higher | 73.8 | 62.2 | -11.6 |
| How much a right note 100 words earlier helps | higher | 44.1 | 22.9 | -21.2 |
| Never-seen people: right with the note | higher | 31.8 | 19.5 | -12.3 |
| Far-back, average of 100 and 400 | higher | 42.3 | 43.0 | +0.8 |
| Far-back 100 | higher | 59.1 | 57.6 | -1.5 |
| Far-back 400 | higher | 25.4 | 28.4 | +3.0 |

## A: Whole text, dense (no experts) (seed 1; run `t50_A_dense`)
## B: Look back 512, no Engram (seed 1; run `t50_C2_local512`)

Settings that differ: Look back: whole text -> 512 words; Experts: none (dense) -> 16, 4 used, 74 wide

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 18.8 | -0.3 |
| Facts seen 166 times | higher | 22.8 | 22.0 | -0.8 |
| Facts seen 50 times | higher | 18.9 | 18.6 | -0.3 |
| Facts seen 27 times | higher | 15.6 | 15.8 | +0.2 |
| Rare facts, seen 7 times | higher | 9.9 | 8.8 | -1.1 |
| Confident made-up answers % | lower | 27.9 | 39.1 | +11.2 |
| Confidence on never-seen people | lower | 0.406 | 0.472 | +0.066 |
| Seen vs never seen | higher | 0.688 | 0.703 | +0.015 |
| How much a right note just before helps | higher | 50.1 | 37.4 | -12.7 |
| Right note made a right answer wrong % | lower | 1.1 | 1.9 | +0.8 |
| Right with the right note just before | higher | 73.8 | 60.8 | -13.0 |
| How much a right note 100 words earlier helps | higher | 44.1 | 20.6 | -23.5 |
| Never-seen people: right with the note | higher | 31.8 | 14.6 | -17.1 |
| Far-back, average of 100 and 400 | higher | 42.3 | 43.8 | +1.6 |
| Far-back 100 | higher | 59.1 | 57.3 | -1.8 |
| Far-back 400 | higher | 25.4 | 30.3 | +4.9 |

## A: Whole text, 16 experts, before the speed fixes (seed 1; run `t50_B_experts`)
## B: Look back 256 + sink, no Engram (seed 1; run `t50_D_local_sink`)

Settings that differ: Look back: whole text -> 256 words; Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.4 | 24.2 | +1.8 |
| Facts seen 166 times | higher | 27.0 | 28.3 | +1.3 |
| Facts seen 50 times | higher | 22.4 | 24.4 | +2.0 |
| Facts seen 27 times | higher | 18.0 | 20.0 | +2.1 |
| Rare facts, seen 7 times | higher | 9.8 | 10.6 | +0.8 |
| Confident made-up answers % | lower | 35.1 | 34.6 | -0.6 |
| Confidence on never-seen people | lower | 0.453 | 0.447 | -0.006 |
| Seen vs never seen | higher | 0.679 | 0.768 | +0.090 |
| How much a right note just before helps | higher | 34.6 | 34.4 | -0.2 |
| Right note made a right answer wrong % | lower | 1.9 | 1.8 | -0.1 |
| Right with the right note just before | higher | 64.5 | 65.3 | +0.8 |
| How much a right note 100 words earlier helps | higher | 22.1 | 11.6 | -10.6 |
| Never-seen people: right with the note | higher | 16.8 | 12.0 | -4.8 |
| Far-back, average of 100 and 400 | higher | 47.0 | 60.8 | +13.8 |
| Far-back 100 | higher | 64.9 | 77.8 | +12.9 |
| Far-back 400 | higher | 29.1 | 43.7 | +14.6 |

## A: Whole text, 16 experts, before the speed fixes (seed 1; run `t50_B_experts`)
## B: 512 + sink, no Engram (seed 1; run `t50_sink512_noengram`)

Settings that differ: Look back: whole text -> 512 words; Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.4 | 19.4 | -3.1 |
| Facts seen 166 times | higher | 27.0 | 21.7 | -5.2 |
| Facts seen 50 times | higher | 22.4 | 19.8 | -2.5 |
| Facts seen 27 times | higher | 18.0 | 16.6 | -1.4 |
| Rare facts, seen 7 times | higher | 9.8 | 10.0 | +0.2 |
| Confident made-up answers % | lower | 35.1 | 36.9 | +1.8 |
| Confidence on never-seen people | lower | 0.453 | 0.454 | +0.001 |
| Seen vs never seen | higher | 0.679 | 0.697 | +0.018 |
| How much a right note just before helps | higher | 34.6 | 38.6 | +4.1 |
| Right note made a right answer wrong % | lower | 1.9 | 2.2 | +0.3 |
| Right with the right note just before | higher | 64.5 | 63.4 | -1.1 |
| How much a right note 100 words earlier helps | higher | 22.1 | 15.6 | -6.6 |
| Never-seen people: right with the note | higher | 16.8 | 16.6 | -0.1 |
| Far-back, average of 100 and 400 | higher | 47.0 | 40.7 | -6.3 |
| Far-back 100 | higher | 64.9 | 63.2 | -1.7 |
| Far-back 400 | higher | 29.1 | 18.1 | -10.9 |

## A: Whole text, experts + exact copies of the biggest weights (seed 1; run `t50_G_exact`)
## B: Look back 256, no Engram (seed 1; run `t50_C_local`)

Settings that differ: Look back: whole text -> 256 words; Exact copies: yes -> no

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 18.7 | 19.1 | +0.5 |
| Facts seen 166 times | higher | 21.5 | 22.3 | +0.8 |
| Facts seen 50 times | higher | 19.3 | 19.3 | +0.0 |
| Facts seen 27 times | higher | 15.3 | 15.8 | +0.5 |
| Rare facts, seen 7 times | higher | 8.8 | 9.5 | +0.8 |
| Confident made-up answers % | lower | 35.3 | 32.8 | -2.5 |
| Confidence on never-seen people | lower | 0.452 | 0.434 | -0.018 |
| Seen vs never seen | higher | 0.696 | 0.696 | +0.000 |
| How much a right note just before helps | higher | 43.5 | 36.0 | -7.5 |
| Right note made a right answer wrong % | lower | 1.8 | 2.8 | +0.9 |
| Right with the right note just before | higher | 69.1 | 62.2 | -6.9 |
| How much a right note 100 words earlier helps | higher | 13.3 | 22.9 | +9.6 |
| Never-seen people: right with the note | higher | 10.4 | 19.5 | +9.1 |
| Far-back, average of 100 and 400 | higher | 47.1 | 43.0 | -4.1 |
| Far-back 100 | higher | 64.8 | 57.6 | -7.3 |
| Far-back 400 | higher | 29.4 | 28.4 | -1.0 |

## A: Whole text, experts + exact copies of the biggest weights (seed 1; run `t50_G_exact`)
## B: Look back 512, no Engram (seed 1; run `t50_C2_local512`)

Settings that differ: Look back: whole text -> 512 words; Exact copies: yes -> no

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 18.7 | 18.8 | +0.1 |
| Facts seen 166 times | higher | 21.5 | 22.0 | +0.5 |
| Facts seen 50 times | higher | 19.3 | 18.6 | -0.7 |
| Facts seen 27 times | higher | 15.3 | 15.8 | +0.6 |
| Rare facts, seen 7 times | higher | 8.8 | 8.8 | +0.1 |
| Confident made-up answers % | lower | 35.3 | 39.1 | +3.8 |
| Confidence on never-seen people | lower | 0.452 | 0.472 | +0.020 |
| Seen vs never seen | higher | 0.696 | 0.703 | +0.007 |
| How much a right note just before helps | higher | 43.5 | 37.4 | -6.1 |
| Right note made a right answer wrong % | lower | 1.8 | 1.9 | +0.1 |
| Right with the right note just before | higher | 69.1 | 60.8 | -8.3 |
| How much a right note 100 words earlier helps | higher | 13.3 | 20.6 | +7.3 |
| Never-seen people: right with the note | higher | 10.4 | 14.6 | +4.3 |
| Far-back, average of 100 and 400 | higher | 47.1 | 43.8 | -3.3 |
| Far-back 100 | higher | 64.8 | 57.3 | -7.6 |
| Far-back 400 | higher | 29.4 | 30.3 | +0.9 |

## A: Whole text, no Engram (seed 1; run `t50_B2_new`)
## B: Look back 256 + sink, no Engram (seed 1; run `t50_D_local_sink`)

Settings that differ: Look back: whole text -> 256 words; Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.2 | 24.2 | +2.1 |
| Facts seen 166 times | higher | 25.2 | 28.3 | +3.0 |
| Facts seen 50 times | higher | 22.4 | 24.4 | +1.9 |
| Facts seen 27 times | higher | 18.8 | 20.0 | +1.2 |
| Rare facts, seen 7 times | higher | 10.2 | 10.6 | +0.4 |
| Confident made-up answers % | lower | 38.2 | 34.6 | -3.6 |
| Confidence on never-seen people | lower | 0.469 | 0.447 | -0.022 |
| Seen vs never seen | higher | 0.717 | 0.768 | +0.052 |
| How much a right note just before helps | higher | 38.4 | 34.4 | -4.0 |
| Right note made a right answer wrong % | lower | 1.5 | 1.8 | +0.3 |
| Right with the right note just before | higher | 66.9 | 65.3 | -1.6 |
| How much a right note 100 words earlier helps | higher | 25.0 | 11.6 | -13.4 |
| Never-seen people: right with the note | higher | 16.6 | 12.0 | -4.6 |
| Far-back, average of 100 and 400 | higher | 47.8 | 60.8 | +13.0 |
| Far-back 100 | higher | 63.3 | 77.8 | +14.6 |
| Far-back 400 | higher | 32.3 | 43.7 | +11.3 |

## A: Whole text, no Engram (seed 1; run `t50_B2_new`)
## B: 512 + sink, no Engram (seed 1; run `t50_sink512_noengram`)

Settings that differ: Look back: whole text -> 512 words; Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 22.2 | 19.4 | -2.8 |
| Facts seen 166 times | higher | 25.2 | 21.7 | -3.5 |
| Facts seen 50 times | higher | 22.4 | 19.8 | -2.6 |
| Facts seen 27 times | higher | 18.8 | 16.6 | -2.3 |
| Rare facts, seen 7 times | higher | 10.2 | 10.0 | -0.2 |
| Confident made-up answers % | lower | 38.2 | 36.9 | -1.3 |
| Confidence on never-seen people | lower | 0.469 | 0.454 | -0.015 |
| Seen vs never seen | higher | 0.717 | 0.697 | -0.020 |
| How much a right note just before helps | higher | 38.4 | 38.6 | +0.3 |
| Right note made a right answer wrong % | lower | 1.5 | 2.2 | +0.7 |
| Right with the right note just before | higher | 66.9 | 63.4 | -3.6 |
| How much a right note 100 words earlier helps | higher | 25.0 | 15.6 | -9.4 |
| Never-seen people: right with the note | higher | 16.6 | 16.6 | +0.0 |
| Far-back, average of 100 and 400 | higher | 47.8 | 40.7 | -7.1 |
| Far-back 100 | higher | 63.3 | 63.2 | -0.0 |
| Far-back 400 | higher | 32.3 | 18.1 | -14.2 |

## A: Look back 256, no Engram (seed 1; run `t50_C_local`)
## B: 512 + sink, no Engram (seed 1; run `t50_sink512_noengram`)

Settings that differ: Look back: 256 words -> 512 words; Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 19.4 | +0.3 |
| Facts seen 166 times | higher | 22.3 | 21.7 | -0.6 |
| Facts seen 50 times | higher | 19.3 | 19.8 | +0.5 |
| Facts seen 27 times | higher | 15.8 | 16.6 | +0.8 |
| Rare facts, seen 7 times | higher | 9.5 | 10.0 | +0.5 |
| Confident made-up answers % | lower | 32.8 | 36.9 | +4.1 |
| Confidence on never-seen people | lower | 0.434 | 0.454 | +0.020 |
| Seen vs never seen | higher | 0.696 | 0.697 | +0.001 |
| How much a right note just before helps | higher | 36.0 | 38.6 | +2.6 |
| Right note made a right answer wrong % | lower | 2.8 | 2.2 | -0.6 |
| Right with the right note just before | higher | 62.2 | 63.4 | +1.2 |
| How much a right note 100 words earlier helps | higher | 22.9 | 15.6 | -7.4 |
| Never-seen people: right with the note | higher | 19.5 | 16.6 | -2.9 |
| Far-back, average of 100 and 400 | higher | 43.0 | 40.7 | -2.4 |
| Far-back 100 | higher | 57.6 | 63.2 | +5.6 |
| Far-back 400 | higher | 28.4 | 18.1 | -10.3 |

## A: Look back 512, no Engram (seed 1; run `t50_C2_local512`)
## B: Look back 256 + sink, no Engram (seed 1; run `t50_D_local_sink`)

Settings that differ: Look back: 512 words -> 256 words; Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 18.8 | 24.2 | +5.4 |
| Facts seen 166 times | higher | 22.0 | 28.3 | +6.3 |
| Facts seen 50 times | higher | 18.6 | 24.4 | +5.8 |
| Facts seen 27 times | higher | 15.8 | 20.0 | +4.2 |
| Rare facts, seen 7 times | higher | 8.8 | 10.6 | +1.7 |
| Confident made-up answers % | lower | 39.1 | 34.6 | -4.5 |
| Confidence on never-seen people | lower | 0.472 | 0.447 | -0.025 |
| Seen vs never seen | higher | 0.703 | 0.768 | +0.066 |
| How much a right note just before helps | higher | 37.4 | 34.4 | -3.1 |
| Right note made a right answer wrong % | lower | 1.9 | 1.8 | -0.1 |
| Right with the right note just before | higher | 60.8 | 65.3 | +4.5 |
| How much a right note 100 words earlier helps | higher | 20.6 | 11.6 | -9.1 |
| Never-seen people: right with the note | higher | 14.6 | 12.0 | -2.6 |
| Far-back, average of 100 and 400 | higher | 43.8 | 60.8 | +17.0 |
| Far-back 100 | higher | 57.3 | 77.8 | +20.6 |
| Far-back 400 | higher | 30.3 | 43.7 | +13.3 |

## A: Whole text, no Engram (seed 2; run `t50_B2_s2`)
## B: 512 + sink, no Engram (seed 2; run `t50_sink512_noengram_s2`)

Settings that differ: Look back: whole text -> 512 words; Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 21.2 | 34.7 | +13.6 |
| Facts seen 166 times | higher | 25.9 | 40.0 | +14.1 |
| Facts seen 50 times | higher | 20.6 | 36.1 | +15.4 |
| Facts seen 27 times | higher | 17.0 | 28.1 | +11.1 |
| Rare facts, seen 7 times | higher | 8.6 | 13.1 | +4.5 |
| Confident made-up answers % | lower | 33.4 | 33.4 | -0.1 |
| Confidence on never-seen people | lower | 0.441 | 0.442 | +0.001 |
| Seen vs never seen | higher | 0.691 | 0.823 | +0.132 |
| How much a right note just before helps | higher | 32.1 | 26.5 | -5.6 |
| Right note made a right answer wrong % | lower | 1.5 | 3.4 | +1.9 |
| Right with the right note just before | higher | 60.9 | 57.3 | -3.6 |
| How much a right note 100 words earlier helps | higher | 26.7 | 16.1 | -10.6 |
| Never-seen people: right with the note | higher | 13.1 | 10.9 | -2.3 |
| Far-back, average of 100 and 400 | higher | 45.5 | 41.7 | -3.9 |
| Far-back 100 | higher | 63.6 | 56.9 | -6.7 |
| Far-back 400 | higher | 27.5 | 26.5 | -1.0 |

## A: Look back 256, no Engram (seed 2; run `t50_C_s2`)
## B: 512 + sink, no Engram (seed 2; run `t50_sink512_noengram_s2`)

Settings that differ: Look back: 256 words -> 512 words; Sink: no -> yes

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 12.4 | 34.7 | +22.3 |
| Facts seen 166 times | higher | 15.0 | 40.0 | +25.0 |
| Facts seen 50 times | higher | 12.3 | 36.1 | +23.8 |
| Facts seen 27 times | higher | 10.0 | 28.1 | +18.1 |
| Rare facts, seen 7 times | higher | 7.8 | 13.1 | +5.3 |
| Confident made-up answers % | lower | 33.8 | 33.4 | -0.4 |
| Confidence on never-seen people | lower | 0.439 | 0.442 | +0.003 |
| Seen vs never seen | higher | 0.581 | 0.823 | +0.242 |
| How much a right note just before helps | higher | 56.8 | 26.5 | -30.3 |
| Right note made a right answer wrong % | lower | 0.6 | 3.4 | +2.8 |
| Right with the right note just before | higher | 66.3 | 57.3 | -9.0 |
| How much a right note 100 words earlier helps | higher | 37.6 | 16.1 | -21.4 |
| Never-seen people: right with the note | higher | 22.1 | 10.9 | -11.3 |
| Far-back, average of 100 and 400 | higher | 48.2 | 41.7 | -6.5 |
| Far-back 100 | higher | 64.4 | 56.9 | -7.5 |
| Far-back 400 | higher | 32.0 | 26.5 | -5.5 |

## A: 256 + sink + Engram once (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_once`)
## B: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)

Settings that differ: Look back: 256 words -> 512 words; Engram: first loop only -> every loop

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 31.7 | 44.2 | +12.5 |
| Facts seen 166 times | higher | 40.2 | 53.9 | +13.7 |
| Facts seen 50 times | higher | 30.1 | 44.2 | +14.1 |
| Facts seen 27 times | higher | 24.8 | 34.4 | +9.6 |
| Rare facts, seen 7 times | higher | 10.8 | 13.7 | +2.9 |
| Confident made-up answers % | lower | 26.0 | 29.6 | +3.6 |
| Confidence on never-seen people | lower | 0.402 | 0.419 | +0.018 |
| Seen vs never seen | higher | 0.791 | 0.844 | +0.052 |
| How much a right note just before helps | higher | 37.6 | 23.2 | -14.4 |
| Right note made a right answer wrong % | lower | 2.9 | 4.1 | +1.2 |
| Right with the right note just before | higher | 56.9 | 58.1 | +1.3 |
| How much a right note 100 words earlier helps | higher | 6.0 | 5.8 | -0.2 |
| Never-seen people: right with the note | higher | 14.0 | 16.3 | +2.3 |
| Far-back, average of 100 and 400 | higher | 60.8 | 47.0 | -13.8 |
| Far-back 100 | higher | 72.3 | 67.4 | -4.8 |
| Far-back 400 | higher | 49.4 | 26.5 | -22.9 |

## A: 256 + sink + Engram once (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_once`)
## B: Engram 6.9%, rate 0.055, read in loops 1-2 only (seed 1; run `t50_sink512_engram_reads2`)

Settings that differ: Look back: 256 words -> 512 words; Engram: first loop only -> loops 1-2

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 31.7 | 39.9 | +8.2 |
| Facts seen 166 times | higher | 40.2 | 48.5 | +8.3 |
| Facts seen 50 times | higher | 30.1 | 39.7 | +9.6 |
| Facts seen 27 times | higher | 24.8 | 31.6 | +6.8 |
| Rare facts, seen 7 times | higher | 10.8 | 13.9 | +3.0 |
| Confident made-up answers % | lower | 26.0 | 30.1 | +4.1 |
| Confidence on never-seen people | lower | 0.402 | 0.424 | +0.023 |
| Seen vs never seen | higher | 0.791 | 0.832 | +0.041 |
| How much a right note just before helps | higher | 37.6 | 27.2 | -10.4 |
| Right note made a right answer wrong % | lower | 2.9 | 3.3 | +0.4 |
| Right with the right note just before | higher | 56.9 | 52.3 | -4.6 |
| How much a right note 100 words earlier helps | higher | 6.0 | 8.4 | +2.4 |
| Never-seen people: right with the note | higher | 14.0 | 16.0 | +2.0 |
| Far-back, average of 100 and 400 | higher | 60.8 | 55.4 | -5.4 |
| Far-back 100 | higher | 72.3 | 76.1 | +3.9 |
| Far-back 400 | higher | 49.4 | 34.6 | -14.8 |

## A: 256 + sink + Engram every loop (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_loops`)
## B: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)

Settings that differ: Look back: 256 words -> 512 words; Engram rate: 0.055 -> 0.011

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 40.3 | 29.2 | -11.0 |
| Facts seen 166 times | higher | 50.3 | 37.4 | -12.8 |
| Facts seen 50 times | higher | 40.2 | 28.1 | -12.2 |
| Facts seen 27 times | higher | 30.3 | 22.2 | -8.1 |
| Rare facts, seen 7 times | higher | 12.7 | 10.4 | -2.3 |
| Confident made-up answers % | lower | 31.9 | 35.0 | +3.1 |
| Confidence on never-seen people | lower | 0.435 | 0.453 | +0.018 |
| Seen vs never seen | higher | 0.825 | 0.788 | -0.037 |
| How much a right note just before helps | higher | 19.9 | 32.4 | +12.5 |
| Right note made a right answer wrong % | lower | 3.1 | 2.5 | -0.6 |
| Right with the right note just before | higher | 58.1 | 54.2 | -3.9 |
| How much a right note 100 words earlier helps | higher | 4.9 | 10.4 | +5.4 |
| Never-seen people: right with the note | higher | 13.0 | 16.1 | +3.1 |
| Far-back, average of 100 and 400 | higher | 56.9 | 55.6 | -1.3 |
| Far-back 100 | higher | 70.1 | 76.8 | +6.7 |
| Far-back 400 | higher | 43.7 | 34.4 | -9.3 |

## A: 256 + sink + Engram every loop (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_loops`)
## B: Engram 6.9%, rate 0.055, read in loops 1-2 only (seed 1; run `t50_sink512_engram_reads2`)

Settings that differ: Look back: 256 words -> 512 words; Engram: every loop -> loops 1-2

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 40.3 | 39.9 | -0.3 |
| Facts seen 166 times | higher | 50.3 | 48.5 | -1.8 |
| Facts seen 50 times | higher | 40.2 | 39.7 | -0.5 |
| Facts seen 27 times | higher | 30.3 | 31.6 | +1.3 |
| Rare facts, seen 7 times | higher | 12.7 | 13.9 | +1.2 |
| Confident made-up answers % | lower | 31.9 | 30.1 | -1.8 |
| Confidence on never-seen people | lower | 0.435 | 0.424 | -0.010 |
| Seen vs never seen | higher | 0.825 | 0.832 | +0.007 |
| How much a right note just before helps | higher | 19.9 | 27.2 | +7.3 |
| Right note made a right answer wrong % | lower | 3.1 | 3.3 | +0.3 |
| Right with the right note just before | higher | 58.1 | 52.3 | -5.8 |
| How much a right note 100 words earlier helps | higher | 4.9 | 8.4 | +3.5 |
| Never-seen people: right with the note | higher | 13.0 | 16.0 | +3.0 |
| Far-back, average of 100 and 400 | higher | 56.9 | 55.4 | -1.5 |
| Far-back 100 | higher | 70.1 | 76.1 | +6.0 |
| Far-back 400 | higher | 43.7 | 34.6 | -9.1 |

## A: 256 + sink + Engram every loop (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_loops`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Look back: 256 words -> 512 words; Engram rate: 0.055 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 40.3 | 25.1 | -15.1 |
| Facts seen 166 times | higher | 50.3 | 32.6 | -17.7 |
| Facts seen 50 times | higher | 40.2 | 24.6 | -15.7 |
| Facts seen 27 times | higher | 30.3 | 18.3 | -12.0 |
| Rare facts, seen 7 times | higher | 12.7 | 8.9 | -3.8 |
| Confident made-up answers % | lower | 31.9 | 28.1 | -3.8 |
| Confidence on never-seen people | lower | 0.435 | 0.410 | -0.024 |
| Seen vs never seen | higher | 0.825 | 0.726 | -0.099 |
| How much a right note just before helps | higher | 19.9 | 34.7 | +14.8 |
| Right note made a right answer wrong % | lower | 3.1 | 1.5 | -1.6 |
| Right with the right note just before | higher | 58.1 | 56.3 | -1.9 |
| How much a right note 100 words earlier helps | higher | 4.9 | 17.4 | +12.4 |
| Never-seen people: right with the note | higher | 13.0 | 20.1 | +7.1 |
| Far-back, average of 100 and 400 | higher | 56.9 | 54.7 | -2.2 |
| Far-back 100 | higher | 70.1 | 64.9 | -5.2 |
| Far-back 400 | higher | 43.7 | 44.5 | +0.8 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 30.9 | -13.3 |
| Facts seen 166 times | higher | 53.9 | 39.2 | -14.8 |
| Facts seen 50 times | higher | 44.2 | 30.7 | -13.5 |
| Facts seen 27 times | higher | 34.4 | 22.6 | -11.8 |
| Rare facts, seen 7 times | higher | 13.7 | 10.5 | -3.2 |
| Confident made-up answers % | lower | 29.6 | 31.0 | +1.4 |
| Confidence on never-seen people | lower | 0.419 | 0.423 | +0.004 |
| Seen vs never seen | higher | 0.844 | 0.767 | -0.077 |
| How much a right note just before helps | higher | 23.2 | 34.8 | +11.6 |
| Right note made a right answer wrong % | lower | 4.1 | 2.1 | -2.0 |
| Right with the right note just before | higher | 58.1 | 61.8 | +3.6 |
| How much a right note 100 words earlier helps | higher | 5.8 | 11.4 | +5.6 |
| Never-seen people: right with the note | higher | 16.3 | 16.3 | +0.0 |
| Far-back, average of 100 and 400 | higher | 47.0 | 52.5 | +5.5 |
| Far-back 100 | higher | 67.4 | 75.5 | +8.0 |
| Far-back 400 | higher | 26.5 | 29.6 | +3.0 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 9.5%, rate 0.055, 2 key/value sets (seed 1; run `t50_sink512_engram_kv2`)

Settings that differ: Key/value sets: 3 -> 2; Engram share: 6.9% (5791 rows) -> 9.5% (8293 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 32.6 | -11.6 |
| Facts seen 166 times | higher | 53.9 | 39.9 | -14.1 |
| Facts seen 50 times | higher | 44.2 | 32.5 | -11.6 |
| Facts seen 27 times | higher | 34.4 | 25.4 | -9.0 |
| Rare facts, seen 7 times | higher | 13.7 | 11.1 | -2.6 |
| Confident made-up answers % | lower | 29.6 | 25.8 | -3.7 |
| Confidence on never-seen people | lower | 0.419 | 0.389 | -0.030 |
| Seen vs never seen | higher | 0.844 | 0.791 | -0.053 |
| How much a right note just before helps | higher | 23.2 | 33.1 | +9.9 |
| Right note made a right answer wrong % | lower | 4.1 | 1.7 | -2.4 |
| Right with the right note just before | higher | 58.1 | 60.6 | +2.5 |
| How much a right note 100 words earlier helps | higher | 5.8 | 8.6 | +2.8 |
| Never-seen people: right with the note | higher | 16.3 | 19.6 | +3.4 |
| Far-back, average of 100 and 400 | higher | 47.0 | 65.0 | +18.1 |
| Far-back 100 | higher | 67.4 | 77.7 | +10.3 |
| Far-back 400 | higher | 26.5 | 52.4 | +25.9 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 6.9%, rate 0.055, read in loops 1-2 only (seed 1; run `t50_sink512_engram_reads2`)

Settings that differ: Engram: every loop -> loops 1-2; Engram rate: 0.011 -> 0.055

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 39.9 | +10.7 |
| Facts seen 166 times | higher | 37.4 | 48.5 | +11.0 |
| Facts seen 50 times | higher | 28.1 | 39.7 | +11.7 |
| Facts seen 27 times | higher | 22.2 | 31.6 | +9.4 |
| Rare facts, seen 7 times | higher | 10.4 | 13.9 | +3.5 |
| Confident made-up answers % | lower | 35.0 | 30.1 | -4.9 |
| Confidence on never-seen people | lower | 0.453 | 0.424 | -0.028 |
| Seen vs never seen | higher | 0.788 | 0.832 | +0.044 |
| How much a right note just before helps | higher | 32.4 | 27.2 | -5.2 |
| Right note made a right answer wrong % | lower | 2.5 | 3.3 | +0.8 |
| Right with the right note just before | higher | 54.2 | 52.3 | -1.9 |
| How much a right note 100 words earlier helps | higher | 10.4 | 8.4 | -1.9 |
| Never-seen people: right with the note | higher | 16.1 | 16.0 | -0.1 |
| Far-back, average of 100 and 400 | higher | 55.6 | 55.4 | -0.2 |
| Far-back 100 | higher | 76.8 | 76.1 | -0.7 |
| Far-back 400 | higher | 34.4 | 34.6 | +0.3 |

## A: Engram 6.9%, rate 0.055, read in loops 1-2 only (seed 1; run `t50_sink512_engram_reads2`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Engram: loops 1-2 -> every loop; Engram rate: 0.055 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 39.9 | 25.1 | -14.8 |
| Facts seen 166 times | higher | 48.5 | 32.6 | -15.9 |
| Facts seen 50 times | higher | 39.7 | 24.6 | -15.2 |
| Facts seen 27 times | higher | 31.6 | 18.3 | -13.3 |
| Rare facts, seen 7 times | higher | 13.9 | 8.9 | -5.0 |
| Confident made-up answers % | lower | 30.1 | 28.1 | -2.0 |
| Confidence on never-seen people | lower | 0.424 | 0.410 | -0.014 |
| Seen vs never seen | higher | 0.832 | 0.726 | -0.106 |
| How much a right note just before helps | higher | 27.2 | 34.7 | +7.5 |
| Right note made a right answer wrong % | lower | 3.3 | 1.5 | -1.8 |
| Right with the right note just before | higher | 52.3 | 56.3 | +3.9 |
| How much a right note 100 words earlier helps | higher | 8.4 | 17.4 | +8.9 |
| Never-seen people: right with the note | higher | 16.0 | 20.1 | +4.1 |
| Far-back, average of 100 and 400 | higher | 55.4 | 54.7 | -0.7 |
| Far-back 100 | higher | 76.1 | 64.9 | -11.2 |
| Far-back 400 | higher | 34.6 | 44.5 | +9.8 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`)

Settings that differ: Engram rate: 0.055 -> 0.011; Engram weight decay: no -> 0.15

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 23.7 | -7.1 |
| Facts seen 166 times | higher | 39.2 | 28.4 | -10.8 |
| Facts seen 50 times | higher | 30.7 | 23.9 | -6.8 |
| Facts seen 27 times | higher | 22.6 | 18.9 | -3.8 |
| Rare facts, seen 7 times | higher | 10.5 | 9.5 | -1.0 |
| Confident made-up answers % | lower | 31.0 | 29.6 | -1.4 |
| Confidence on never-seen people | lower | 0.423 | 0.423 | -0.000 |
| Seen vs never seen | higher | 0.767 | 0.745 | -0.022 |
| How much a right note just before helps | higher | 34.8 | 34.6 | -0.2 |
| Right note made a right answer wrong % | lower | 2.1 | 1.4 | -0.7 |
| Right with the right note just before | higher | 61.8 | 62.4 | +0.7 |
| How much a right note 100 words earlier helps | higher | 11.4 | 4.8 | -6.5 |
| Never-seen people: right with the note | higher | 16.3 | 13.0 | -3.3 |
| Far-back, average of 100 and 400 | higher | 52.5 | 53.1 | +0.5 |
| Far-back 100 | higher | 75.5 | 73.0 | -2.5 |
| Far-back 400 | higher | 29.6 | 33.2 | +3.6 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 64 wide -> none (dense); Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 41.9 | +11.0 |
| Facts seen 166 times | higher | 39.2 | 50.5 | +11.3 |
| Facts seen 50 times | higher | 30.7 | 42.6 | +11.9 |
| Facts seen 27 times | higher | 22.6 | 32.5 | +9.9 |
| Rare facts, seen 7 times | higher | 10.5 | 14.0 | +3.5 |
| Confident made-up answers % | lower | 31.0 | 30.5 | -0.5 |
| Confidence on never-seen people | lower | 0.423 | 0.429 | +0.006 |
| Seen vs never seen | higher | 0.767 | 0.852 | +0.085 |
| How much a right note just before helps | higher | 34.8 | 23.6 | -11.1 |
| Right note made a right answer wrong % | lower | 2.1 | 2.6 | +0.6 |
| Right with the right note just before | higher | 61.8 | 60.8 | -0.9 |
| How much a right note 100 words earlier helps | higher | 11.4 | 3.3 | -8.1 |
| Never-seen people: right with the note | higher | 16.3 | 10.8 | -5.5 |
| Far-back, average of 100 and 400 | higher | 52.5 | 59.1 | +6.6 |
| Far-back 100 | higher | 75.5 | 81.1 | +5.6 |
| Far-back 400 | higher | 29.6 | 37.2 | +7.6 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 62 wide; Engram share: 9.8% (8599 rows) -> 11.8% (10463 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 38.5 | -7.1 |
| Facts seen 166 times | higher | 56.4 | 45.6 | -10.7 |
| Facts seen 50 times | higher | 45.7 | 38.6 | -7.0 |
| Facts seen 27 times | higher | 34.8 | 31.4 | -3.4 |
| Rare facts, seen 7 times | higher | 14.8 | 13.6 | -1.3 |
| Confident made-up answers % | lower | 25.8 | 28.9 | +3.1 |
| Confidence on never-seen people | lower | 0.406 | 0.414 | +0.008 |
| Seen vs never seen | higher | 0.862 | 0.840 | -0.022 |
| How much a right note just before helps | higher | 23.6 | 8.9 | -14.6 |
| Right note made a right answer wrong % | lower | 1.9 | 4.6 | +2.7 |
| Right with the right note just before | higher | 58.6 | 48.8 | -9.8 |
| How much a right note 100 words earlier helps | higher | 3.4 | 2.9 | -0.5 |
| Never-seen people: right with the note | higher | 15.6 | 11.9 | -3.8 |
| Far-back, average of 100 and 400 | higher | 50.3 | 63.1 | +12.8 |
| Far-back 100 | higher | 65.1 | 73.3 | +8.1 |
| Far-back 400 | higher | 35.5 | 52.9 | +17.5 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 60 wide; Engram share: 9.8% (8599 rows) -> 13.7% (12329 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 41.7 | -3.9 |
| Facts seen 166 times | higher | 56.4 | 49.9 | -6.5 |
| Facts seen 50 times | higher | 45.7 | 41.9 | -3.8 |
| Facts seen 27 times | higher | 34.8 | 33.4 | -1.4 |
| Rare facts, seen 7 times | higher | 14.8 | 13.5 | -1.3 |
| Confident made-up answers % | lower | 25.8 | 29.2 | +3.4 |
| Confidence on never-seen people | lower | 0.406 | 0.420 | +0.014 |
| Seen vs never seen | higher | 0.862 | 0.872 | +0.010 |
| How much a right note just before helps | higher | 23.6 | 15.4 | -8.2 |
| Right note made a right answer wrong % | lower | 1.9 | 2.5 | +0.6 |
| Right with the right note just before | higher | 58.6 | 56.3 | -2.3 |
| How much a right note 100 words earlier helps | higher | 3.4 | 2.0 | -1.4 |
| Never-seen people: right with the note | higher | 15.6 | 12.6 | -3.0 |
| Far-back, average of 100 and 400 | higher | 50.3 | 53.8 | +3.5 |
| Far-back 100 | higher | 65.1 | 76.5 | +11.3 |
| Far-back 400 | higher | 35.5 | 31.1 | -4.4 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`)

Settings that differ: Engram rate: 0.11 -> 0.011; Engram weight decay: no -> 0.15

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 23.7 | -21.9 |
| Facts seen 166 times | higher | 56.4 | 28.4 | -28.0 |
| Facts seen 50 times | higher | 45.7 | 23.9 | -21.8 |
| Facts seen 27 times | higher | 34.8 | 18.9 | -15.9 |
| Rare facts, seen 7 times | higher | 14.8 | 9.5 | -5.3 |
| Confident made-up answers % | lower | 25.8 | 29.6 | +3.8 |
| Confidence on never-seen people | lower | 0.406 | 0.423 | +0.017 |
| Seen vs never seen | higher | 0.862 | 0.745 | -0.117 |
| How much a right note just before helps | higher | 23.6 | 34.6 | +11.0 |
| Right note made a right answer wrong % | lower | 1.9 | 1.4 | -0.6 |
| Right with the right note just before | higher | 58.6 | 62.4 | +3.9 |
| How much a right note 100 words earlier helps | higher | 3.4 | 4.8 | +1.4 |
| Never-seen people: right with the note | higher | 15.6 | 13.0 | -2.6 |
| Far-back, average of 100 and 400 | higher | 50.3 | 53.1 | +2.8 |
| Far-back 100 | higher | 65.1 | 73.0 | +7.8 |
| Far-back 400 | higher | 35.5 | 33.2 | -2.3 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 67 wide; Engram share: 9.8% (8599 rows) -> 6.9% (5791 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 25.1 | -18.1 |
| Facts seen 166 times | higher | 53.4 | 32.6 | -20.8 |
| Facts seen 50 times | higher | 42.9 | 24.6 | -18.4 |
| Facts seen 27 times | higher | 33.4 | 18.3 | -15.1 |
| Rare facts, seen 7 times | higher | 13.8 | 8.9 | -4.9 |
| Confident made-up answers % | lower | 29.0 | 28.1 | -0.9 |
| Confidence on never-seen people | lower | 0.415 | 0.410 | -0.005 |
| Seen vs never seen | higher | 0.845 | 0.726 | -0.119 |
| How much a right note just before helps | higher | 28.3 | 34.7 | +6.4 |
| Right note made a right answer wrong % | lower | 2.1 | 1.5 | -0.6 |
| Right with the right note just before | higher | 59.5 | 56.3 | -3.3 |
| How much a right note 100 words earlier helps | higher | 5.2 | 17.4 | +12.2 |
| Never-seen people: right with the note | higher | 14.4 | 20.1 | +5.8 |
| Far-back, average of 100 and 400 | higher | 62.6 | 54.7 | -7.9 |
| Far-back 100 | higher | 80.1 | 64.9 | -15.1 |
| Far-back 400 | higher | 45.3 | 44.5 | -0.8 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`)

Settings that differ: Engram rate: 0.08 -> 0.011; Engram weight decay: no -> 0.15

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 23.7 | -19.5 |
| Facts seen 166 times | higher | 53.4 | 28.4 | -25.0 |
| Facts seen 50 times | higher | 42.9 | 23.9 | -19.0 |
| Facts seen 27 times | higher | 33.4 | 18.9 | -14.5 |
| Rare facts, seen 7 times | higher | 13.8 | 9.5 | -4.2 |
| Confident made-up answers % | lower | 29.0 | 29.6 | +0.6 |
| Confidence on never-seen people | lower | 0.415 | 0.423 | +0.008 |
| Seen vs never seen | higher | 0.845 | 0.745 | -0.100 |
| How much a right note just before helps | higher | 28.3 | 34.6 | +6.3 |
| Right note made a right answer wrong % | lower | 2.1 | 1.4 | -0.7 |
| Right with the right note just before | higher | 59.5 | 62.4 | +2.9 |
| How much a right note 100 words earlier helps | higher | 5.2 | 4.8 | -0.4 |
| Never-seen people: right with the note | higher | 14.4 | 13.0 | -1.4 |
| Far-back, average of 100 and 400 | higher | 62.6 | 53.1 | -9.6 |
| Far-back 100 | higher | 80.1 | 73.0 | -7.1 |
| Far-back 400 | higher | 45.3 | 33.2 | -12.1 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 64 wide -> none (dense); Engram rate: 0.08 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 41.9 | -1.4 |
| Facts seen 166 times | higher | 53.4 | 50.5 | -2.9 |
| Facts seen 50 times | higher | 42.9 | 42.6 | -0.4 |
| Facts seen 27 times | higher | 33.4 | 32.5 | -0.9 |
| Rare facts, seen 7 times | higher | 13.8 | 14.0 | +0.3 |
| Confident made-up answers % | lower | 29.0 | 30.5 | +1.5 |
| Confidence on never-seen people | lower | 0.415 | 0.429 | +0.014 |
| Seen vs never seen | higher | 0.845 | 0.852 | +0.007 |
| How much a right note just before helps | higher | 28.3 | 23.6 | -4.6 |
| Right note made a right answer wrong % | lower | 2.1 | 2.6 | +0.6 |
| Right with the right note just before | higher | 59.5 | 60.8 | +1.3 |
| How much a right note 100 words earlier helps | higher | 5.2 | 3.3 | -1.9 |
| Never-seen people: right with the note | higher | 14.4 | 10.8 | -3.6 |
| Far-back, average of 100 and 400 | higher | 62.6 | 59.1 | -3.5 |
| Far-back 100 | higher | 80.1 | 81.1 | +1.0 |
| Far-back 400 | higher | 45.3 | 37.2 | -8.1 |

## A: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 62 wide -> 16, 4 used, 60 wide; Engram share: 11.8% (10463 rows) -> 13.7% (12329 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 38.5 | 41.7 | +3.2 |
| Facts seen 166 times | higher | 45.6 | 49.9 | +4.3 |
| Facts seen 50 times | higher | 38.6 | 41.9 | +3.3 |
| Facts seen 27 times | higher | 31.4 | 33.4 | +2.0 |
| Rare facts, seen 7 times | higher | 13.6 | 13.5 | -0.1 |
| Confident made-up answers % | lower | 28.9 | 29.2 | +0.3 |
| Confidence on never-seen people | lower | 0.414 | 0.420 | +0.007 |
| Seen vs never seen | higher | 0.840 | 0.872 | +0.032 |
| How much a right note just before helps | higher | 8.9 | 15.4 | +6.4 |
| Right note made a right answer wrong % | lower | 4.6 | 2.5 | -2.1 |
| Right with the right note just before | higher | 48.8 | 56.3 | +7.5 |
| How much a right note 100 words earlier helps | higher | 2.9 | 2.0 | -0.9 |
| Never-seen people: right with the note | higher | 11.9 | 12.6 | +0.8 |
| Far-back, average of 100 and 400 | higher | 63.1 | 53.8 | -9.3 |
| Far-back 100 | higher | 73.3 | 76.5 | +3.2 |
| Far-back 400 | higher | 52.9 | 31.1 | -21.9 |

## A: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 62 wide -> none (dense); Engram share: 11.8% (10463 rows) -> 9.8% (8599 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 38.5 | 41.9 | +3.3 |
| Facts seen 166 times | higher | 45.6 | 50.5 | +4.9 |
| Facts seen 50 times | higher | 38.6 | 42.6 | +3.9 |
| Facts seen 27 times | higher | 31.4 | 32.5 | +1.2 |
| Rare facts, seen 7 times | higher | 13.6 | 14.0 | +0.5 |
| Confident made-up answers % | lower | 28.9 | 30.5 | +1.6 |
| Confidence on never-seen people | lower | 0.414 | 0.429 | +0.015 |
| Seen vs never seen | higher | 0.840 | 0.852 | +0.012 |
| How much a right note just before helps | higher | 8.9 | 23.6 | +14.7 |
| Right note made a right answer wrong % | lower | 4.6 | 2.6 | -2.0 |
| Right with the right note just before | higher | 48.8 | 60.8 | +12.0 |
| How much a right note 100 words earlier helps | higher | 2.9 | 3.3 | +0.3 |
| Never-seen people: right with the note | higher | 11.9 | 10.8 | -1.1 |
| Far-back, average of 100 and 400 | higher | 63.1 | 59.1 | -4.0 |
| Far-back 100 | higher | 73.3 | 81.1 | +7.8 |
| Far-back 400 | higher | 52.9 | 37.2 | -15.8 |

## A: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Experts: 16, 4 used, 62 wide -> 16, 4 used, 64 wide; Engram share: 11.8% (10463 rows) -> 9.8% (8599 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 38.5 | 29.1 | -9.4 |
| Facts seen 166 times | higher | 45.6 | 36.6 | -9.1 |
| Facts seen 50 times | higher | 38.6 | 29.2 | -9.4 |
| Facts seen 27 times | higher | 31.4 | 21.6 | -9.8 |
| Rare facts, seen 7 times | higher | 13.6 | 10.8 | -2.7 |
| Confident made-up answers % | lower | 28.9 | 24.0 | -4.9 |
| Confidence on never-seen people | lower | 0.414 | 0.383 | -0.031 |
| Seen vs never seen | higher | 0.840 | 0.788 | -0.052 |
| How much a right note just before helps | higher | 8.9 | 49.3 | +40.4 |
| Right note made a right answer wrong % | lower | 4.6 | 1.4 | -3.2 |
| Right with the right note just before | higher | 48.8 | 80.0 | +31.2 |
| How much a right note 100 words earlier helps | higher | 2.9 | 25.5 | +22.5 |
| Never-seen people: right with the note | higher | 11.9 | 53.6 | +41.8 |
| Far-back, average of 100 and 400 | higher | 63.1 | 46.8 | -16.3 |
| Far-back 100 | higher | 73.3 | 66.4 | -6.8 |
| Far-back 400 | higher | 52.9 | 27.2 | -25.8 |

## A: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)
## B: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 62 wide; Engram share: 9.8% (8599 rows) -> 11.8% (10463 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 33.2 | 37.7 | +4.5 |
| Facts seen 166 times | higher | 41.0 | 46.8 | +5.8 |
| Facts seen 50 times | higher | 32.6 | 37.9 | +5.3 |
| Facts seen 27 times | higher | 25.9 | 28.4 | +2.5 |
| Rare facts, seen 7 times | higher | 11.6 | 11.9 | +0.3 |
| Confident made-up answers % | lower | 28.1 | 31.5 | +3.5 |
| Confidence on never-seen people | lower | 0.416 | 0.432 | +0.017 |
| Seen vs never seen | higher | 0.803 | 0.829 | +0.027 |
| How much a right note just before helps | higher | 28.6 | 34.0 | +5.4 |
| Right note made a right answer wrong % | lower | 3.1 | 1.4 | -1.7 |
| Right with the right note just before | higher | 60.1 | 58.9 | -1.2 |
| How much a right note 100 words earlier helps | higher | 20.8 | 1.7 | -19.1 |
| Never-seen people: right with the note | higher | 18.9 | 12.4 | -6.5 |
| Far-back, average of 100 and 400 | higher | 47.5 | 61.0 | +13.5 |
| Far-back 100 | higher | 59.3 | 80.6 | +21.3 |
| Far-back 400 | higher | 35.6 | 41.4 | +5.8 |

## A: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)
## B: Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`)

Settings that differ: Engram rate: 0.095 -> 0.011; Engram weight decay: no -> 0.15

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 33.2 | 23.7 | -9.5 |
| Facts seen 166 times | higher | 41.0 | 28.4 | -12.6 |
| Facts seen 50 times | higher | 32.6 | 23.9 | -8.7 |
| Facts seen 27 times | higher | 25.9 | 18.9 | -7.1 |
| Rare facts, seen 7 times | higher | 11.6 | 9.5 | -2.0 |
| Confident made-up answers % | lower | 28.1 | 29.6 | +1.6 |
| Confidence on never-seen people | lower | 0.416 | 0.423 | +0.007 |
| Seen vs never seen | higher | 0.803 | 0.745 | -0.058 |
| How much a right note just before helps | higher | 28.6 | 34.6 | +6.0 |
| Right note made a right answer wrong % | lower | 3.1 | 1.4 | -1.7 |
| Right with the right note just before | higher | 60.1 | 62.4 | +2.4 |
| How much a right note 100 words earlier helps | higher | 20.8 | 4.8 | -16.0 |
| Never-seen people: right with the note | higher | 18.9 | 13.0 | -5.9 |
| Far-back, average of 100 and 400 | higher | 47.5 | 53.1 | +5.6 |
| Far-back 100 | higher | 59.3 | 73.0 | +13.6 |
| Far-back 400 | higher | 35.6 | 33.2 | -2.4 |

## A: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 64 wide -> none (dense); Engram rate: 0.095 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 33.2 | 41.9 | +8.7 |
| Facts seen 166 times | higher | 41.0 | 50.5 | +9.5 |
| Facts seen 50 times | higher | 32.6 | 42.6 | +10.0 |
| Facts seen 27 times | higher | 25.9 | 32.5 | +6.6 |
| Rare facts, seen 7 times | higher | 11.6 | 14.0 | +2.5 |
| Confident made-up answers % | lower | 28.1 | 30.5 | +2.4 |
| Confidence on never-seen people | lower | 0.416 | 0.429 | +0.013 |
| Seen vs never seen | higher | 0.803 | 0.852 | +0.049 |
| How much a right note just before helps | higher | 28.6 | 23.6 | -4.9 |
| Right note made a right answer wrong % | lower | 3.1 | 2.6 | -0.4 |
| Right with the right note just before | higher | 60.1 | 60.8 | +0.8 |
| How much a right note 100 words earlier helps | higher | 20.8 | 3.3 | -17.6 |
| Never-seen people: right with the note | higher | 18.9 | 10.8 | -8.1 |
| Far-back, average of 100 and 400 | higher | 47.5 | 59.1 | +11.7 |
| Far-back 100 | higher | 59.3 | 81.1 | +21.8 |
| Far-back 400 | higher | 35.6 | 37.2 | +1.6 |

## A: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 60 wide -> none (dense); Engram share: 13.7% (12329 rows) -> 9.8% (8599 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 41.7 | 41.9 | +0.1 |
| Facts seen 166 times | higher | 49.9 | 50.5 | +0.6 |
| Facts seen 50 times | higher | 41.9 | 42.6 | +0.7 |
| Facts seen 27 times | higher | 33.4 | 32.5 | -0.8 |
| Rare facts, seen 7 times | higher | 13.5 | 14.0 | +0.6 |
| Confident made-up answers % | lower | 29.2 | 30.5 | +1.3 |
| Confidence on never-seen people | lower | 0.420 | 0.429 | +0.009 |
| Seen vs never seen | higher | 0.872 | 0.852 | -0.020 |
| How much a right note just before helps | higher | 15.4 | 23.6 | +8.3 |
| Right note made a right answer wrong % | lower | 2.5 | 2.6 | +0.1 |
| Right with the right note just before | higher | 56.3 | 60.8 | +4.5 |
| How much a right note 100 words earlier helps | higher | 2.0 | 3.3 | +1.3 |
| Never-seen people: right with the note | higher | 12.6 | 10.8 | -1.9 |
| Far-back, average of 100 and 400 | higher | 53.8 | 59.1 | +5.4 |
| Far-back 100 | higher | 76.5 | 81.1 | +4.6 |
| Far-back 400 | higher | 31.1 | 37.2 | +6.1 |

## A: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Experts: 16, 4 used, 60 wide -> 16, 4 used, 64 wide; Engram share: 13.7% (12329 rows) -> 9.8% (8599 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 41.7 | 29.1 | -12.6 |
| Facts seen 166 times | higher | 49.9 | 36.6 | -13.4 |
| Facts seen 50 times | higher | 41.9 | 29.2 | -12.7 |
| Facts seen 27 times | higher | 33.4 | 21.6 | -11.8 |
| Rare facts, seen 7 times | higher | 13.5 | 10.8 | -2.6 |
| Confident made-up answers % | lower | 29.2 | 24.0 | -5.2 |
| Confidence on never-seen people | lower | 0.420 | 0.383 | -0.038 |
| Seen vs never seen | higher | 0.872 | 0.788 | -0.084 |
| How much a right note just before helps | higher | 15.4 | 49.3 | +33.9 |
| Right note made a right answer wrong % | lower | 2.5 | 1.4 | -1.1 |
| Right with the right note just before | higher | 56.3 | 80.0 | +23.7 |
| How much a right note 100 words earlier helps | higher | 2.0 | 25.5 | +23.5 |
| Never-seen people: right with the note | higher | 12.6 | 53.6 | +41.0 |
| Far-back, average of 100 and 400 | higher | 53.8 | 46.8 | -7.0 |
| Far-back 100 | higher | 76.5 | 66.4 | -10.0 |
| Far-back 400 | higher | 31.1 | 27.2 | -3.9 |

## A: Engram 11.8%, rate 0.11 (seed 2; run `t50_sink512_engram_share118_lr10_s2`)
## B: Engram 9.8%, rate 0.11 (seed 2; run `t50_sink512_engram_share98_lr10_s2`)

Settings that differ: Experts: 16, 4 used, 62 wide -> 16, 4 used, 64 wide; Engram share: 11.8% (10463 rows) -> 9.8% (8599 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 36.4 | 25.2 | -11.2 |
| Facts seen 166 times | higher | 45.5 | 31.5 | -14.0 |
| Facts seen 50 times | higher | 35.5 | 24.6 | -10.9 |
| Facts seen 27 times | higher | 28.3 | 19.6 | -8.8 |
| Rare facts, seen 7 times | higher | 12.6 | 10.1 | -2.4 |
| Confident made-up answers % | lower | 29.0 | 27.2 | -1.8 |
| Confidence on never-seen people | lower | 0.415 | 0.397 | -0.018 |
| Seen vs never seen | higher | 0.835 | 0.737 | -0.098 |
| How much a right note just before helps | higher | 22.6 | 38.3 | +15.7 |
| Right note made a right answer wrong % | lower | 3.3 | 3.1 | -0.2 |
| Right with the right note just before | higher | 54.6 | 63.1 | +8.4 |
| How much a right note 100 words earlier helps | higher | 21.4 | 24.6 | +3.2 |
| Never-seen people: right with the note | higher | 20.3 | 23.4 | +3.1 |
| Far-back, average of 100 and 400 | higher | 47.3 | 57.1 | +9.9 |
| Far-back 100 | higher | 68.7 | 71.8 | +3.1 |
| Far-back 400 | higher | 25.8 | 42.5 | +16.7 |

## A: Engram 9.8%, rate 0.11 (seed 2; run `t50_sink512_engram_share98_lr10_s2`)
## B: Engram 9.8%, rate 0.011 + weight decay (seed 2; run `t50_sink512_engram_share98_lr1wd_s2`)

Settings that differ: Engram rate: 0.11 -> 0.011; Engram weight decay: no -> 0.15

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 25.2 | 32.7 | +7.4 |
| Facts seen 166 times | higher | 31.5 | 41.3 | +9.7 |
| Facts seen 50 times | higher | 24.6 | 32.2 | +7.5 |
| Facts seen 27 times | higher | 19.6 | 24.6 | +5.0 |
| Rare facts, seen 7 times | higher | 10.1 | 10.8 | +0.6 |
| Confident made-up answers % | lower | 27.2 | 26.2 | -1.0 |
| Confidence on never-seen people | lower | 0.397 | 0.402 | +0.005 |
| Seen vs never seen | higher | 0.737 | 0.813 | +0.076 |
| How much a right note just before helps | higher | 38.3 | 23.6 | -14.7 |
| Right note made a right answer wrong % | lower | 3.1 | 4.0 | +0.9 |
| Right with the right note just before | higher | 63.1 | 55.9 | -7.1 |
| How much a right note 100 words earlier helps | higher | 24.6 | 8.6 | -15.9 |
| Never-seen people: right with the note | higher | 23.4 | 14.4 | -9.0 |
| Far-back, average of 100 and 400 | higher | 57.1 | 55.4 | -1.7 |
| Far-back 100 | higher | 71.8 | 67.8 | -3.9 |
| Far-back 400 | higher | 42.5 | 43.0 | +0.5 |

## A: Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Engram rate: 0.011 -> 0.11; Engram weight decay: 0.15 -> no

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 23.7 | 29.1 | +5.4 |
| Facts seen 166 times | higher | 28.4 | 36.6 | +8.2 |
| Facts seen 50 times | higher | 23.9 | 29.2 | +5.3 |
| Facts seen 27 times | higher | 18.9 | 21.6 | +2.7 |
| Rare facts, seen 7 times | higher | 9.5 | 10.8 | +1.3 |
| Confident made-up answers % | lower | 29.6 | 24.0 | -5.6 |
| Confidence on never-seen people | lower | 0.423 | 0.383 | -0.040 |
| Seen vs never seen | higher | 0.745 | 0.788 | +0.044 |
| How much a right note just before helps | higher | 34.6 | 49.3 | +14.7 |
| Right note made a right answer wrong % | lower | 1.4 | 1.4 | +0.0 |
| Right with the right note just before | higher | 62.4 | 80.0 | +17.6 |
| How much a right note 100 words earlier helps | higher | 4.8 | 25.5 | +20.7 |
| Never-seen people: right with the note | higher | 13.0 | 53.6 | +40.6 |
| Far-back, average of 100 and 400 | higher | 53.1 | 46.8 | -6.3 |
| Far-back 100 | higher | 73.0 | 66.4 | -6.5 |
| Far-back 400 | higher | 33.2 | 27.2 | -6.0 |

## A: Whole text, dense (no experts) (seed 1; run `t50_A_dense`)
## B: Look back 256 + sink, no Engram (seed 1; run `t50_D_local_sink`)

Settings that differ: Look back: whole text -> 256 words; Sink: no -> yes; Experts: none (dense) -> 16, 4 used, 74 wide

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 24.2 | +5.1 |
| Facts seen 166 times | higher | 22.8 | 28.3 | +5.5 |
| Facts seen 50 times | higher | 18.9 | 24.4 | +5.5 |
| Facts seen 27 times | higher | 15.6 | 20.0 | +4.4 |
| Rare facts, seen 7 times | higher | 9.9 | 10.6 | +0.7 |
| Confident made-up answers % | lower | 27.9 | 34.6 | +6.7 |
| Confidence on never-seen people | lower | 0.406 | 0.447 | +0.041 |
| Seen vs never seen | higher | 0.688 | 0.768 | +0.081 |
| How much a right note just before helps | higher | 50.1 | 34.4 | -15.8 |
| Right note made a right answer wrong % | lower | 1.1 | 1.8 | +0.8 |
| Right with the right note just before | higher | 73.8 | 65.3 | -8.5 |
| How much a right note 100 words earlier helps | higher | 44.1 | 11.6 | -32.5 |
| Never-seen people: right with the note | higher | 31.8 | 12.0 | -19.8 |
| Far-back, average of 100 and 400 | higher | 42.3 | 60.8 | +18.5 |
| Far-back 100 | higher | 59.1 | 77.8 | +18.8 |
| Far-back 400 | higher | 25.4 | 43.7 | +18.3 |

## A: Whole text, dense (no experts) (seed 1; run `t50_A_dense`)
## B: 512 + sink, no Engram (seed 1; run `t50_sink512_noengram`)

Settings that differ: Look back: whole text -> 512 words; Sink: no -> yes; Experts: none (dense) -> 16, 4 used, 74 wide

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 19.1 | 19.4 | +0.3 |
| Facts seen 166 times | higher | 22.8 | 21.7 | -1.1 |
| Facts seen 50 times | higher | 18.9 | 19.8 | +1.0 |
| Facts seen 27 times | higher | 15.6 | 16.6 | +1.0 |
| Rare facts, seen 7 times | higher | 9.9 | 10.0 | +0.1 |
| Confident made-up answers % | lower | 27.9 | 36.9 | +9.0 |
| Confidence on never-seen people | lower | 0.406 | 0.454 | +0.047 |
| Seen vs never seen | higher | 0.688 | 0.697 | +0.009 |
| How much a right note just before helps | higher | 50.1 | 38.6 | -11.5 |
| Right note made a right answer wrong % | lower | 1.1 | 2.2 | +1.1 |
| Right with the right note just before | higher | 73.8 | 63.4 | -10.4 |
| How much a right note 100 words earlier helps | higher | 44.1 | 15.6 | -28.6 |
| Never-seen people: right with the note | higher | 31.8 | 16.6 | -15.1 |
| Far-back, average of 100 and 400 | higher | 42.3 | 40.7 | -1.6 |
| Far-back 100 | higher | 59.1 | 63.2 | +4.1 |
| Far-back 400 | higher | 25.4 | 18.1 | -7.3 |

## A: Whole text, experts + exact copies of the biggest weights (seed 1; run `t50_G_exact`)
## B: Look back 256 + sink, no Engram (seed 1; run `t50_D_local_sink`)

Settings that differ: Look back: whole text -> 256 words; Sink: no -> yes; Exact copies: yes -> no

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 18.7 | 24.2 | +5.6 |
| Facts seen 166 times | higher | 21.5 | 28.3 | +6.8 |
| Facts seen 50 times | higher | 19.3 | 24.4 | +5.1 |
| Facts seen 27 times | higher | 15.3 | 20.0 | +4.8 |
| Rare facts, seen 7 times | higher | 8.8 | 10.6 | +1.8 |
| Confident made-up answers % | lower | 35.3 | 34.6 | -0.7 |
| Confidence on never-seen people | lower | 0.452 | 0.447 | -0.005 |
| Seen vs never seen | higher | 0.696 | 0.768 | +0.072 |
| How much a right note just before helps | higher | 43.5 | 34.4 | -9.1 |
| Right note made a right answer wrong % | lower | 1.8 | 1.8 | +0.0 |
| Right with the right note just before | higher | 69.1 | 65.3 | -3.8 |
| How much a right note 100 words earlier helps | higher | 13.3 | 11.6 | -1.7 |
| Never-seen people: right with the note | higher | 10.4 | 12.0 | +1.6 |
| Far-back, average of 100 and 400 | higher | 47.1 | 60.8 | +13.7 |
| Far-back 100 | higher | 64.8 | 77.8 | +13.0 |
| Far-back 400 | higher | 29.4 | 43.7 | +14.3 |

## A: Whole text, experts + exact copies of the biggest weights (seed 1; run `t50_G_exact`)
## B: 512 + sink, no Engram (seed 1; run `t50_sink512_noengram`)

Settings that differ: Look back: whole text -> 512 words; Sink: no -> yes; Exact copies: yes -> no

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 18.7 | 19.4 | +0.7 |
| Facts seen 166 times | higher | 21.5 | 21.7 | +0.3 |
| Facts seen 50 times | higher | 19.3 | 19.8 | +0.6 |
| Facts seen 27 times | higher | 15.3 | 16.6 | +1.3 |
| Rare facts, seen 7 times | higher | 8.8 | 10.0 | +1.3 |
| Confident made-up answers % | lower | 35.3 | 36.9 | +1.6 |
| Confidence on never-seen people | lower | 0.452 | 0.454 | +0.002 |
| Seen vs never seen | higher | 0.696 | 0.697 | +0.001 |
| How much a right note just before helps | higher | 43.5 | 38.6 | -4.9 |
| Right note made a right answer wrong % | lower | 1.8 | 2.2 | +0.4 |
| Right with the right note just before | higher | 69.1 | 63.4 | -5.7 |
| How much a right note 100 words earlier helps | higher | 13.3 | 15.6 | +2.3 |
| Never-seen people: right with the note | higher | 10.4 | 16.6 | +6.3 |
| Far-back, average of 100 and 400 | higher | 47.1 | 40.7 | -6.4 |
| Far-back 100 | higher | 64.8 | 63.2 | -1.6 |
| Far-back 400 | higher | 29.4 | 18.1 | -11.3 |

## A: 256 + sink + Engram once (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_once`)
## B: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)

Settings that differ: Look back: 256 words -> 512 words; Engram: first loop only -> every loop; Engram rate: 0.055 -> 0.011

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 31.7 | 29.2 | -2.5 |
| Facts seen 166 times | higher | 40.2 | 37.4 | -2.8 |
| Facts seen 50 times | higher | 30.1 | 28.1 | -2.1 |
| Facts seen 27 times | higher | 24.8 | 22.2 | -2.6 |
| Rare facts, seen 7 times | higher | 10.8 | 10.4 | -0.5 |
| Confident made-up answers % | lower | 26.0 | 35.0 | +9.0 |
| Confidence on never-seen people | lower | 0.402 | 0.453 | +0.051 |
| Seen vs never seen | higher | 0.791 | 0.788 | -0.003 |
| How much a right note just before helps | higher | 37.6 | 32.4 | -5.2 |
| Right note made a right answer wrong % | lower | 2.9 | 2.5 | -0.4 |
| Right with the right note just before | higher | 56.9 | 54.2 | -2.7 |
| How much a right note 100 words earlier helps | higher | 6.0 | 10.4 | +4.4 |
| Never-seen people: right with the note | higher | 14.0 | 16.1 | +2.1 |
| Far-back, average of 100 and 400 | higher | 60.8 | 55.6 | -5.2 |
| Far-back 100 | higher | 72.3 | 76.8 | +4.5 |
| Far-back 400 | higher | 49.4 | 34.4 | -15.0 |

## A: 256 + sink + Engram once (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_once`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Look back: 256 words -> 512 words; Engram: first loop only -> every loop; Engram rate: 0.055 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 31.7 | 25.1 | -6.6 |
| Facts seen 166 times | higher | 40.2 | 32.6 | -7.6 |
| Facts seen 50 times | higher | 30.1 | 24.6 | -5.6 |
| Facts seen 27 times | higher | 24.8 | 18.3 | -6.5 |
| Rare facts, seen 7 times | higher | 10.8 | 8.9 | -1.9 |
| Confident made-up answers % | lower | 26.0 | 28.1 | +2.1 |
| Confidence on never-seen people | lower | 0.402 | 0.410 | +0.009 |
| Seen vs never seen | higher | 0.791 | 0.726 | -0.066 |
| How much a right note just before helps | higher | 37.6 | 34.7 | -2.9 |
| Right note made a right answer wrong % | lower | 2.9 | 1.5 | -1.4 |
| Right with the right note just before | higher | 56.9 | 56.3 | -0.6 |
| How much a right note 100 words earlier helps | higher | 6.0 | 17.4 | +11.4 |
| Never-seen people: right with the note | higher | 14.0 | 20.1 | +6.1 |
| Far-back, average of 100 and 400 | higher | 60.8 | 54.7 | -6.1 |
| Far-back 100 | higher | 72.3 | 64.9 | -7.3 |
| Far-back 400 | higher | 49.4 | 44.5 | -4.9 |

## A: 256 + sink + Engram every loop (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_loops`)
## B: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)

Settings that differ: Look back: 256 words -> 512 words; Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 40.3 | 30.9 | -9.4 |
| Facts seen 166 times | higher | 50.3 | 39.2 | -11.1 |
| Facts seen 50 times | higher | 40.2 | 30.7 | -9.5 |
| Facts seen 27 times | higher | 30.3 | 22.6 | -7.7 |
| Rare facts, seen 7 times | higher | 12.7 | 10.5 | -2.1 |
| Confident made-up answers % | lower | 31.9 | 31.0 | -0.9 |
| Confidence on never-seen people | lower | 0.435 | 0.423 | -0.012 |
| Seen vs never seen | higher | 0.825 | 0.767 | -0.058 |
| How much a right note just before helps | higher | 19.9 | 34.8 | +14.9 |
| Right note made a right answer wrong % | lower | 3.1 | 2.1 | -1.0 |
| Right with the right note just before | higher | 58.1 | 61.8 | +3.6 |
| How much a right note 100 words earlier helps | higher | 4.9 | 11.4 | +6.4 |
| Never-seen people: right with the note | higher | 13.0 | 16.3 | +3.3 |
| Far-back, average of 100 and 400 | higher | 56.9 | 52.5 | -4.4 |
| Far-back 100 | higher | 70.1 | 75.5 | +5.3 |
| Far-back 400 | higher | 43.7 | 29.6 | -14.1 |

## A: 256 + sink + Engram every loop (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_loops`)
## B: Engram 9.5%, rate 0.055, 2 key/value sets (seed 1; run `t50_sink512_engram_kv2`)

Settings that differ: Look back: 256 words -> 512 words; Key/value sets: 3 -> 2; Engram share: 6.9% (5791 rows) -> 9.5% (8293 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 40.3 | 32.6 | -7.7 |
| Facts seen 166 times | higher | 50.3 | 39.9 | -10.4 |
| Facts seen 50 times | higher | 40.2 | 32.5 | -7.7 |
| Facts seen 27 times | higher | 30.3 | 25.4 | -4.9 |
| Rare facts, seen 7 times | higher | 12.7 | 11.1 | -1.5 |
| Confident made-up answers % | lower | 31.9 | 25.8 | -6.1 |
| Confidence on never-seen people | lower | 0.435 | 0.389 | -0.045 |
| Seen vs never seen | higher | 0.825 | 0.791 | -0.035 |
| How much a right note just before helps | higher | 19.9 | 33.1 | +13.2 |
| Right note made a right answer wrong % | lower | 3.1 | 1.7 | -1.4 |
| Right with the right note just before | higher | 58.1 | 60.6 | +2.5 |
| How much a right note 100 words earlier helps | higher | 4.9 | 8.6 | +3.7 |
| Never-seen people: right with the note | higher | 13.0 | 19.6 | +6.6 |
| Far-back, average of 100 and 400 | higher | 56.9 | 65.0 | +8.1 |
| Far-back 100 | higher | 70.1 | 77.7 | +7.6 |
| Far-back 400 | higher | 43.7 | 52.4 | +8.7 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 45.6 | +1.4 |
| Facts seen 166 times | higher | 53.9 | 56.4 | +2.5 |
| Facts seen 50 times | higher | 44.2 | 45.7 | +1.5 |
| Facts seen 27 times | higher | 34.4 | 34.8 | +0.4 |
| Rare facts, seen 7 times | higher | 13.7 | 14.8 | +1.1 |
| Confident made-up answers % | lower | 29.6 | 25.8 | -3.8 |
| Confidence on never-seen people | lower | 0.419 | 0.406 | -0.013 |
| Seen vs never seen | higher | 0.844 | 0.862 | +0.018 |
| How much a right note just before helps | higher | 23.2 | 23.6 | +0.4 |
| Right note made a right answer wrong % | lower | 4.1 | 1.9 | -2.1 |
| Right with the right note just before | higher | 58.1 | 58.6 | +0.4 |
| How much a right note 100 words earlier helps | higher | 5.8 | 3.4 | -2.4 |
| Never-seen people: right with the note | higher | 16.3 | 15.6 | -0.6 |
| Far-back, average of 100 and 400 | higher | 47.0 | 50.3 | +3.3 |
| Far-back 100 | higher | 67.4 | 65.1 | -2.3 |
| Far-back 400 | higher | 26.5 | 35.5 | +8.9 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.055 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 43.2 | -0.9 |
| Facts seen 166 times | higher | 53.9 | 53.4 | -0.5 |
| Facts seen 50 times | higher | 44.2 | 42.9 | -1.3 |
| Facts seen 27 times | higher | 34.4 | 33.4 | -1.0 |
| Rare facts, seen 7 times | higher | 13.7 | 13.8 | +0.0 |
| Confident made-up answers % | lower | 29.6 | 29.0 | -0.6 |
| Confidence on never-seen people | lower | 0.419 | 0.415 | -0.004 |
| Seen vs never seen | higher | 0.844 | 0.845 | +0.001 |
| How much a right note just before helps | higher | 23.2 | 28.3 | +5.1 |
| Right note made a right answer wrong % | lower | 4.1 | 2.1 | -2.0 |
| Right with the right note just before | higher | 58.1 | 59.5 | +1.4 |
| How much a right note 100 words earlier helps | higher | 5.8 | 5.2 | -0.6 |
| Never-seen people: right with the note | higher | 16.3 | 14.4 | -1.9 |
| Far-back, average of 100 and 400 | higher | 47.0 | 62.6 | +15.7 |
| Far-back 100 | higher | 67.4 | 80.1 | +12.6 |
| Far-back 400 | higher | 26.5 | 45.3 | +18.7 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 62 wide; Engram share: 6.9% (5791 rows) -> 11.8% (10463 rows); Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 38.5 | -5.6 |
| Facts seen 166 times | higher | 53.9 | 45.6 | -8.3 |
| Facts seen 50 times | higher | 44.2 | 38.6 | -5.5 |
| Facts seen 27 times | higher | 34.4 | 31.4 | -3.0 |
| Rare facts, seen 7 times | higher | 13.7 | 13.6 | -0.2 |
| Confident made-up answers % | lower | 29.6 | 28.9 | -0.7 |
| Confidence on never-seen people | lower | 0.419 | 0.414 | -0.005 |
| Seen vs never seen | higher | 0.844 | 0.840 | -0.004 |
| How much a right note just before helps | higher | 23.2 | 8.9 | -14.3 |
| Right note made a right answer wrong % | lower | 4.1 | 4.6 | +0.6 |
| Right with the right note just before | higher | 58.1 | 48.8 | -9.3 |
| How much a right note 100 words earlier helps | higher | 5.8 | 2.9 | -2.9 |
| Never-seen people: right with the note | higher | 16.3 | 11.9 | -4.4 |
| Far-back, average of 100 and 400 | higher | 47.0 | 63.1 | +16.1 |
| Far-back 100 | higher | 67.4 | 73.3 | +5.8 |
| Far-back 400 | higher | 26.5 | 52.9 | +26.4 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.055 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 33.2 | -11.0 |
| Facts seen 166 times | higher | 53.9 | 41.0 | -12.9 |
| Facts seen 50 times | higher | 44.2 | 32.6 | -11.6 |
| Facts seen 27 times | higher | 34.4 | 25.9 | -8.4 |
| Rare facts, seen 7 times | higher | 13.7 | 11.6 | -2.2 |
| Confident made-up answers % | lower | 29.6 | 28.1 | -1.5 |
| Confidence on never-seen people | lower | 0.419 | 0.416 | -0.004 |
| Seen vs never seen | higher | 0.844 | 0.803 | -0.041 |
| How much a right note just before helps | higher | 23.2 | 28.6 | +5.4 |
| Right note made a right answer wrong % | lower | 4.1 | 3.1 | -1.0 |
| Right with the right note just before | higher | 58.1 | 60.1 | +1.9 |
| How much a right note 100 words earlier helps | higher | 5.8 | 20.8 | +15.0 |
| Never-seen people: right with the note | higher | 16.3 | 18.9 | +2.6 |
| Far-back, average of 100 and 400 | higher | 47.0 | 47.5 | +0.5 |
| Far-back 100 | higher | 67.4 | 59.3 | -8.1 |
| Far-back 400 | higher | 26.5 | 35.6 | +9.0 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 62 wide; Engram share: 6.9% (5791 rows) -> 11.8% (10463 rows); Engram rate: 0.055 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 37.7 | -6.5 |
| Facts seen 166 times | higher | 53.9 | 46.8 | -7.1 |
| Facts seen 50 times | higher | 44.2 | 37.9 | -6.3 |
| Facts seen 27 times | higher | 34.4 | 28.4 | -6.0 |
| Rare facts, seen 7 times | higher | 13.7 | 11.9 | -1.9 |
| Confident made-up answers % | lower | 29.6 | 31.5 | +2.0 |
| Confidence on never-seen people | lower | 0.419 | 0.432 | +0.013 |
| Seen vs never seen | higher | 0.844 | 0.829 | -0.015 |
| How much a right note just before helps | higher | 23.2 | 34.0 | +10.8 |
| Right note made a right answer wrong % | lower | 4.1 | 1.4 | -2.7 |
| Right with the right note just before | higher | 58.1 | 58.9 | +0.7 |
| How much a right note 100 words earlier helps | higher | 5.8 | 1.7 | -4.1 |
| Never-seen people: right with the note | higher | 16.3 | 12.4 | -3.9 |
| Far-back, average of 100 and 400 | higher | 47.0 | 61.0 | +14.0 |
| Far-back 100 | higher | 67.4 | 80.6 | +13.2 |
| Far-back 400 | higher | 26.5 | 41.4 | +14.9 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 60 wide; Engram share: 6.9% (5791 rows) -> 13.7% (12329 rows); Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 41.7 | -2.4 |
| Facts seen 166 times | higher | 53.9 | 49.9 | -4.0 |
| Facts seen 50 times | higher | 44.2 | 41.9 | -2.3 |
| Facts seen 27 times | higher | 34.4 | 33.4 | -1.0 |
| Rare facts, seen 7 times | higher | 13.7 | 13.5 | -0.3 |
| Confident made-up answers % | lower | 29.6 | 29.2 | -0.4 |
| Confidence on never-seen people | lower | 0.419 | 0.420 | +0.001 |
| Seen vs never seen | higher | 0.844 | 0.872 | +0.028 |
| How much a right note just before helps | higher | 23.2 | 15.4 | -7.8 |
| Right note made a right answer wrong % | lower | 4.1 | 2.5 | -1.6 |
| Right with the right note just before | higher | 58.1 | 56.3 | -1.8 |
| How much a right note 100 words earlier helps | higher | 5.8 | 2.0 | -3.8 |
| Never-seen people: right with the note | higher | 16.3 | 12.6 | -3.6 |
| Far-back, average of 100 and 400 | higher | 47.0 | 53.8 | +6.8 |
| Far-back 100 | higher | 67.4 | 76.5 | +9.0 |
| Far-back 400 | higher | 26.5 | 31.1 | +4.5 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 67 wide -> none (dense); Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 41.9 | -2.3 |
| Facts seen 166 times | higher | 53.9 | 50.5 | -3.4 |
| Facts seen 50 times | higher | 44.2 | 42.6 | -1.6 |
| Facts seen 27 times | higher | 34.4 | 32.5 | -1.9 |
| Rare facts, seen 7 times | higher | 13.7 | 14.0 | +0.3 |
| Confident made-up answers % | lower | 29.6 | 30.5 | +0.9 |
| Confidence on never-seen people | lower | 0.419 | 0.429 | +0.010 |
| Seen vs never seen | higher | 0.844 | 0.852 | +0.008 |
| How much a right note just before helps | higher | 23.2 | 23.6 | +0.4 |
| Right note made a right answer wrong % | lower | 4.1 | 2.6 | -1.4 |
| Right with the right note just before | higher | 58.1 | 60.8 | +2.7 |
| How much a right note 100 words earlier helps | higher | 5.8 | 3.3 | -2.6 |
| Never-seen people: right with the note | higher | 16.3 | 10.8 | -5.5 |
| Far-back, average of 100 and 400 | higher | 47.0 | 59.1 | +12.1 |
| Far-back 100 | higher | 67.4 | 81.1 | +13.7 |
| Far-back 400 | higher | 26.5 | 37.2 | +10.6 |

## A: Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 44.2 | 29.1 | -15.0 |
| Facts seen 166 times | higher | 53.9 | 36.6 | -17.4 |
| Facts seen 50 times | higher | 44.2 | 29.2 | -15.0 |
| Facts seen 27 times | higher | 34.4 | 21.6 | -12.8 |
| Rare facts, seen 7 times | higher | 13.7 | 10.8 | -2.9 |
| Confident made-up answers % | lower | 29.6 | 24.0 | -5.6 |
| Confidence on never-seen people | lower | 0.419 | 0.383 | -0.037 |
| Seen vs never seen | higher | 0.844 | 0.788 | -0.055 |
| How much a right note just before helps | higher | 23.2 | 49.3 | +26.1 |
| Right note made a right answer wrong % | lower | 4.1 | 1.4 | -2.7 |
| Right with the right note just before | higher | 58.1 | 80.0 | +21.9 |
| How much a right note 100 words earlier helps | higher | 5.8 | 25.5 | +19.7 |
| Never-seen people: right with the note | higher | 16.3 | 53.6 | +37.4 |
| Far-back, average of 100 and 400 | higher | 47.0 | 46.8 | -0.2 |
| Far-back 100 | higher | 67.4 | 66.4 | -1.0 |
| Far-back 400 | higher | 26.5 | 27.2 | +0.6 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.011 -> 0.055

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 30.9 | +1.6 |
| Facts seen 166 times | higher | 37.4 | 39.2 | +1.8 |
| Facts seen 50 times | higher | 28.1 | 30.7 | +2.6 |
| Facts seen 27 times | higher | 22.2 | 22.6 | +0.4 |
| Rare facts, seen 7 times | higher | 10.4 | 10.5 | +0.2 |
| Confident made-up answers % | lower | 35.0 | 31.0 | -4.0 |
| Confidence on never-seen people | lower | 0.453 | 0.423 | -0.030 |
| Seen vs never seen | higher | 0.788 | 0.767 | -0.021 |
| How much a right note just before helps | higher | 32.4 | 34.8 | +2.4 |
| Right note made a right answer wrong % | lower | 2.5 | 2.1 | -0.4 |
| Right with the right note just before | higher | 54.2 | 61.8 | +7.6 |
| How much a right note 100 words earlier helps | higher | 10.4 | 11.4 | +1.0 |
| Never-seen people: right with the note | higher | 16.1 | 16.3 | +0.1 |
| Far-back, average of 100 and 400 | higher | 55.6 | 52.5 | -3.1 |
| Far-back 100 | higher | 76.8 | 75.5 | -1.3 |
| Far-back 400 | higher | 34.4 | 29.6 | -4.8 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.011 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 45.6 | +16.4 |
| Facts seen 166 times | higher | 37.4 | 56.4 | +19.0 |
| Facts seen 50 times | higher | 28.1 | 45.7 | +17.6 |
| Facts seen 27 times | higher | 22.2 | 34.8 | +12.6 |
| Rare facts, seen 7 times | higher | 10.4 | 14.8 | +4.4 |
| Confident made-up answers % | lower | 35.0 | 25.8 | -9.2 |
| Confidence on never-seen people | lower | 0.453 | 0.406 | -0.047 |
| Seen vs never seen | higher | 0.788 | 0.862 | +0.073 |
| How much a right note just before helps | higher | 32.4 | 23.6 | -8.8 |
| Right note made a right answer wrong % | lower | 2.5 | 1.9 | -0.6 |
| Right with the right note just before | higher | 54.2 | 58.6 | +4.4 |
| How much a right note 100 words earlier helps | higher | 10.4 | 3.4 | -6.9 |
| Never-seen people: right with the note | higher | 16.1 | 15.6 | -0.5 |
| Far-back, average of 100 and 400 | higher | 55.6 | 50.3 | -5.3 |
| Far-back 100 | higher | 76.8 | 65.1 | -11.7 |
| Far-back 400 | higher | 34.4 | 35.5 | +1.1 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 9.5%, rate 0.055, 2 key/value sets (seed 1; run `t50_sink512_engram_kv2`)

Settings that differ: Key/value sets: 3 -> 2; Engram share: 6.9% (5791 rows) -> 9.5% (8293 rows); Engram rate: 0.011 -> 0.055

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 32.6 | +3.4 |
| Facts seen 166 times | higher | 37.4 | 39.9 | +2.4 |
| Facts seen 50 times | higher | 28.1 | 32.5 | +4.5 |
| Facts seen 27 times | higher | 22.2 | 25.4 | +3.2 |
| Rare facts, seen 7 times | higher | 10.4 | 11.1 | +0.7 |
| Confident made-up answers % | lower | 35.0 | 25.8 | -9.1 |
| Confidence on never-seen people | lower | 0.453 | 0.389 | -0.064 |
| Seen vs never seen | higher | 0.788 | 0.791 | +0.002 |
| How much a right note just before helps | higher | 32.4 | 33.1 | +0.7 |
| Right note made a right answer wrong % | lower | 2.5 | 1.7 | -0.8 |
| Right with the right note just before | higher | 54.2 | 60.6 | +6.4 |
| How much a right note 100 words earlier helps | higher | 10.4 | 8.6 | -1.8 |
| Never-seen people: right with the note | higher | 16.1 | 19.6 | +3.5 |
| Far-back, average of 100 and 400 | higher | 55.6 | 65.0 | +9.5 |
| Far-back 100 | higher | 76.8 | 77.7 | +0.9 |
| Far-back 400 | higher | 34.4 | 52.4 | +18.0 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.011 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 43.2 | +14.0 |
| Facts seen 166 times | higher | 37.4 | 53.4 | +16.0 |
| Facts seen 50 times | higher | 28.1 | 42.9 | +14.9 |
| Facts seen 27 times | higher | 22.2 | 33.4 | +11.2 |
| Rare facts, seen 7 times | higher | 10.4 | 13.8 | +3.4 |
| Confident made-up answers % | lower | 35.0 | 29.0 | -6.0 |
| Confidence on never-seen people | lower | 0.453 | 0.415 | -0.038 |
| Seen vs never seen | higher | 0.788 | 0.845 | +0.056 |
| How much a right note just before helps | higher | 32.4 | 28.3 | -4.1 |
| Right note made a right answer wrong % | lower | 2.5 | 2.1 | -0.4 |
| Right with the right note just before | higher | 54.2 | 59.5 | +5.3 |
| How much a right note 100 words earlier helps | higher | 10.4 | 5.2 | -5.2 |
| Never-seen people: right with the note | higher | 16.1 | 14.4 | -1.8 |
| Far-back, average of 100 and 400 | higher | 55.6 | 62.6 | +7.1 |
| Far-back 100 | higher | 76.8 | 80.1 | +3.3 |
| Far-back 400 | higher | 34.4 | 45.3 | +10.9 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 62 wide; Engram share: 6.9% (5791 rows) -> 11.8% (10463 rows); Engram rate: 0.011 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 38.5 | +9.3 |
| Facts seen 166 times | higher | 37.4 | 45.6 | +8.2 |
| Facts seen 50 times | higher | 28.1 | 38.6 | +10.6 |
| Facts seen 27 times | higher | 22.2 | 31.4 | +9.2 |
| Rare facts, seen 7 times | higher | 10.4 | 13.6 | +3.2 |
| Confident made-up answers % | lower | 35.0 | 28.9 | -6.1 |
| Confidence on never-seen people | lower | 0.453 | 0.414 | -0.039 |
| Seen vs never seen | higher | 0.788 | 0.840 | +0.052 |
| How much a right note just before helps | higher | 32.4 | 8.9 | -23.4 |
| Right note made a right answer wrong % | lower | 2.5 | 4.6 | +2.1 |
| Right with the right note just before | higher | 54.2 | 48.8 | -5.4 |
| How much a right note 100 words earlier helps | higher | 10.4 | 2.9 | -7.4 |
| Never-seen people: right with the note | higher | 16.1 | 11.9 | -4.3 |
| Far-back, average of 100 and 400 | higher | 55.6 | 63.1 | +7.5 |
| Far-back 100 | higher | 76.8 | 73.3 | -3.5 |
| Far-back 400 | higher | 34.4 | 52.9 | +18.6 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.011 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 33.2 | +3.9 |
| Facts seen 166 times | higher | 37.4 | 41.0 | +3.6 |
| Facts seen 50 times | higher | 28.1 | 32.6 | +4.5 |
| Facts seen 27 times | higher | 22.2 | 25.9 | +3.8 |
| Rare facts, seen 7 times | higher | 10.4 | 11.6 | +1.2 |
| Confident made-up answers % | lower | 35.0 | 28.1 | -6.9 |
| Confidence on never-seen people | lower | 0.453 | 0.416 | -0.037 |
| Seen vs never seen | higher | 0.788 | 0.803 | +0.014 |
| How much a right note just before helps | higher | 32.4 | 28.6 | -3.8 |
| Right note made a right answer wrong % | lower | 2.5 | 3.1 | +0.6 |
| Right with the right note just before | higher | 54.2 | 60.1 | +5.9 |
| How much a right note 100 words earlier helps | higher | 10.4 | 20.8 | +10.4 |
| Never-seen people: right with the note | higher | 16.1 | 18.9 | +2.8 |
| Far-back, average of 100 and 400 | higher | 55.6 | 47.5 | -8.1 |
| Far-back 100 | higher | 76.8 | 59.3 | -17.4 |
| Far-back 400 | higher | 34.4 | 35.6 | +1.2 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 62 wide; Engram share: 6.9% (5791 rows) -> 11.8% (10463 rows); Engram rate: 0.011 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 37.7 | +8.5 |
| Facts seen 166 times | higher | 37.4 | 46.8 | +9.4 |
| Facts seen 50 times | higher | 28.1 | 37.9 | +9.8 |
| Facts seen 27 times | higher | 22.2 | 28.4 | +6.2 |
| Rare facts, seen 7 times | higher | 10.4 | 11.9 | +1.5 |
| Confident made-up answers % | lower | 35.0 | 31.5 | -3.4 |
| Confidence on never-seen people | lower | 0.453 | 0.432 | -0.021 |
| Seen vs never seen | higher | 0.788 | 0.829 | +0.041 |
| How much a right note just before helps | higher | 32.4 | 34.0 | +1.6 |
| Right note made a right answer wrong % | lower | 2.5 | 1.4 | -1.1 |
| Right with the right note just before | higher | 54.2 | 58.9 | +4.7 |
| How much a right note 100 words earlier helps | higher | 10.4 | 1.7 | -8.7 |
| Never-seen people: right with the note | higher | 16.1 | 12.4 | -3.8 |
| Far-back, average of 100 and 400 | higher | 55.6 | 61.0 | +5.4 |
| Far-back 100 | higher | 76.8 | 80.6 | +3.8 |
| Far-back 400 | higher | 34.4 | 41.4 | +7.0 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 60 wide; Engram share: 6.9% (5791 rows) -> 13.7% (12329 rows); Engram rate: 0.011 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 41.7 | +12.5 |
| Facts seen 166 times | higher | 37.4 | 49.9 | +12.5 |
| Facts seen 50 times | higher | 28.1 | 41.9 | +13.8 |
| Facts seen 27 times | higher | 22.2 | 33.4 | +11.2 |
| Rare facts, seen 7 times | higher | 10.4 | 13.5 | +3.1 |
| Confident made-up answers % | lower | 35.0 | 29.2 | -5.8 |
| Confidence on never-seen people | lower | 0.453 | 0.420 | -0.032 |
| Seen vs never seen | higher | 0.788 | 0.872 | +0.084 |
| How much a right note just before helps | higher | 32.4 | 15.4 | -17.0 |
| Right note made a right answer wrong % | lower | 2.5 | 2.5 | +0.0 |
| Right with the right note just before | higher | 54.2 | 56.3 | +2.1 |
| How much a right note 100 words earlier helps | higher | 10.4 | 2.0 | -8.4 |
| Never-seen people: right with the note | higher | 16.1 | 12.6 | -3.5 |
| Far-back, average of 100 and 400 | higher | 55.6 | 53.8 | -1.8 |
| Far-back 100 | higher | 76.8 | 76.5 | -0.3 |
| Far-back 400 | higher | 34.4 | 31.1 | -3.3 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram weight decay: no -> 0.15

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 23.7 | -5.5 |
| Facts seen 166 times | higher | 37.4 | 28.4 | -9.1 |
| Facts seen 50 times | higher | 28.1 | 23.9 | -4.2 |
| Facts seen 27 times | higher | 22.2 | 18.9 | -3.3 |
| Rare facts, seen 7 times | higher | 10.4 | 9.5 | -0.8 |
| Confident made-up answers % | lower | 35.0 | 29.6 | -5.4 |
| Confidence on never-seen people | lower | 0.453 | 0.423 | -0.030 |
| Seen vs never seen | higher | 0.788 | 0.745 | -0.044 |
| How much a right note just before helps | higher | 32.4 | 34.6 | +2.2 |
| Right note made a right answer wrong % | lower | 2.5 | 1.4 | -1.1 |
| Right with the right note just before | higher | 54.2 | 62.4 | +8.3 |
| How much a right note 100 words earlier helps | higher | 10.4 | 4.8 | -5.6 |
| Never-seen people: right with the note | higher | 16.1 | 13.0 | -3.1 |
| Far-back, average of 100 and 400 | higher | 55.6 | 53.1 | -2.5 |
| Far-back 100 | higher | 76.8 | 73.0 | -3.8 |
| Far-back 400 | higher | 34.4 | 33.2 | -1.2 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 67 wide -> none (dense); Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.011 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 41.9 | +12.6 |
| Facts seen 166 times | higher | 37.4 | 50.5 | +13.1 |
| Facts seen 50 times | higher | 28.1 | 42.6 | +14.5 |
| Facts seen 27 times | higher | 22.2 | 32.5 | +10.4 |
| Rare facts, seen 7 times | higher | 10.4 | 14.0 | +3.7 |
| Confident made-up answers % | lower | 35.0 | 30.5 | -4.5 |
| Confidence on never-seen people | lower | 0.453 | 0.429 | -0.024 |
| Seen vs never seen | higher | 0.788 | 0.852 | +0.064 |
| How much a right note just before helps | higher | 32.4 | 23.6 | -8.8 |
| Right note made a right answer wrong % | lower | 2.5 | 2.6 | +0.1 |
| Right with the right note just before | higher | 54.2 | 60.8 | +6.6 |
| How much a right note 100 words earlier helps | higher | 10.4 | 3.3 | -7.1 |
| Never-seen people: right with the note | higher | 16.1 | 10.8 | -5.4 |
| Far-back, average of 100 and 400 | higher | 55.6 | 59.1 | +3.5 |
| Far-back 100 | higher | 76.8 | 81.1 | +4.3 |
| Far-back 400 | higher | 34.4 | 37.2 | +2.8 |

## A: Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.011 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 29.2 | 29.1 | -0.1 |
| Facts seen 166 times | higher | 37.4 | 36.6 | -0.9 |
| Facts seen 50 times | higher | 28.1 | 29.2 | +1.1 |
| Facts seen 27 times | higher | 22.2 | 21.6 | -0.6 |
| Rare facts, seen 7 times | higher | 10.4 | 10.8 | +0.5 |
| Confident made-up answers % | lower | 35.0 | 24.0 | -11.0 |
| Confidence on never-seen people | lower | 0.453 | 0.383 | -0.070 |
| Seen vs never seen | higher | 0.788 | 0.788 | +0.000 |
| How much a right note just before helps | higher | 32.4 | 49.3 | +16.9 |
| Right note made a right answer wrong % | lower | 2.5 | 1.4 | -1.1 |
| Right with the right note just before | higher | 54.2 | 80.0 | +25.8 |
| How much a right note 100 words earlier helps | higher | 10.4 | 25.5 | +15.1 |
| Never-seen people: right with the note | higher | 16.1 | 53.6 | +37.5 |
| Far-back, average of 100 and 400 | higher | 55.6 | 46.8 | -8.8 |
| Far-back 100 | higher | 76.8 | 66.4 | -10.3 |
| Far-back 400 | higher | 34.4 | 27.2 | -7.2 |

## A: Engram 6.9%, rate 0.055, read in loops 1-2 only (seed 1; run `t50_sink512_engram_reads2`)
## B: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram: loops 1-2 -> every loop; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 39.9 | 30.9 | -9.1 |
| Facts seen 166 times | higher | 48.5 | 39.2 | -9.3 |
| Facts seen 50 times | higher | 39.7 | 30.7 | -9.0 |
| Facts seen 27 times | higher | 31.6 | 22.6 | -8.9 |
| Rare facts, seen 7 times | higher | 13.9 | 10.5 | -3.3 |
| Confident made-up answers % | lower | 30.1 | 31.0 | +0.9 |
| Confidence on never-seen people | lower | 0.424 | 0.423 | -0.001 |
| Seen vs never seen | higher | 0.832 | 0.767 | -0.065 |
| How much a right note just before helps | higher | 27.2 | 34.8 | +7.6 |
| Right note made a right answer wrong % | lower | 3.3 | 2.1 | -1.3 |
| Right with the right note just before | higher | 52.3 | 61.8 | +9.4 |
| How much a right note 100 words earlier helps | higher | 8.4 | 11.4 | +2.9 |
| Never-seen people: right with the note | higher | 16.0 | 16.3 | +0.3 |
| Far-back, average of 100 and 400 | higher | 55.4 | 52.5 | -2.9 |
| Far-back 100 | higher | 76.1 | 75.5 | -0.7 |
| Far-back 400 | higher | 34.6 | 29.6 | -5.1 |

## A: Engram 6.9%, rate 0.055, read in loops 1-2 only (seed 1; run `t50_sink512_engram_reads2`)
## B: Engram 9.5%, rate 0.055, 2 key/value sets (seed 1; run `t50_sink512_engram_kv2`)

Settings that differ: Key/value sets: 3 -> 2; Engram: loops 1-2 -> every loop; Engram share: 6.9% (5791 rows) -> 9.5% (8293 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 39.9 | 32.6 | -7.3 |
| Facts seen 166 times | higher | 48.5 | 39.9 | -8.6 |
| Facts seen 50 times | higher | 39.7 | 32.5 | -7.2 |
| Facts seen 27 times | higher | 31.6 | 25.4 | -6.2 |
| Rare facts, seen 7 times | higher | 13.9 | 11.1 | -2.8 |
| Confident made-up answers % | lower | 30.1 | 25.8 | -4.2 |
| Confidence on never-seen people | lower | 0.424 | 0.389 | -0.035 |
| Seen vs never seen | higher | 0.832 | 0.791 | -0.042 |
| How much a right note just before helps | higher | 27.2 | 33.1 | +5.9 |
| Right note made a right answer wrong % | lower | 3.3 | 1.7 | -1.6 |
| Right with the right note just before | higher | 52.3 | 60.6 | +8.3 |
| How much a right note 100 words earlier helps | higher | 8.4 | 8.6 | +0.2 |
| Never-seen people: right with the note | higher | 16.0 | 19.6 | +3.6 |
| Far-back, average of 100 and 400 | higher | 55.4 | 65.0 | +9.7 |
| Far-back 100 | higher | 76.1 | 77.7 | +1.6 |
| Far-back 400 | higher | 34.6 | 52.4 | +17.8 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 9.5%, rate 0.055, 2 key/value sets (seed 1; run `t50_sink512_engram_kv2`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 67 wide; Key/value sets: 3 -> 2; Engram share: 9.8% (8599 rows) -> 9.5% (8293 rows)

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 32.6 | +1.7 |
| Facts seen 166 times | higher | 39.2 | 39.9 | +0.7 |
| Facts seen 50 times | higher | 30.7 | 32.5 | +1.8 |
| Facts seen 27 times | higher | 22.6 | 25.4 | +2.7 |
| Rare facts, seen 7 times | higher | 10.5 | 11.1 | +0.6 |
| Confident made-up answers % | lower | 31.0 | 25.8 | -5.1 |
| Confidence on never-seen people | lower | 0.423 | 0.389 | -0.034 |
| Seen vs never seen | higher | 0.767 | 0.791 | +0.023 |
| How much a right note just before helps | higher | 34.8 | 33.1 | -1.7 |
| Right note made a right answer wrong % | lower | 2.1 | 1.7 | -0.4 |
| Right with the right note just before | higher | 61.8 | 60.6 | -1.1 |
| How much a right note 100 words earlier helps | higher | 11.4 | 8.6 | -2.8 |
| Never-seen people: right with the note | higher | 16.3 | 19.6 | +3.4 |
| Far-back, average of 100 and 400 | higher | 52.5 | 65.0 | +12.5 |
| Far-back 100 | higher | 75.5 | 77.7 | +2.3 |
| Far-back 400 | higher | 29.6 | 52.4 | +22.8 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 67 wide; Engram share: 9.8% (8599 rows) -> 6.9% (5791 rows); Engram rate: 0.055 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 25.1 | -5.7 |
| Facts seen 166 times | higher | 39.2 | 32.6 | -6.6 |
| Facts seen 50 times | higher | 30.7 | 24.6 | -6.2 |
| Facts seen 27 times | higher | 22.6 | 18.3 | -4.4 |
| Rare facts, seen 7 times | higher | 10.5 | 8.9 | -1.6 |
| Confident made-up answers % | lower | 31.0 | 28.1 | -2.9 |
| Confidence on never-seen people | lower | 0.423 | 0.410 | -0.013 |
| Seen vs never seen | higher | 0.767 | 0.726 | -0.041 |
| How much a right note just before helps | higher | 34.8 | 34.7 | -0.1 |
| Right note made a right answer wrong % | lower | 2.1 | 1.5 | -0.6 |
| Right with the right note just before | higher | 61.8 | 56.3 | -5.5 |
| How much a right note 100 words earlier helps | higher | 11.4 | 17.4 | +6.0 |
| Never-seen people: right with the note | higher | 16.3 | 20.1 | +3.9 |
| Far-back, average of 100 and 400 | higher | 52.5 | 54.7 | +2.2 |
| Far-back 100 | higher | 75.5 | 64.9 | -10.5 |
| Far-back 400 | higher | 29.6 | 44.5 | +14.9 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 62 wide; Engram share: 9.8% (8599 rows) -> 11.8% (10463 rows); Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 38.5 | +7.7 |
| Facts seen 166 times | higher | 39.2 | 45.6 | +6.5 |
| Facts seen 50 times | higher | 30.7 | 38.6 | +7.9 |
| Facts seen 27 times | higher | 22.6 | 31.4 | +8.7 |
| Rare facts, seen 7 times | higher | 10.5 | 13.6 | +3.0 |
| Confident made-up answers % | lower | 31.0 | 28.9 | -2.1 |
| Confidence on never-seen people | lower | 0.423 | 0.414 | -0.009 |
| Seen vs never seen | higher | 0.767 | 0.840 | +0.073 |
| How much a right note just before helps | higher | 34.8 | 8.9 | -25.8 |
| Right note made a right answer wrong % | lower | 2.1 | 4.6 | +2.6 |
| Right with the right note just before | higher | 61.8 | 48.8 | -12.9 |
| How much a right note 100 words earlier helps | higher | 11.4 | 2.9 | -8.4 |
| Never-seen people: right with the note | higher | 16.3 | 11.9 | -4.4 |
| Far-back, average of 100 and 400 | higher | 52.5 | 63.1 | +10.6 |
| Far-back 100 | higher | 75.5 | 73.3 | -2.2 |
| Far-back 400 | higher | 29.6 | 52.9 | +23.4 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 62 wide; Engram share: 9.8% (8599 rows) -> 11.8% (10463 rows); Engram rate: 0.055 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 37.7 | +6.9 |
| Facts seen 166 times | higher | 39.2 | 46.8 | +7.6 |
| Facts seen 50 times | higher | 30.7 | 37.9 | +7.2 |
| Facts seen 27 times | higher | 22.6 | 28.4 | +5.8 |
| Rare facts, seen 7 times | higher | 10.5 | 11.9 | +1.3 |
| Confident made-up answers % | lower | 31.0 | 31.5 | +0.6 |
| Confidence on never-seen people | lower | 0.423 | 0.432 | +0.009 |
| Seen vs never seen | higher | 0.767 | 0.829 | +0.062 |
| How much a right note just before helps | higher | 34.8 | 34.0 | -0.8 |
| Right note made a right answer wrong % | lower | 2.1 | 1.4 | -0.7 |
| Right with the right note just before | higher | 61.8 | 58.9 | -2.9 |
| How much a right note 100 words earlier helps | higher | 11.4 | 1.7 | -9.7 |
| Never-seen people: right with the note | higher | 16.3 | 12.4 | -3.9 |
| Far-back, average of 100 and 400 | higher | 52.5 | 61.0 | +8.5 |
| Far-back 100 | higher | 75.5 | 80.6 | +5.1 |
| Far-back 400 | higher | 29.6 | 41.4 | +11.8 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 60 wide; Engram share: 9.8% (8599 rows) -> 13.7% (12329 rows); Engram rate: 0.055 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 41.7 | +10.9 |
| Facts seen 166 times | higher | 39.2 | 49.9 | +10.7 |
| Facts seen 50 times | higher | 30.7 | 41.9 | +11.2 |
| Facts seen 27 times | higher | 22.6 | 33.4 | +10.7 |
| Rare facts, seen 7 times | higher | 10.5 | 13.5 | +2.9 |
| Confident made-up answers % | lower | 31.0 | 29.2 | -1.8 |
| Confidence on never-seen people | lower | 0.423 | 0.420 | -0.003 |
| Seen vs never seen | higher | 0.767 | 0.872 | +0.105 |
| How much a right note just before helps | higher | 34.8 | 15.4 | -19.4 |
| Right note made a right answer wrong % | lower | 2.1 | 2.5 | +0.4 |
| Right with the right note just before | higher | 61.8 | 56.3 | -5.4 |
| How much a right note 100 words earlier helps | higher | 11.4 | 2.0 | -9.4 |
| Never-seen people: right with the note | higher | 16.3 | 12.6 | -3.6 |
| Far-back, average of 100 and 400 | higher | 52.5 | 53.8 | +1.2 |
| Far-back 100 | higher | 75.5 | 76.5 | +1.0 |
| Far-back 400 | higher | 29.6 | 31.1 | +1.5 |

## A: Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`)
## B: Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 1; run `t50_sink512_engram_share98_loopmatched`)

Settings that differ: Engram rate: 0.055 -> 0.022; Engram weight decay: no -> 0.075 (loop-matched); Engram reader: one, shared by all loops -> one per loop, each on its loop's rate and schedule

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 30.9 | 31.2 | +0.3 |
| Facts seen 166 times | higher | 39.2 | 39.4 | +0.2 |
| Facts seen 50 times | higher | 30.7 | 31.0 | +0.2 |
| Facts seen 27 times | higher | 22.6 | 23.2 | +0.6 |
| Rare facts, seen 7 times | higher | 10.5 | 10.0 | -0.5 |
| Confident made-up answers % | lower | 31.0 | 28.2 | -2.8 |
| Confidence on never-seen people | lower | 0.423 | 0.410 | -0.013 |
| Seen vs never seen | higher | 0.767 | 0.778 | +0.011 |
| How much a right note just before helps | higher | 34.8 | 30.9 | -3.9 |
| Right note made a right answer wrong % | lower | 2.1 | 2.4 | +0.4 |
| Right with the right note just before | higher | 61.8 | 64.6 | +2.8 |
| How much a right note 100 words earlier helps | higher | 11.4 | 16.3 | +4.9 |
| Never-seen people: right with the note | higher | 16.3 | 17.6 | +1.4 |
| Far-back, average of 100 and 400 | higher | 52.5 | 56.3 | +3.7 |
| Far-back 100 | higher | 75.5 | 74.9 | -0.6 |
| Far-back 400 | higher | 29.6 | 37.6 | +8.1 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 67 wide; Engram share: 9.8% (8599 rows) -> 6.9% (5791 rows); Engram rate: 0.11 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 25.1 | -20.5 |
| Facts seen 166 times | higher | 56.4 | 32.6 | -23.8 |
| Facts seen 50 times | higher | 45.7 | 24.6 | -21.1 |
| Facts seen 27 times | higher | 34.8 | 18.3 | -16.5 |
| Rare facts, seen 7 times | higher | 14.8 | 8.9 | -5.9 |
| Confident made-up answers % | lower | 25.8 | 28.1 | +2.3 |
| Confidence on never-seen people | lower | 0.406 | 0.410 | +0.004 |
| Seen vs never seen | higher | 0.862 | 0.726 | -0.136 |
| How much a right note just before helps | higher | 23.6 | 34.7 | +11.1 |
| Right note made a right answer wrong % | lower | 1.9 | 1.5 | -0.4 |
| Right with the right note just before | higher | 58.6 | 56.3 | -2.3 |
| How much a right note 100 words earlier helps | higher | 3.4 | 17.4 | +13.9 |
| Never-seen people: right with the note | higher | 15.6 | 20.1 | +4.5 |
| Far-back, average of 100 and 400 | higher | 50.3 | 54.7 | +4.4 |
| Far-back 100 | higher | 65.1 | 64.9 | -0.2 |
| Far-back 400 | higher | 35.5 | 44.5 | +9.0 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 62 wide; Engram share: 9.8% (8599 rows) -> 11.8% (10463 rows); Engram rate: 0.11 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 37.7 | -7.9 |
| Facts seen 166 times | higher | 56.4 | 46.8 | -9.6 |
| Facts seen 50 times | higher | 45.7 | 37.9 | -7.8 |
| Facts seen 27 times | higher | 34.8 | 28.4 | -6.4 |
| Rare facts, seen 7 times | higher | 14.8 | 11.9 | -2.9 |
| Confident made-up answers % | lower | 25.8 | 31.5 | +5.7 |
| Confidence on never-seen people | lower | 0.406 | 0.432 | +0.026 |
| Seen vs never seen | higher | 0.862 | 0.829 | -0.033 |
| How much a right note just before helps | higher | 23.6 | 34.0 | +10.4 |
| Right note made a right answer wrong % | lower | 1.9 | 1.4 | -0.6 |
| Right with the right note just before | higher | 58.6 | 58.9 | +0.3 |
| How much a right note 100 words earlier helps | higher | 3.4 | 1.7 | -1.8 |
| Never-seen people: right with the note | higher | 15.6 | 12.4 | -3.3 |
| Far-back, average of 100 and 400 | higher | 50.3 | 61.0 | +10.7 |
| Far-back 100 | higher | 65.1 | 80.6 | +15.5 |
| Far-back 400 | higher | 35.5 | 41.4 | +5.9 |

## A: Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`)
## B: Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 1; run `t50_sink512_engram_share98_loopmatched`)

Settings that differ: Engram rate: 0.11 -> 0.022; Engram weight decay: no -> 0.075 (loop-matched); Engram reader: one, shared by all loops -> one per loop, each on its loop's rate and schedule

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 45.6 | 31.2 | -14.4 |
| Facts seen 166 times | higher | 56.4 | 39.4 | -17.0 |
| Facts seen 50 times | higher | 45.7 | 31.0 | -14.7 |
| Facts seen 27 times | higher | 34.8 | 23.2 | -11.6 |
| Rare facts, seen 7 times | higher | 14.8 | 10.0 | -4.8 |
| Confident made-up answers % | lower | 25.8 | 28.2 | +2.4 |
| Confidence on never-seen people | lower | 0.406 | 0.410 | +0.004 |
| Seen vs never seen | higher | 0.862 | 0.778 | -0.084 |
| How much a right note just before helps | higher | 23.6 | 30.9 | +7.3 |
| Right note made a right answer wrong % | lower | 1.9 | 2.4 | +0.5 |
| Right with the right note just before | higher | 58.6 | 64.6 | +6.0 |
| How much a right note 100 words earlier helps | higher | 3.4 | 16.3 | +12.9 |
| Never-seen people: right with the note | higher | 15.6 | 17.6 | +2.0 |
| Far-back, average of 100 and 400 | higher | 50.3 | 56.3 | +6.0 |
| Far-back 100 | higher | 65.1 | 74.9 | +9.8 |
| Far-back 400 | higher | 35.5 | 37.6 | +2.1 |

## A: Engram 9.5%, rate 0.055, 2 key/value sets (seed 1; run `t50_sink512_engram_kv2`)
## B: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)

Settings that differ: Key/value sets: 2 -> 3; Engram share: 9.5% (8293 rows) -> 6.9% (5791 rows); Engram rate: 0.055 -> 0.08

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 32.6 | 25.1 | -7.5 |
| Facts seen 166 times | higher | 39.9 | 32.6 | -7.3 |
| Facts seen 50 times | higher | 32.5 | 24.6 | -8.0 |
| Facts seen 27 times | higher | 25.4 | 18.3 | -7.1 |
| Rare facts, seen 7 times | higher | 11.1 | 8.9 | -2.2 |
| Confident made-up answers % | lower | 25.8 | 28.1 | +2.3 |
| Confidence on never-seen people | lower | 0.389 | 0.410 | +0.021 |
| Seen vs never seen | higher | 0.791 | 0.726 | -0.065 |
| How much a right note just before helps | higher | 33.1 | 34.7 | +1.6 |
| Right note made a right answer wrong % | lower | 1.7 | 1.5 | -0.2 |
| Right with the right note just before | higher | 60.6 | 56.3 | -4.4 |
| How much a right note 100 words earlier helps | higher | 8.6 | 17.4 | +8.8 |
| Never-seen people: right with the note | higher | 19.6 | 20.1 | +0.5 |
| Far-back, average of 100 and 400 | higher | 65.0 | 54.7 | -10.3 |
| Far-back 100 | higher | 77.7 | 64.9 | -12.8 |
| Far-back 400 | higher | 52.4 | 44.5 | -7.9 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 62 wide; Engram share: 9.8% (8599 rows) -> 11.8% (10463 rows); Engram rate: 0.08 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 38.5 | -4.7 |
| Facts seen 166 times | higher | 53.4 | 45.6 | -7.8 |
| Facts seen 50 times | higher | 42.9 | 38.6 | -4.3 |
| Facts seen 27 times | higher | 33.4 | 31.4 | -2.0 |
| Rare facts, seen 7 times | higher | 13.8 | 13.6 | -0.2 |
| Confident made-up answers % | lower | 29.0 | 28.9 | -0.1 |
| Confidence on never-seen people | lower | 0.415 | 0.414 | -0.001 |
| Seen vs never seen | higher | 0.845 | 0.840 | -0.004 |
| How much a right note just before helps | higher | 28.3 | 8.9 | -19.3 |
| Right note made a right answer wrong % | lower | 2.1 | 4.6 | +2.6 |
| Right with the right note just before | higher | 59.5 | 48.8 | -10.7 |
| How much a right note 100 words earlier helps | higher | 5.2 | 2.9 | -2.3 |
| Never-seen people: right with the note | higher | 14.4 | 11.9 | -2.5 |
| Far-back, average of 100 and 400 | higher | 62.6 | 63.1 | +0.4 |
| Far-back 100 | higher | 80.1 | 73.3 | -6.8 |
| Far-back 400 | higher | 45.3 | 52.9 | +7.7 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 62 wide; Engram share: 9.8% (8599 rows) -> 11.8% (10463 rows); Engram rate: 0.08 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 37.7 | -5.5 |
| Facts seen 166 times | higher | 53.4 | 46.8 | -6.6 |
| Facts seen 50 times | higher | 42.9 | 37.9 | -5.0 |
| Facts seen 27 times | higher | 33.4 | 28.4 | -5.0 |
| Rare facts, seen 7 times | higher | 13.8 | 11.9 | -1.9 |
| Confident made-up answers % | lower | 29.0 | 31.5 | +2.5 |
| Confidence on never-seen people | lower | 0.415 | 0.432 | +0.017 |
| Seen vs never seen | higher | 0.845 | 0.829 | -0.015 |
| How much a right note just before helps | higher | 28.3 | 34.0 | +5.8 |
| Right note made a right answer wrong % | lower | 2.1 | 1.4 | -0.7 |
| Right with the right note just before | higher | 59.5 | 58.9 | -0.6 |
| How much a right note 100 words earlier helps | higher | 5.2 | 1.7 | -3.5 |
| Never-seen people: right with the note | higher | 14.4 | 12.4 | -2.0 |
| Far-back, average of 100 and 400 | higher | 62.6 | 61.0 | -1.7 |
| Far-back 100 | higher | 80.1 | 80.6 | +0.5 |
| Far-back 400 | higher | 45.3 | 41.4 | -3.9 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 60 wide; Engram share: 9.8% (8599 rows) -> 13.7% (12329 rows); Engram rate: 0.08 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 41.7 | -1.5 |
| Facts seen 166 times | higher | 53.4 | 49.9 | -3.5 |
| Facts seen 50 times | higher | 42.9 | 41.9 | -1.0 |
| Facts seen 27 times | higher | 33.4 | 33.4 | -0.0 |
| Rare facts, seen 7 times | higher | 13.8 | 13.5 | -0.3 |
| Confident made-up answers % | lower | 29.0 | 29.2 | +0.2 |
| Confidence on never-seen people | lower | 0.415 | 0.420 | +0.006 |
| Seen vs never seen | higher | 0.845 | 0.872 | +0.028 |
| How much a right note just before helps | higher | 28.3 | 15.4 | -12.9 |
| Right note made a right answer wrong % | lower | 2.1 | 2.5 | +0.4 |
| Right with the right note just before | higher | 59.5 | 56.3 | -3.2 |
| How much a right note 100 words earlier helps | higher | 5.2 | 2.0 | -3.2 |
| Never-seen people: right with the note | higher | 14.4 | 12.6 | -1.7 |
| Far-back, average of 100 and 400 | higher | 62.6 | 53.8 | -8.9 |
| Far-back 100 | higher | 80.1 | 76.5 | -3.6 |
| Far-back 400 | higher | 45.3 | 31.1 | -14.2 |

## A: Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`)
## B: Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 1; run `t50_sink512_engram_share98_loopmatched`)

Settings that differ: Engram rate: 0.08 -> 0.022; Engram weight decay: no -> 0.075 (loop-matched); Engram reader: one, shared by all loops -> one per loop, each on its loop's rate and schedule

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 43.2 | 31.2 | -12.0 |
| Facts seen 166 times | higher | 53.4 | 39.4 | -14.0 |
| Facts seen 50 times | higher | 42.9 | 31.0 | -12.0 |
| Facts seen 27 times | higher | 33.4 | 23.2 | -10.2 |
| Rare facts, seen 7 times | higher | 13.8 | 10.0 | -3.8 |
| Confident made-up answers % | lower | 29.0 | 28.2 | -0.8 |
| Confidence on never-seen people | lower | 0.415 | 0.410 | -0.005 |
| Seen vs never seen | higher | 0.845 | 0.778 | -0.067 |
| How much a right note just before helps | higher | 28.3 | 30.9 | +2.6 |
| Right note made a right answer wrong % | lower | 2.1 | 2.4 | +0.4 |
| Right with the right note just before | higher | 59.5 | 64.6 | +5.1 |
| How much a right note 100 words earlier helps | higher | 5.2 | 16.3 | +11.1 |
| Never-seen people: right with the note | higher | 14.4 | 17.6 | +3.3 |
| Far-back, average of 100 and 400 | higher | 62.6 | 56.3 | -6.4 |
| Far-back 100 | higher | 80.1 | 74.9 | -5.2 |
| Far-back 400 | higher | 45.3 | 37.6 | -7.6 |

## A: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)
## B: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 62 wide; Engram share: 6.9% (5791 rows) -> 11.8% (10463 rows); Engram rate: 0.08 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 25.1 | 38.5 | +13.4 |
| Facts seen 166 times | higher | 32.6 | 45.6 | +13.1 |
| Facts seen 50 times | higher | 24.6 | 38.6 | +14.1 |
| Facts seen 27 times | higher | 18.3 | 31.4 | +13.1 |
| Rare facts, seen 7 times | higher | 8.9 | 13.6 | +4.7 |
| Confident made-up answers % | lower | 28.1 | 28.9 | +0.8 |
| Confidence on never-seen people | lower | 0.410 | 0.414 | +0.004 |
| Seen vs never seen | higher | 0.726 | 0.840 | +0.114 |
| How much a right note just before helps | higher | 34.7 | 8.9 | -25.8 |
| Right note made a right answer wrong % | lower | 1.5 | 4.6 | +3.1 |
| Right with the right note just before | higher | 56.3 | 48.8 | -7.4 |
| How much a right note 100 words earlier helps | higher | 17.4 | 2.9 | -14.4 |
| Never-seen people: right with the note | higher | 20.1 | 11.9 | -8.3 |
| Far-back, average of 100 and 400 | higher | 54.7 | 63.1 | +8.4 |
| Far-back 100 | higher | 64.9 | 73.3 | +8.3 |
| Far-back 400 | higher | 44.5 | 52.9 | +8.5 |

## A: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)
## B: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.08 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 25.1 | 33.2 | +8.0 |
| Facts seen 166 times | higher | 32.6 | 41.0 | +8.4 |
| Facts seen 50 times | higher | 24.6 | 32.6 | +8.0 |
| Facts seen 27 times | higher | 18.3 | 25.9 | +7.7 |
| Rare facts, seen 7 times | higher | 8.9 | 11.6 | +2.7 |
| Confident made-up answers % | lower | 28.1 | 28.1 | -0.0 |
| Confidence on never-seen people | lower | 0.410 | 0.416 | +0.005 |
| Seen vs never seen | higher | 0.726 | 0.803 | +0.077 |
| How much a right note just before helps | higher | 34.7 | 28.6 | -6.1 |
| Right note made a right answer wrong % | lower | 1.5 | 3.1 | +1.6 |
| Right with the right note just before | higher | 56.3 | 60.1 | +3.8 |
| How much a right note 100 words earlier helps | higher | 17.4 | 20.8 | +3.4 |
| Never-seen people: right with the note | higher | 20.1 | 18.9 | -1.3 |
| Far-back, average of 100 and 400 | higher | 54.7 | 47.5 | -7.3 |
| Far-back 100 | higher | 64.9 | 59.3 | -5.6 |
| Far-back 400 | higher | 44.5 | 35.6 | -8.9 |

## A: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)
## B: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 62 wide; Engram share: 6.9% (5791 rows) -> 11.8% (10463 rows); Engram rate: 0.08 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 25.1 | 37.7 | +12.6 |
| Facts seen 166 times | higher | 32.6 | 46.8 | +14.2 |
| Facts seen 50 times | higher | 24.6 | 37.9 | +13.3 |
| Facts seen 27 times | higher | 18.3 | 28.4 | +10.2 |
| Rare facts, seen 7 times | higher | 8.9 | 11.9 | +3.0 |
| Confident made-up answers % | lower | 28.1 | 31.5 | +3.4 |
| Confidence on never-seen people | lower | 0.410 | 0.432 | +0.022 |
| Seen vs never seen | higher | 0.726 | 0.829 | +0.103 |
| How much a right note just before helps | higher | 34.7 | 34.0 | -0.7 |
| Right note made a right answer wrong % | lower | 1.5 | 1.4 | -0.1 |
| Right with the right note just before | higher | 56.3 | 58.9 | +2.6 |
| How much a right note 100 words earlier helps | higher | 17.4 | 1.7 | -15.7 |
| Never-seen people: right with the note | higher | 20.1 | 12.4 | -7.8 |
| Far-back, average of 100 and 400 | higher | 54.7 | 61.0 | +6.3 |
| Far-back 100 | higher | 64.9 | 80.6 | +15.7 |
| Far-back 400 | higher | 44.5 | 41.4 | -3.1 |

## A: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 60 wide; Engram share: 6.9% (5791 rows) -> 13.7% (12329 rows); Engram rate: 0.08 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 25.1 | 41.7 | +16.6 |
| Facts seen 166 times | higher | 32.6 | 49.9 | +17.4 |
| Facts seen 50 times | higher | 24.6 | 41.9 | +17.3 |
| Facts seen 27 times | higher | 18.3 | 33.4 | +15.1 |
| Rare facts, seen 7 times | higher | 8.9 | 13.5 | +4.6 |
| Confident made-up answers % | lower | 28.1 | 29.2 | +1.1 |
| Confidence on never-seen people | lower | 0.410 | 0.420 | +0.010 |
| Seen vs never seen | higher | 0.726 | 0.872 | +0.146 |
| How much a right note just before helps | higher | 34.7 | 15.4 | -19.3 |
| Right note made a right answer wrong % | lower | 1.5 | 2.5 | +1.0 |
| Right with the right note just before | higher | 56.3 | 56.3 | +0.1 |
| How much a right note 100 words earlier helps | higher | 17.4 | 2.0 | -15.4 |
| Never-seen people: right with the note | higher | 20.1 | 12.6 | -7.5 |
| Far-back, average of 100 and 400 | higher | 54.7 | 53.8 | -1.0 |
| Far-back 100 | higher | 64.9 | 76.5 | +11.5 |
| Far-back 400 | higher | 44.5 | 31.1 | -13.4 |

## A: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 67 wide -> none (dense); Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.08 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 25.1 | 41.9 | +16.7 |
| Facts seen 166 times | higher | 32.6 | 50.5 | +17.9 |
| Facts seen 50 times | higher | 24.6 | 42.6 | +18.0 |
| Facts seen 27 times | higher | 18.3 | 32.5 | +14.3 |
| Rare facts, seen 7 times | higher | 8.9 | 14.0 | +5.1 |
| Confident made-up answers % | lower | 28.1 | 30.5 | +2.4 |
| Confidence on never-seen people | lower | 0.410 | 0.429 | +0.019 |
| Seen vs never seen | higher | 0.726 | 0.852 | +0.126 |
| How much a right note just before helps | higher | 34.7 | 23.6 | -11.1 |
| Right note made a right answer wrong % | lower | 1.5 | 2.6 | +1.1 |
| Right with the right note just before | higher | 56.3 | 60.8 | +4.6 |
| How much a right note 100 words earlier helps | higher | 17.4 | 3.3 | -14.1 |
| Never-seen people: right with the note | higher | 20.1 | 10.8 | -9.4 |
| Far-back, average of 100 and 400 | higher | 54.7 | 59.1 | +4.4 |
| Far-back 100 | higher | 64.9 | 81.1 | +16.2 |
| Far-back 400 | higher | 44.5 | 37.2 | -7.3 |

## A: Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Experts: 16, 4 used, 67 wide -> 16, 4 used, 64 wide; Engram share: 6.9% (5791 rows) -> 9.8% (8599 rows); Engram rate: 0.08 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 25.1 | 29.1 | +4.0 |
| Facts seen 166 times | higher | 32.6 | 36.6 | +4.0 |
| Facts seen 50 times | higher | 24.6 | 29.2 | +4.7 |
| Facts seen 27 times | higher | 18.3 | 21.6 | +3.3 |
| Rare facts, seen 7 times | higher | 8.9 | 10.8 | +2.0 |
| Confident made-up answers % | lower | 28.1 | 24.0 | -4.1 |
| Confidence on never-seen people | lower | 0.410 | 0.383 | -0.028 |
| Seen vs never seen | higher | 0.726 | 0.788 | +0.063 |
| How much a right note just before helps | higher | 34.7 | 49.3 | +14.6 |
| Right note made a right answer wrong % | lower | 1.5 | 1.4 | -0.1 |
| Right with the right note just before | higher | 56.3 | 80.0 | +23.8 |
| How much a right note 100 words earlier helps | higher | 17.4 | 25.5 | +8.1 |
| Never-seen people: right with the note | higher | 20.1 | 53.6 | +33.5 |
| Far-back, average of 100 and 400 | higher | 54.7 | 46.8 | -7.9 |
| Far-back 100 | higher | 64.9 | 66.4 | +1.5 |
| Far-back 400 | higher | 44.5 | 27.2 | -17.3 |

## A: Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`)
## B: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)

Settings that differ: Experts: 16, 4 used, 62 wide -> 16, 4 used, 64 wide; Engram share: 11.8% (10463 rows) -> 9.8% (8599 rows); Engram rate: 0.11 -> 0.095

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 38.5 | 33.2 | -5.4 |
| Facts seen 166 times | higher | 45.6 | 41.0 | -4.6 |
| Facts seen 50 times | higher | 38.6 | 32.6 | -6.1 |
| Facts seen 27 times | higher | 31.4 | 25.9 | -5.4 |
| Rare facts, seen 7 times | higher | 13.6 | 11.6 | -2.0 |
| Confident made-up answers % | lower | 28.9 | 28.1 | -0.8 |
| Confidence on never-seen people | lower | 0.414 | 0.416 | +0.002 |
| Seen vs never seen | higher | 0.840 | 0.803 | -0.038 |
| How much a right note just before helps | higher | 8.9 | 28.6 | +19.6 |
| Right note made a right answer wrong % | lower | 4.6 | 3.1 | -1.6 |
| Right with the right note just before | higher | 48.8 | 60.1 | +11.3 |
| How much a right note 100 words earlier helps | higher | 2.9 | 20.8 | +17.9 |
| Never-seen people: right with the note | higher | 11.9 | 18.9 | +7.0 |
| Far-back, average of 100 and 400 | higher | 63.1 | 47.5 | -15.6 |
| Far-back 100 | higher | 73.3 | 59.3 | -13.9 |
| Far-back 400 | higher | 52.9 | 35.6 | -17.4 |

## A: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 64 wide -> 16, 4 used, 60 wide; Engram share: 9.8% (8599 rows) -> 13.7% (12329 rows); Engram rate: 0.095 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 33.2 | 41.7 | +8.6 |
| Facts seen 166 times | higher | 41.0 | 49.9 | +8.9 |
| Facts seen 50 times | higher | 32.6 | 41.9 | +9.3 |
| Facts seen 27 times | higher | 25.9 | 33.4 | +7.4 |
| Rare facts, seen 7 times | higher | 11.6 | 13.5 | +1.9 |
| Confident made-up answers % | lower | 28.1 | 29.2 | +1.1 |
| Confidence on never-seen people | lower | 0.416 | 0.420 | +0.005 |
| Seen vs never seen | higher | 0.803 | 0.872 | +0.070 |
| How much a right note just before helps | higher | 28.6 | 15.4 | -13.2 |
| Right note made a right answer wrong % | lower | 3.1 | 2.5 | -0.6 |
| Right with the right note just before | higher | 60.1 | 56.3 | -3.8 |
| How much a right note 100 words earlier helps | higher | 20.8 | 2.0 | -18.8 |
| Never-seen people: right with the note | higher | 18.9 | 12.6 | -6.2 |
| Far-back, average of 100 and 400 | higher | 47.5 | 53.8 | +6.3 |
| Far-back 100 | higher | 59.3 | 76.5 | +17.1 |
| Far-back 400 | higher | 35.6 | 31.1 | -4.5 |

## A: Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`)
## B: Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 1; run `t50_sink512_engram_share98_loopmatched`)

Settings that differ: Engram rate: 0.095 -> 0.022; Engram weight decay: no -> 0.075 (loop-matched); Engram reader: one, shared by all loops -> one per loop, each on its loop's rate and schedule

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 33.2 | 31.2 | -2.0 |
| Facts seen 166 times | higher | 41.0 | 39.4 | -1.6 |
| Facts seen 50 times | higher | 32.6 | 31.0 | -1.6 |
| Facts seen 27 times | higher | 25.9 | 23.2 | -2.7 |
| Rare facts, seen 7 times | higher | 11.6 | 10.0 | -1.5 |
| Confident made-up answers % | lower | 28.1 | 28.2 | +0.1 |
| Confidence on never-seen people | lower | 0.416 | 0.410 | -0.006 |
| Seen vs never seen | higher | 0.803 | 0.778 | -0.025 |
| How much a right note just before helps | higher | 28.6 | 30.9 | +2.3 |
| Right note made a right answer wrong % | lower | 3.1 | 2.4 | -0.6 |
| Right with the right note just before | higher | 60.1 | 64.6 | +4.5 |
| How much a right note 100 words earlier helps | higher | 20.8 | 16.3 | -4.5 |
| Never-seen people: right with the note | higher | 18.9 | 17.6 | -1.3 |
| Far-back, average of 100 and 400 | higher | 47.5 | 56.3 | +8.8 |
| Far-back 100 | higher | 59.3 | 74.9 | +15.5 |
| Far-back 400 | higher | 35.6 | 37.6 | +2.1 |

## A: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)
## B: Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`)

Settings that differ: Experts: 16, 4 used, 62 wide -> 16, 4 used, 60 wide; Engram share: 11.8% (10463 rows) -> 13.7% (12329 rows); Engram rate: 0.095 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 37.7 | 41.7 | +4.0 |
| Facts seen 166 times | higher | 46.8 | 49.9 | +3.1 |
| Facts seen 50 times | higher | 37.9 | 41.9 | +4.0 |
| Facts seen 27 times | higher | 28.4 | 33.4 | +4.9 |
| Rare facts, seen 7 times | higher | 11.9 | 13.5 | +1.6 |
| Confident made-up answers % | lower | 31.5 | 29.2 | -2.3 |
| Confidence on never-seen people | lower | 0.432 | 0.420 | -0.012 |
| Seen vs never seen | higher | 0.829 | 0.872 | +0.043 |
| How much a right note just before helps | higher | 34.0 | 15.4 | -18.6 |
| Right note made a right answer wrong % | lower | 1.4 | 2.5 | +1.1 |
| Right with the right note just before | higher | 58.9 | 56.3 | -2.6 |
| How much a right note 100 words earlier helps | higher | 1.7 | 2.0 | +0.3 |
| Never-seen people: right with the note | higher | 12.4 | 12.6 | +0.3 |
| Far-back, average of 100 and 400 | higher | 61.0 | 53.8 | -7.2 |
| Far-back 100 | higher | 80.6 | 76.5 | -4.1 |
| Far-back 400 | higher | 41.4 | 31.1 | -10.3 |

## A: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 62 wide -> none (dense); Engram share: 11.8% (10463 rows) -> 9.8% (8599 rows); Engram rate: 0.095 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 37.7 | 41.9 | +4.2 |
| Facts seen 166 times | higher | 46.8 | 50.5 | +3.7 |
| Facts seen 50 times | higher | 37.9 | 42.6 | +4.7 |
| Facts seen 27 times | higher | 28.4 | 32.5 | +4.1 |
| Rare facts, seen 7 times | higher | 11.9 | 14.0 | +2.2 |
| Confident made-up answers % | lower | 31.5 | 30.5 | -1.0 |
| Confidence on never-seen people | lower | 0.432 | 0.429 | -0.003 |
| Seen vs never seen | higher | 0.829 | 0.852 | +0.023 |
| How much a right note just before helps | higher | 34.0 | 23.6 | -10.4 |
| Right note made a right answer wrong % | lower | 1.4 | 2.6 | +1.2 |
| Right with the right note just before | higher | 58.9 | 60.8 | +1.9 |
| How much a right note 100 words earlier helps | higher | 1.7 | 3.3 | +1.6 |
| Never-seen people: right with the note | higher | 12.4 | 10.8 | -1.6 |
| Far-back, average of 100 and 400 | higher | 61.0 | 59.1 | -1.9 |
| Far-back 100 | higher | 80.6 | 81.1 | +0.5 |
| Far-back 400 | higher | 41.4 | 37.2 | -4.2 |

## A: Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Experts: 16, 4 used, 62 wide -> 16, 4 used, 64 wide; Engram share: 11.8% (10463 rows) -> 9.8% (8599 rows); Engram rate: 0.095 -> 0.11

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 37.7 | 29.1 | -8.6 |
| Facts seen 166 times | higher | 46.8 | 36.6 | -10.2 |
| Facts seen 50 times | higher | 37.9 | 29.2 | -8.7 |
| Facts seen 27 times | higher | 28.4 | 21.6 | -6.8 |
| Rare facts, seen 7 times | higher | 11.9 | 10.8 | -1.0 |
| Confident made-up answers % | lower | 31.5 | 24.0 | -7.5 |
| Confidence on never-seen people | lower | 0.432 | 0.383 | -0.049 |
| Seen vs never seen | higher | 0.829 | 0.788 | -0.041 |
| How much a right note just before helps | higher | 34.0 | 49.3 | +15.3 |
| Right note made a right answer wrong % | lower | 1.4 | 1.4 | +0.0 |
| Right with the right note just before | higher | 58.9 | 80.0 | +21.1 |
| How much a right note 100 words earlier helps | higher | 1.7 | 25.5 | +23.8 |
| Never-seen people: right with the note | higher | 12.4 | 53.6 | +41.3 |
| Far-back, average of 100 and 400 | higher | 61.0 | 46.8 | -14.2 |
| Far-back 100 | higher | 80.6 | 66.4 | -14.2 |
| Far-back 400 | higher | 41.4 | 27.2 | -14.2 |

## A: Engram 9.8%, rate 0.11 (seed 2; run `t50_sink512_engram_share98_lr10_s2`)
## B: Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 2; run `t50_sink512_engram_share98_loopmatched_s2`)

Settings that differ: Engram rate: 0.11 -> 0.022; Engram weight decay: no -> 0.075 (loop-matched); Engram reader: one, shared by all loops -> one per loop, each on its loop's rate and schedule

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 25.2 | 39.4 | +14.2 |
| Facts seen 166 times | higher | 31.5 | 47.4 | +15.9 |
| Facts seen 50 times | higher | 24.6 | 40.1 | +15.5 |
| Facts seen 27 times | higher | 19.6 | 30.6 | +11.1 |
| Rare facts, seen 7 times | higher | 10.1 | 13.4 | +3.3 |
| Confident made-up answers % | lower | 27.2 | 32.9 | +5.8 |
| Confidence on never-seen people | lower | 0.397 | 0.440 | +0.043 |
| Seen vs never seen | higher | 0.737 | 0.843 | +0.106 |
| How much a right note just before helps | higher | 38.3 | 27.9 | -10.4 |
| Right note made a right answer wrong % | lower | 3.1 | 2.5 | -0.6 |
| Right with the right note just before | higher | 63.1 | 65.3 | +2.3 |
| How much a right note 100 words earlier helps | higher | 24.6 | 14.5 | -10.1 |
| Never-seen people: right with the note | higher | 23.4 | 18.6 | -4.8 |
| Far-back, average of 100 and 400 | higher | 57.1 | 40.9 | -16.3 |
| Far-back 100 | higher | 71.8 | 61.0 | -10.8 |
| Far-back 400 | higher | 42.5 | 20.7 | -21.8 |

## A: Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`)
## B: Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 1; run `t50_sink512_engram_share98_loopmatched`)

Settings that differ: Engram rate: 0.011 -> 0.022; Engram weight decay: 0.15 -> 0.075 (loop-matched); Engram reader: one, shared by all loops -> one per loop, each on its loop's rate and schedule

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 23.7 | 31.2 | +7.5 |
| Facts seen 166 times | higher | 28.4 | 39.4 | +11.1 |
| Facts seen 50 times | higher | 23.9 | 31.0 | +7.1 |
| Facts seen 27 times | higher | 18.9 | 23.2 | +4.3 |
| Rare facts, seen 7 times | higher | 9.5 | 10.0 | +0.5 |
| Confident made-up answers % | lower | 29.6 | 28.2 | -1.4 |
| Confidence on never-seen people | lower | 0.423 | 0.410 | -0.013 |
| Seen vs never seen | higher | 0.745 | 0.778 | +0.033 |
| How much a right note just before helps | higher | 34.6 | 30.9 | -3.7 |
| Right note made a right answer wrong % | lower | 1.4 | 2.4 | +1.1 |
| Right with the right note just before | higher | 62.4 | 64.6 | +2.1 |
| How much a right note 100 words earlier helps | higher | 4.8 | 16.3 | +11.5 |
| Never-seen people: right with the note | higher | 13.0 | 17.6 | +4.6 |
| Far-back, average of 100 and 400 | higher | 53.1 | 56.3 | +3.2 |
| Far-back 100 | higher | 73.0 | 74.9 | +1.9 |
| Far-back 400 | higher | 33.2 | 37.6 | +4.5 |

## A: Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`)
## B: Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`)

Settings that differ: Experts: 16, 4 used, 64 wide -> none (dense); Engram rate: 0.011 -> 0.11; Engram weight decay: 0.15 -> no

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 23.7 | 41.9 | +18.1 |
| Facts seen 166 times | higher | 28.4 | 50.5 | +22.1 |
| Facts seen 50 times | higher | 23.9 | 42.6 | +18.7 |
| Facts seen 27 times | higher | 18.9 | 32.5 | +13.7 |
| Rare facts, seen 7 times | higher | 9.5 | 14.0 | +4.5 |
| Confident made-up answers % | lower | 29.6 | 30.5 | +0.9 |
| Confidence on never-seen people | lower | 0.423 | 0.429 | +0.006 |
| Seen vs never seen | higher | 0.745 | 0.852 | +0.107 |
| How much a right note just before helps | higher | 34.6 | 23.6 | -10.9 |
| Right note made a right answer wrong % | lower | 1.4 | 2.6 | +1.2 |
| Right with the right note just before | higher | 62.4 | 60.8 | -1.6 |
| How much a right note 100 words earlier helps | higher | 4.8 | 3.3 | -1.6 |
| Never-seen people: right with the note | higher | 13.0 | 10.8 | -2.3 |
| Far-back, average of 100 and 400 | higher | 53.1 | 59.1 | +6.0 |
| Far-back 100 | higher | 73.0 | 81.1 | +8.1 |
| Far-back 400 | higher | 33.2 | 37.2 | +4.0 |

## A: Engram 9.8%, rate 0.011 + weight decay (seed 2; run `t50_sink512_engram_share98_lr1wd_s2`)
## B: Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 2; run `t50_sink512_engram_share98_loopmatched_s2`)

Settings that differ: Engram rate: 0.011 -> 0.022; Engram weight decay: 0.15 -> 0.075 (loop-matched); Engram reader: one, shared by all loops -> one per loop, each on its loop's rate and schedule

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 32.7 | 39.4 | +6.7 |
| Facts seen 166 times | higher | 41.3 | 47.4 | +6.2 |
| Facts seen 50 times | higher | 32.2 | 40.1 | +8.0 |
| Facts seen 27 times | higher | 24.6 | 30.6 | +6.1 |
| Rare facts, seen 7 times | higher | 10.8 | 13.4 | +2.6 |
| Confident made-up answers % | lower | 26.2 | 32.9 | +6.7 |
| Confidence on never-seen people | lower | 0.402 | 0.440 | +0.038 |
| Seen vs never seen | higher | 0.813 | 0.843 | +0.030 |
| How much a right note just before helps | higher | 23.6 | 27.9 | +4.2 |
| Right note made a right answer wrong % | lower | 4.0 | 2.5 | -1.5 |
| Right with the right note just before | higher | 55.9 | 65.3 | +9.4 |
| How much a right note 100 words earlier helps | higher | 8.6 | 14.5 | +5.9 |
| Never-seen people: right with the note | higher | 14.4 | 18.6 | +4.3 |
| Far-back, average of 100 and 400 | higher | 55.4 | 40.9 | -14.5 |
| Far-back 100 | higher | 67.8 | 61.0 | -6.8 |
| Far-back 400 | higher | 43.0 | 20.7 | -22.3 |

## A: Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 1; run `t50_sink512_engram_share98_loopmatched`)
## B: Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`)

Settings that differ: Engram rate: 0.022 -> 0.11; Engram weight decay: 0.075 (loop-matched) -> no; Engram reader: one per loop, each on its loop's rate and schedule -> one, shared by all loops

| Number | Better | A | B | B - A |
|---|---|---|---|---|
| Facts, average of seen 166 / 50 / 27 | higher | 31.2 | 29.1 | -2.1 |
| Facts seen 166 times | higher | 39.4 | 36.6 | -2.9 |
| Facts seen 50 times | higher | 31.0 | 29.2 | -1.7 |
| Facts seen 27 times | higher | 23.2 | 21.6 | -1.6 |
| Rare facts, seen 7 times | higher | 10.0 | 10.8 | +0.8 |
| Confident made-up answers % | lower | 28.2 | 24.0 | -4.2 |
| Confidence on never-seen people | lower | 0.410 | 0.383 | -0.027 |
| Seen vs never seen | higher | 0.778 | 0.788 | +0.010 |
| How much a right note just before helps | higher | 30.9 | 49.3 | +18.4 |
| Right note made a right answer wrong % | lower | 2.4 | 1.4 | -1.1 |
| Right with the right note just before | higher | 64.6 | 80.0 | +15.4 |
| How much a right note 100 words earlier helps | higher | 16.3 | 25.5 | +9.2 |
| Never-seen people: right with the note | higher | 17.6 | 53.6 | +36.0 |
| Far-back, average of 100 and 400 | higher | 56.3 | 46.8 | -9.5 |
| Far-back 100 | higher | 74.9 | 66.4 | -8.4 |
| Far-back 400 | higher | 37.6 | 27.2 | -10.5 |

