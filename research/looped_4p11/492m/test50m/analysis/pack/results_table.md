# All scored models, the numbers that matter (new tests)

One row per run. Settings are in `models.json`.

| Run | Facts, average of seen 166 / 50 / 27 (higher) | Facts seen 166 times (higher) | Facts seen 50 times (higher) | Facts seen 27 times (higher) | Rare facts, seen 7 times (higher) | Confident made-up answers % (lower) | Confidence on never-seen people (lower) | Seen vs never seen (higher) | How much a right note just before helps (higher) | Right note made a right answer wrong % (lower) | Right with the right note just before (higher) | How much a right note 100 words earlier helps (higher) | Never-seen people: right with the note (higher) | Far-back, average of 100 and 400 (higher) | Far-back 100 (higher) | Far-back 400 (higher) | Loss per letter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Whole text, dense (no experts) (seed 1; run `t50_A_dense`) | 19.1 | 22.8 | 18.9 | 15.6 | 9.9 | 27.9 | 0.406 | 0.688 | 50.1 | 1.1 | 73.8 | 44.1 | 31.8 | 42.3 | 59.1 | 25.4 | 0.7174 |
| Whole text, 16 experts, before the speed fixes (seed 1; run `t50_B_experts`) | 22.4 | 27.0 | 22.4 | 18.0 | 9.8 | 35.1 | 0.453 | 0.679 | 34.6 | 1.9 | 64.5 | 22.1 | 16.8 | 47.0 | 64.9 | 29.1 | 0.7324 |
| Whole text, experts + exact copies of the biggest weights (seed 1; run `t50_G_exact`) | 18.7 | 21.5 | 19.3 | 15.3 | 8.8 | 35.3 | 0.452 | 0.696 | 43.5 | 1.8 | 69.1 | 13.3 | 10.4 | 47.1 | 64.8 | 29.4 | 0.7266 |
| Whole text, no Engram (seed 1; run `t50_B2_new`) | 22.2 | 25.2 | 22.4 | 18.8 | 10.2 | 38.2 | 0.469 | 0.717 | 38.4 | 1.5 | 66.9 | 25.0 | 16.6 | 47.8 | 63.3 | 32.3 | 0.7305 |
| Look back 256, no Engram (seed 1; run `t50_C_local`) | 19.1 | 22.3 | 19.3 | 15.8 | 9.5 | 32.8 | 0.434 | 0.696 | 36.0 | 2.8 | 62.2 | 22.9 | 19.5 | 43.0 | 57.6 | 28.4 | 0.7267 |
| Look back 512, no Engram (seed 1; run `t50_C2_local512`) | 18.8 | 22.0 | 18.6 | 15.8 | 8.8 | 39.1 | 0.472 | 0.703 | 37.4 | 1.9 | 60.8 | 20.6 | 14.6 | 43.8 | 57.3 | 30.3 | 0.7271 |
| Whole text, no Engram (seed 2; run `t50_B2_s2`) | 21.2 | 25.9 | 20.6 | 17.0 | 8.6 | 33.4 | 0.441 | 0.691 | 32.1 | 1.5 | 60.9 | 26.7 | 13.1 | 45.5 | 63.6 | 27.5 | 0.7299 |
| Look back 256, no Engram (seed 2; run `t50_C_s2`) | 12.4 | 15.0 | 12.3 | 10.0 | 7.8 | 33.8 | 0.439 | 0.581 | 56.8 | 0.6 | 66.3 | 37.6 | 22.1 | 48.2 | 64.4 | 32.0 | 0.7265 |
| Look back 512, no Engram (seed 2; run `t50_C2_s2`) | 15.1 | 18.2 | 14.6 | 12.6 | 7.7 | 41.4 | 0.488 | 0.608 | 29.8 | 2.6 | 51.2 | 20.3 | 13.3 | 51.8 | 69.0 | 34.7 | 0.7283 |
| Look back 256 + sink, no Engram (seed 1; run `t50_D_local_sink`) | 24.2 | 28.3 | 24.4 | 20.0 | 10.6 | 34.6 | 0.447 | 0.768 | 34.4 | 1.8 | 65.3 | 11.6 | 12.0 | 60.8 | 77.8 | 43.7 | 0.7246 |
| Whole text + Engram once (6.9%, rate 0.055) (seed 2; run `t50_whole_engram_once`) | 37.3 | 45.6 | 36.7 | 29.6 | 13.4 | 29.4 | 0.416 | 0.810 | 40.0 | 1.8 | 66.1 | 10.6 | 20.9 | 52.6 | 68.0 | 37.2 | 0.7299 |
| Whole text + Engram every loop (6.9%, rate 0.055) (seed 2; run `t50_whole_engram_loops`) | 39.7 | 48.1 | 39.1 | 31.8 | 14.2 | 31.2 | 0.435 | 0.839 | 36.5 | 2.1 | 63.6 | 10.9 | 15.4 | 42.7 | 56.3 | 29.0 | 0.7288 |
| 256 + sink + Engram once (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_once`) | 31.7 | 40.2 | 30.1 | 24.8 | 10.8 | 26.0 | 0.402 | 0.791 | 37.6 | 2.9 | 56.9 | 6.0 | 14.0 | 60.8 | 72.3 | 49.4 | 0.7244 |
| 256 + sink + Engram every loop (6.9%, rate 0.055) (seed 1; run `t50_sink_engram_loops`) | 40.3 | 50.3 | 40.2 | 30.3 | 12.7 | 31.9 | 0.435 | 0.825 | 19.9 | 3.1 | 58.1 | 4.9 | 13.0 | 56.9 | 70.1 | 43.7 | 0.7229 |
| Pico-style 50M (seed 2; run `t50_pico50`) | 43.7 | 50.7 | 42.9 | 37.4 | 19.3 | 33.6 | 0.445 | 0.809 | 32.8 | 2.9 | 65.5 | 5.0 | 13.1 | 50.4 | 74.2 | 26.5 | 0.7024 |
| Engram 6.9%, rate 0.055 (seed 1; run `t50_sink512_engram_loops`) | 44.2 | 53.9 | 44.2 | 34.4 | 13.7 | 29.6 | 0.419 | 0.844 | 23.2 | 4.1 | 58.1 | 5.8 | 16.3 | 47.0 | 67.4 | 26.5 | 0.7254 |
| Engram 6.9%, rate 0.011 (seed 1; run `t50_sink512_engram_lr1`) | 29.2 | 37.4 | 28.1 | 22.2 | 10.4 | 35.0 | 0.453 | 0.788 | 32.4 | 2.5 | 54.2 | 10.4 | 16.1 | 55.6 | 76.8 | 34.4 | 0.7233 |
| Engram 6.9%, rate 0.055, read in loops 1-2 only (seed 1; run `t50_sink512_engram_reads2`) | 39.9 | 48.5 | 39.7 | 31.6 | 13.9 | 30.1 | 0.424 | 0.832 | 27.2 | 3.3 | 52.3 | 8.4 | 16.0 | 55.4 | 76.1 | 34.6 | 0.7237 |
| Engram 9.8%, rate 0.055 (seed 1; run `t50_sink512_engram_share98`) | 30.9 | 39.2 | 30.7 | 22.6 | 10.5 | 31.0 | 0.423 | 0.767 | 34.8 | 2.1 | 61.8 | 11.4 | 16.3 | 52.5 | 75.5 | 29.6 | 0.7262 |
| Engram 9.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share98_lr10`) | 45.6 | 56.4 | 45.7 | 34.8 | 14.8 | 25.8 | 0.406 | 0.862 | 23.6 | 1.9 | 58.6 | 3.4 | 15.6 | 50.3 | 65.1 | 35.5 | 0.7226 |
| Engram 9.5%, rate 0.055, 2 key/value sets (seed 1; run `t50_sink512_engram_kv2`) | 32.6 | 39.9 | 32.5 | 25.4 | 11.1 | 25.8 | 0.389 | 0.791 | 33.1 | 1.7 | 60.6 | 8.6 | 19.6 | 65.0 | 77.7 | 52.4 | 0.7254 |
| Engram 9.8%, rate 0.08 (seed 1; run `t50_sink512_engram_share98_lr08`) | 43.2 | 53.4 | 42.9 | 33.4 | 13.8 | 29.0 | 0.415 | 0.845 | 28.3 | 2.1 | 59.5 | 5.2 | 14.4 | 62.6 | 80.1 | 45.3 | 0.7245 |
| Engram 6.9%, rate 0.08 (seed 1; run `t50_sink512_engram_lr08`) | 25.1 | 32.6 | 24.6 | 18.3 | 8.9 | 28.1 | 0.410 | 0.726 | 34.7 | 1.5 | 56.3 | 17.4 | 20.1 | 54.7 | 64.9 | 44.5 | 0.7251 |
| Engram 11.8%, rate 0.11 (seed 1; run `t50_sink512_engram_share118_lr10`) | 38.5 | 45.6 | 38.6 | 31.4 | 13.6 | 28.9 | 0.414 | 0.840 | 8.9 | 4.6 | 48.8 | 2.9 | 11.9 | 63.1 | 73.3 | 52.9 | 0.7227 |
| Engram 9.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share98_lr095`) | 33.2 | 41.0 | 32.6 | 25.9 | 11.6 | 28.1 | 0.416 | 0.803 | 28.6 | 3.1 | 60.1 | 20.8 | 18.9 | 47.5 | 59.3 | 35.6 | 0.7218 |
| Engram 11.8%, rate 0.095 (seed 1; run `t50_sink512_engram_share118_lr095`) | 37.7 | 46.8 | 37.9 | 28.4 | 11.9 | 31.5 | 0.432 | 0.829 | 34.0 | 1.4 | 58.9 | 1.7 | 12.4 | 61.0 | 80.6 | 41.4 | 0.7221 |
| Engram 13.7%, rate 0.11 (seed 1; run `t50_sink512_engram_share137_lr10`) | 41.7 | 49.9 | 41.9 | 33.4 | 13.5 | 29.2 | 0.420 | 0.872 | 15.4 | 2.5 | 56.3 | 2.0 | 12.6 | 53.8 | 76.5 | 31.1 | 0.7238 |
| Engram 11.8%, rate 0.11 (seed 2; run `t50_sink512_engram_share118_lr10_s2`) | 36.4 | 45.5 | 35.5 | 28.3 | 12.6 | 29.0 | 0.415 | 0.835 | 22.6 | 3.3 | 54.6 | 21.4 | 20.3 | 47.3 | 68.7 | 25.8 | 0.7232 |
| Engram 9.8%, rate 0.11 (seed 2; run `t50_sink512_engram_share98_lr10_s2`) | 25.2 | 31.5 | 24.6 | 19.6 | 10.1 | 27.2 | 0.397 | 0.737 | 38.3 | 3.1 | 63.1 | 24.6 | 23.4 | 57.1 | 71.8 | 42.5 | 0.7240 |
| Engram 9.8%, rate 0.011 + weight decay (seed 1; run `t50_sink512_engram_share98_lr1wd`) | 23.7 | 28.4 | 23.9 | 18.9 | 9.5 | 29.6 | 0.423 | 0.745 | 34.6 | 1.4 | 62.4 | 4.8 | 13.0 | 53.1 | 73.0 | 33.2 | 0.7235 |
| Engram 9.8%, rate 0.011 + weight decay (seed 2; run `t50_sink512_engram_share98_lr1wd_s2`) | 32.7 | 41.3 | 32.2 | 24.6 | 10.8 | 26.2 | 0.402 | 0.813 | 23.6 | 4.0 | 55.9 | 8.6 | 14.4 | 55.4 | 67.8 | 43.0 | 0.7238 |
| Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 1; run `t50_sink512_engram_share98_loopmatched`) | 31.2 | 39.4 | 31.0 | 23.2 | 10.0 | 28.2 | 0.410 | 0.778 | 30.9 | 2.4 | 64.6 | 16.3 | 17.6 | 56.3 | 74.9 | 37.6 | 0.7236 |
| 512 + sink, no Engram (seed 1; run `t50_sink512_noengram`) | 19.4 | 21.7 | 19.8 | 16.6 | 10.0 | 36.9 | 0.454 | 0.697 | 38.6 | 2.2 | 63.4 | 15.6 | 16.6 | 40.7 | 63.2 | 18.1 | 0.7250 |
| 512 + sink, no Engram (seed 2; run `t50_sink512_noengram_s2`) | 34.7 | 40.0 | 36.1 | 28.1 | 13.1 | 33.4 | 0.442 | 0.823 | 26.5 | 3.4 | 57.3 | 16.1 | 10.9 | 41.7 | 56.9 | 26.5 | 0.7261 |
| Engram 9.8%, rate 0.11, dense (no experts) (seed 1; run `t50_sink512_engram_share98_lr10_dense`) | 41.9 | 50.5 | 42.6 | 32.5 | 14.0 | 30.5 | 0.429 | 0.852 | 23.6 | 2.6 | 60.8 | 3.3 | 10.8 | 59.1 | 81.1 | 37.2 | 0.7166 |
| Engram 9.8%, rate 0.11, + notes in the training text (seed 1; run `t50_sink512_engram_share98_lr10_notes`) | 29.1 | 36.6 | 29.2 | 21.6 | 10.8 | 24.0 | 0.383 | 0.788 | 49.3 | 1.4 | 80.0 | 25.5 | 53.6 | 46.8 | 66.4 | 27.2 | 0.7258 |
| Engram 9.5%, rate 0.055, 2 key/value sets (seed 2; run `t50_sink512_engram_kv2_s2`) | 33.7 | 41.7 | 33.5 | 25.8 | 11.5 | 27.4 | 0.407 | 0.819 | 31.8 | 3.3 | 51.2 | 8.0 | 19.6 | 56.5 | 73.0 | 40.0 | 0.7253 |
| Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop) (seed 2; run `t50_sink512_engram_share98_loopmatched_s2`) | 39.4 | 47.4 | 40.1 | 30.6 | 13.4 | 32.9 | 0.440 | 0.843 | 27.9 | 2.5 | 65.3 | 14.5 | 18.6 | 40.9 | 61.0 | 20.7 | 0.7223 |
