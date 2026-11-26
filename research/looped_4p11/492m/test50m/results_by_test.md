### Test 1: local layers (each model trained twice)

| Score | Whole text, try 1 | Whole text, try 2 | Look back 256, try 1 | Look back 256, try 2 | Look back 512, try 1 | Look back 512, try 2 |
|---|---|---|---|---|---|---|
| Text score (loss per letter) | 0.7305 | 0.7299 | 0.7267 | 0.7265 | 0.7271 | 0.7283 |
| Final held-out loss | 2.4431 | 2.4411 | 2.4304 | 2.4297 | 2.4319 | 2.4360 |
| Near loss (first 256 pieces) | 2.5481 | 2.5481 | 2.5379 | 2.5339 | 2.5356 | 2.5400 |
| Far loss (pieces 256-1,023) | 2.4074 | 2.4050 | 2.3942 | 2.3944 | 2.3967 | 2.4008 |
| Reading quiz 100 back, % right | 72.3 | 73.3 | 75.3 | 75.0 | 82.7 | 75.7 |
| Reading quiz 100 back, log-chance of the right name | -1.204 | -1.072 | -0.995 | -0.981 | -0.766 | -1.019 |
| Reading quiz 400 back, % right | 20.0 | 23.3 | 28.3 | 29.7 | 31.7 | 31.3 |
| Reading quiz 400 back, log-chance of the right name | -2.645 | -2.623 | -2.395 | -2.510 | -2.292 | -2.351 |
| Reading quiz 900 back, % right | 4.3 | 5.3 | 5.0 | 5.0 | 8.7 | 6.3 |
| Reading quiz 900 back, log-chance of the right name | -3.509 | -3.562 | -3.639 | -3.811 | -3.321 | -3.676 |
| Facts seen 1.7 times: name -> value, new wording | 6.6 | 6.7 | 6.9 | 6.6 | 6.3 | 5.9 |
| Facts seen 1.7 times: name -> value, training wording | 6.2 | 6.3 | 5.2 | 5.9 | 5.6 | 6.3 |
| Facts seen 1.7 times: book -> author, new wording, trained name-first | 0.0 | 0.0 | 0.0 | 2.0 | 1.3 | 0.0 |
| Facts seen 1.7 times: book -> author, new wording, trained value-first | 0.7 | 2.7 | 1.3 | 4.0 | 1.3 | 0.0 |
| Facts seen 1.7 times: book -> author, new wording, trained both orders | 0.0 | 0.7 | 0.0 | 2.0 | 0.7 | 0.7 |
| Facts seen 1.7 times: book -> author, training wording, trained name-first | 0.0 | 6.0 | 0.0 | 2.0 | 0.7 | 4.0 |
| Facts seen 1.7 times: book -> author, training wording, trained value-first | 0.0 | 2.7 | 0.0 | 0.7 | 0.0 | 4.7 |
| Facts seen 1.7 times: book -> author, training wording, trained both orders | 0.7 | 7.3 | 1.3 | 0.0 | 3.3 | 8.0 |
| Facts seen 3.3 times: name -> value, new wording | 8.4 | 7.8 | 8.6 | 6.3 | 8.4 | 7.5 |
| Facts seen 3.3 times: name -> value, training wording | 6.4 | 5.8 | 5.1 | 5.6 | 5.8 | 5.8 |
| Facts seen 3.3 times: book -> author, new wording, trained name-first | 0.0 | 2.0 | 3.3 | 3.3 | 1.3 | 0.7 |
| Facts seen 3.3 times: book -> author, new wording, trained value-first | 2.7 | 0.7 | 0.0 | 0.7 | 2.0 | 2.0 |
| Facts seen 3.3 times: book -> author, new wording, trained both orders | 0.0 | 1.3 | 1.3 | 2.0 | 1.3 | 0.0 |
| Facts seen 3.3 times: book -> author, training wording, trained name-first | 0.0 | 4.7 | 2.7 | 0.7 | 2.0 | 6.7 |
| Facts seen 3.3 times: book -> author, training wording, trained value-first | 0.0 | 8.0 | 0.0 | 0.0 | 2.7 | 6.7 |
| Facts seen 3.3 times: book -> author, training wording, trained both orders | 0.0 | 4.0 | 0.7 | 0.0 | 0.7 | 4.0 |
| Facts seen 6.7 times: name -> value, new wording | 11.1 | 9.3 | 13.5 | 7.2 | 11.1 | 9.2 |
| Facts seen 6.7 times: name -> value, training wording | 6.1 | 6.2 | 5.5 | 6.3 | 6.2 | 5.8 |
| Facts seen 6.7 times: book -> author, new wording, trained name-first | 0.7 | 3.3 | 2.7 | 4.7 | 2.0 | 2.0 |
| Facts seen 6.7 times: book -> author, new wording, trained value-first | 0.7 | 1.3 | 1.3 | 2.0 | 2.7 | 0.7 |
| Facts seen 6.7 times: book -> author, new wording, trained both orders | 0.7 | 3.3 | 2.0 | 5.3 | 2.0 | 1.3 |
| Facts seen 6.7 times: book -> author, training wording, trained name-first | 0.7 | 6.7 | 0.7 | 0.7 | 0.0 | 6.0 |
| Facts seen 6.7 times: book -> author, training wording, trained value-first | 1.3 | 6.0 | 3.3 | 1.3 | 2.0 | 4.0 |
| Facts seen 6.7 times: book -> author, training wording, trained both orders | 0.0 | 8.0 | 4.7 | 1.3 | 5.3 | 8.0 |
| Facts seen 27 times: name -> value, new wording | 27.8 | 28.9 | 27.2 | 9.8 | 23.3 | 18.7 |
| Facts seen 27 times: name -> value, training wording | 8.2 | 6.4 | 6.1 | 10.4 | 7.2 | 7.1 |
| Facts seen 27 times: book -> author, new wording, trained name-first | 6.0 | 3.3 | 10.0 | 6.0 | 8.0 | 7.3 |
| Facts seen 27 times: book -> author, new wording, trained value-first | 2.7 | 6.0 | 2.7 | 5.3 | 2.7 | 3.3 |
| Facts seen 27 times: book -> author, new wording, trained both orders | 12.7 | 5.3 | 10.7 | 6.7 | 7.3 | 6.7 |
| Facts seen 27 times: book -> author, training wording, trained name-first | 0.0 | 2.7 | 3.3 | 2.7 | 4.7 | 5.3 |
| Facts seen 27 times: book -> author, training wording, trained value-first | 6.0 | 2.7 | 8.0 | 4.7 | 6.0 | 5.3 |
| Facts seen 27 times: book -> author, training wording, trained both orders | 12.0 | 6.7 | 7.3 | 6.0 | 8.7 | 8.0 |
| Facts seen 50 times: name -> value, new wording | 34.8 | 36.2 | 31.5 | 12.9 | 27.7 | 24.6 |
| Facts seen 50 times: name -> value, training wording | 8.8 | 7.2 | 7.5 | 13.4 | 8.9 | 8.5 |
| Facts seen 50 times: book -> author, new wording, trained name-first | 6.0 | 14.0 | 11.3 | 5.3 | 14.0 | 4.7 |
| Facts seen 50 times: book -> author, new wording, trained value-first | 8.7 | 7.3 | 6.7 | 12.0 | 8.7 | 15.3 |
| Facts seen 50 times: book -> author, new wording, trained both orders | 16.7 | 9.3 | 12.0 | 10.7 | 15.3 | 15.3 |
| Facts seen 50 times: book -> author, training wording, trained name-first | 4.0 | 8.0 | 5.3 | 6.7 | 8.0 | 9.3 |
| Facts seen 50 times: book -> author, training wording, trained value-first | 12.7 | 6.0 | 16.7 | 8.7 | 6.0 | 7.3 |
| Facts seen 50 times: book -> author, training wording, trained both orders | 9.3 | 10.7 | 12.0 | 13.3 | 16.7 | 7.3 |
| Facts seen 166 times: name -> value, new wording | 41.9 | 47.8 | 38.9 | 19.1 | 35.4 | 30.1 |
| Facts seen 166 times: name -> value, training wording | 11.5 | 7.8 | 8.9 | 18.9 | 10.9 | 9.3 |
| Facts seen 166 times: book -> author, new wording, trained name-first | 18.0 | 15.3 | 12.0 | 12.7 | 21.3 | 11.3 |
| Facts seen 166 times: book -> author, new wording, trained value-first | 20.0 | 6.7 | 6.7 | 15.3 | 8.7 | 26.0 |
| Facts seen 166 times: book -> author, new wording, trained both orders | 29.3 | 25.3 | 21.3 | 22.7 | 22.7 | 29.3 |
| Facts seen 166 times: book -> author, training wording, trained name-first | 9.3 | 6.7 | 9.3 | 14.7 | 12.7 | 6.7 |
| Facts seen 166 times: book -> author, training wording, trained value-first | 31.3 | 6.7 | 23.3 | 27.3 | 18.0 | 5.3 |
| Facts seen 166 times: book -> author, training wording, trained both orders | 26.0 | 7.3 | 20.0 | 35.3 | 24.0 | 7.3 |
| Never-seen facts: name -> value, % right (chance 6.25) | 6.0 | 5.4 | 5.1 | 5.0 | 5.0 | 6.0 |
| Confidence on facts seen 50x+ | 0.567 | 0.540 | 0.536 | 0.493 | 0.561 | 0.573 |
| Confidence on never-seen facts | 0.465 | 0.442 | 0.453 | 0.479 | 0.499 | 0.532 |
| Learned vs never-seen (0.5 = can't tell) | 0.609 | 0.625 | 0.586 | 0.517 | 0.576 | 0.548 |
| Training time (s) | 2301 | 2046 | 2347 | 2070 | 2323 | 2134 |
| Start to finish (s) | 2516 | 2404 | 2767 | 2396 | 2445 | 2436 |
| Word pieces per second | 113907 | 128118 | 111704 | 126611 | 112828 | 122821 |
| Peak GPU memory (GB) | 6.82 | 6.39 | 3.94 | 4.1 | 3.94 | 4.11 |
| Hottest GPU (C) | 86 | 88 | 88 | 87 | 87 | 87 |

### Test 2: the sink (trained once; against look back 256, try 1)

| Score | Look back 256, try 1 | Look back 256 + sink, try 1 | Change |
|---|---|---|---|
| Text score (loss per letter) | 0.7267 | 0.7246 | -0.0021 |
| Final held-out loss | 2.4304 | 2.4235 | -0.0069 |
| Near loss (first 256 pieces) | 2.5379 | 2.5255 | -0.0124 |
| Far loss (pieces 256-1,023) | 2.3942 | 2.3891 | -0.0051 |
| Reading quiz 100 back, % right | 75.3 | 87.3 | +12.0 |
| Reading quiz 100 back, log-chance of the right name | -0.995 | -0.691 | +0.304 |
| Reading quiz 400 back, % right | 28.3 | 42.0 | +13.7 |
| Reading quiz 400 back, log-chance of the right name | -2.395 | -2.136 | +0.259 |
| Reading quiz 900 back, % right | 5.0 | 6.3 | +1.3 |
| Reading quiz 900 back, log-chance of the right name | -3.639 | -3.409 | +0.230 |
| Facts seen 1.7 times: name -> value, new wording | 6.9 | 6.5 | -0.4 |
| Facts seen 1.7 times: name -> value, training wording | 5.2 | 5.2 | +0.0 |
| Facts seen 1.7 times: book -> author, new wording, trained name-first | 0.0 | 0.0 | +0.0 |
| Facts seen 1.7 times: book -> author, new wording, trained value-first | 1.3 | 0.7 | -0.6 |
| Facts seen 1.7 times: book -> author, new wording, trained both orders | 0.0 | 0.7 | +0.7 |
| Facts seen 1.7 times: book -> author, training wording, trained name-first | 0.0 | 5.3 | +5.3 |
| Facts seen 1.7 times: book -> author, training wording, trained value-first | 0.0 | 4.7 | +4.7 |
| Facts seen 1.7 times: book -> author, training wording, trained both orders | 1.3 | 6.0 | +4.7 |
| Facts seen 3.3 times: name -> value, new wording | 8.6 | 8.9 | +0.3 |
| Facts seen 3.3 times: name -> value, training wording | 5.1 | 5.0 | -0.1 |
| Facts seen 3.3 times: book -> author, new wording, trained name-first | 3.3 | 2.7 | -0.6 |
| Facts seen 3.3 times: book -> author, new wording, trained value-first | 0.0 | 0.0 | +0.0 |
| Facts seen 3.3 times: book -> author, new wording, trained both orders | 1.3 | 0.0 | -1.3 |
| Facts seen 3.3 times: book -> author, training wording, trained name-first | 2.7 | 3.3 | +0.6 |
| Facts seen 3.3 times: book -> author, training wording, trained value-first | 0.0 | 2.7 | +2.7 |
| Facts seen 3.3 times: book -> author, training wording, trained both orders | 0.7 | 4.0 | +3.3 |
| Facts seen 6.7 times: name -> value, new wording | 13.5 | 12.9 | -0.6 |
| Facts seen 6.7 times: name -> value, training wording | 5.5 | 6.1 | +0.6 |
| Facts seen 6.7 times: book -> author, new wording, trained name-first | 2.7 | 2.0 | -0.7 |
| Facts seen 6.7 times: book -> author, new wording, trained value-first | 1.3 | 0.0 | -1.3 |
| Facts seen 6.7 times: book -> author, new wording, trained both orders | 2.0 | 0.7 | -1.3 |
| Facts seen 6.7 times: book -> author, training wording, trained name-first | 0.7 | 3.3 | +2.6 |
| Facts seen 6.7 times: book -> author, training wording, trained value-first | 3.3 | 2.0 | -1.3 |
| Facts seen 6.7 times: book -> author, training wording, trained both orders | 4.7 | 3.3 | -1.4 |
| Facts seen 27 times: name -> value, new wording | 27.2 | 28.9 | +1.7 |
| Facts seen 27 times: name -> value, training wording | 6.1 | 7.4 | +1.3 |
| Facts seen 27 times: book -> author, new wording, trained name-first | 10.0 | 4.0 | -6.0 |
| Facts seen 27 times: book -> author, new wording, trained value-first | 2.7 | 2.0 | -0.7 |
| Facts seen 27 times: book -> author, new wording, trained both orders | 10.7 | 8.7 | -2.0 |
| Facts seen 27 times: book -> author, training wording, trained name-first | 3.3 | 9.3 | +6.0 |
| Facts seen 27 times: book -> author, training wording, trained value-first | 8.0 | 6.0 | -2.0 |
| Facts seen 27 times: book -> author, training wording, trained both orders | 7.3 | 8.0 | +0.7 |
| Facts seen 50 times: name -> value, new wording | 31.5 | 36.2 | +4.7 |
| Facts seen 50 times: name -> value, training wording | 7.5 | 7.6 | +0.1 |
| Facts seen 50 times: book -> author, new wording, trained name-first | 11.3 | 8.7 | -2.6 |
| Facts seen 50 times: book -> author, new wording, trained value-first | 6.7 | 8.7 | +2.0 |
| Facts seen 50 times: book -> author, new wording, trained both orders | 12.0 | 14.7 | +2.7 |
| Facts seen 50 times: book -> author, training wording, trained name-first | 5.3 | 8.7 | +3.4 |
| Facts seen 50 times: book -> author, training wording, trained value-first | 16.7 | 6.7 | -10.0 |
| Facts seen 50 times: book -> author, training wording, trained both orders | 12.0 | 10.0 | -2.0 |
| Facts seen 166 times: name -> value, new wording | 38.9 | 45.5 | +6.6 |
| Facts seen 166 times: name -> value, training wording | 8.9 | 8.7 | -0.2 |
| Facts seen 166 times: book -> author, new wording, trained name-first | 12.0 | 24.7 | +12.7 |
| Facts seen 166 times: book -> author, new wording, trained value-first | 6.7 | 11.3 | +4.6 |
| Facts seen 166 times: book -> author, new wording, trained both orders | 21.3 | 36.7 | +15.4 |
| Facts seen 166 times: book -> author, training wording, trained name-first | 9.3 | 9.3 | +0.0 |
| Facts seen 166 times: book -> author, training wording, trained value-first | 23.3 | 10.7 | -12.6 |
| Facts seen 166 times: book -> author, training wording, trained both orders | 20.0 | 16.7 | -3.3 |
| Never-seen facts: name -> value, % right (chance 6.25) | 5.1 | 4.8 | -0.3 |
| Confidence on facts seen 50x+ | 0.536 | 0.576 | +0.040 |
| Confidence on never-seen facts | 0.453 | 0.455 | +0.002 |
| Learned vs never-seen (0.5 = can't tell) | 0.586 | 0.638 | +0.052 |
| Training time (s) | 2347 | 2074 | -273 |
| Start to finish (s) | 2767 | 2416 | -351 |
| Word pieces per second | 111704 | 126370 | +14666 |
| Peak GPU memory (GB) | 3.94 | 4.11 | +0.17 |
| Hottest GPU (C) | 88 | 86 | -2 |

### Test 3: Engram once (trained once; against whole text, try 2)

| Score | Whole text, try 2 | Whole text + Engram, try 2 | Change |
|---|---|---|---|
| Text score (loss per letter) | 0.7299 | 0.7184 | -0.0115 |
| Final held-out loss | 2.4411 | 2.4027 | -0.0384 |
| Near loss (first 256 pieces) | 2.5481 | not scored | not scored |
| Far loss (pieces 256-1,023) | 2.4050 | not scored | not scored |
| Reading quiz 100 back, % right | 73.3 | not scored | not scored |
| Reading quiz 100 back, log-chance of the right name | -1.072 | not scored | not scored |
| Reading quiz 400 back, % right | 23.3 | not scored | not scored |
| Reading quiz 400 back, log-chance of the right name | -2.623 | not scored | not scored |
| Reading quiz 900 back, % right | 5.3 | not scored | not scored |
| Reading quiz 900 back, log-chance of the right name | -3.562 | not scored | not scored |
| Facts seen 1.7 times: name -> value, new wording | 6.7 | 5.7 | -1.0 |
| Facts seen 1.7 times: name -> value, training wording | 6.3 | 5.9 | -0.4 |
| Facts seen 1.7 times: book -> author, new wording, trained name-first | 0.0 | 0.0 | +0.0 |
| Facts seen 1.7 times: book -> author, new wording, trained value-first | 2.7 | 0.0 | -2.7 |
| Facts seen 1.7 times: book -> author, new wording, trained both orders | 0.7 | 0.0 | -0.7 |
| Facts seen 1.7 times: book -> author, training wording, trained name-first | 6.0 | 0.0 | -6.0 |
| Facts seen 1.7 times: book -> author, training wording, trained value-first | 2.7 | 0.0 | -2.7 |
| Facts seen 1.7 times: book -> author, training wording, trained both orders | 7.3 | 0.0 | -7.3 |
| Facts seen 3.3 times: name -> value, new wording | 7.8 | 5.6 | -2.2 |
| Facts seen 3.3 times: name -> value, training wording | 5.8 | 5.4 | -0.4 |
| Facts seen 3.3 times: book -> author, new wording, trained name-first | 2.0 | 0.0 | -2.0 |
| Facts seen 3.3 times: book -> author, new wording, trained value-first | 0.7 | 0.0 | -0.7 |
| Facts seen 3.3 times: book -> author, new wording, trained both orders | 1.3 | 0.0 | -1.3 |
| Facts seen 3.3 times: book -> author, training wording, trained name-first | 4.7 | 0.0 | -4.7 |
| Facts seen 3.3 times: book -> author, training wording, trained value-first | 8.0 | 0.0 | -8.0 |
| Facts seen 3.3 times: book -> author, training wording, trained both orders | 4.0 | 0.0 | -4.0 |
| Facts seen 6.7 times: name -> value, new wording | 9.3 | 6.1 | -3.2 |
| Facts seen 6.7 times: name -> value, training wording | 6.2 | 7.5 | +1.3 |
| Facts seen 6.7 times: book -> author, new wording, trained name-first | 3.3 | 0.0 | -3.3 |
| Facts seen 6.7 times: book -> author, new wording, trained value-first | 1.3 | 0.7 | -0.6 |
| Facts seen 6.7 times: book -> author, new wording, trained both orders | 3.3 | 0.7 | -2.6 |
| Facts seen 6.7 times: book -> author, training wording, trained name-first | 6.7 | 0.0 | -6.7 |
| Facts seen 6.7 times: book -> author, training wording, trained value-first | 6.0 | 0.0 | -6.0 |
| Facts seen 6.7 times: book -> author, training wording, trained both orders | 8.0 | 0.0 | -8.0 |
| Facts seen 27 times: name -> value, new wording | 28.9 | 10.7 | -18.2 |
| Facts seen 27 times: name -> value, training wording | 6.4 | 19.4 | +13.0 |
| Facts seen 27 times: book -> author, new wording, trained name-first | 3.3 | 4.7 | +1.4 |
| Facts seen 27 times: book -> author, new wording, trained value-first | 6.0 | 4.7 | -1.3 |
| Facts seen 27 times: book -> author, new wording, trained both orders | 5.3 | 6.0 | +0.7 |
| Facts seen 27 times: book -> author, training wording, trained name-first | 2.7 | 4.7 | +2.0 |
| Facts seen 27 times: book -> author, training wording, trained value-first | 2.7 | 4.7 | +2.0 |
| Facts seen 27 times: book -> author, training wording, trained both orders | 6.7 | 4.0 | -2.7 |
| Facts seen 50 times: name -> value, new wording | 36.2 | 15.7 | -20.5 |
| Facts seen 50 times: name -> value, training wording | 7.2 | 31.9 | +24.7 |
| Facts seen 50 times: book -> author, new wording, trained name-first | 14.0 | 8.0 | -6.0 |
| Facts seen 50 times: book -> author, new wording, trained value-first | 7.3 | 6.7 | -0.6 |
| Facts seen 50 times: book -> author, new wording, trained both orders | 9.3 | 10.0 | +0.7 |
| Facts seen 50 times: book -> author, training wording, trained name-first | 8.0 | 4.0 | -4.0 |
| Facts seen 50 times: book -> author, training wording, trained value-first | 6.0 | 16.0 | +10.0 |
| Facts seen 50 times: book -> author, training wording, trained both orders | 10.7 | 12.0 | +1.3 |
| Facts seen 166 times: name -> value, new wording | 47.8 | 26.2 | -21.6 |
| Facts seen 166 times: name -> value, training wording | 7.8 | 53.1 | +45.3 |
| Facts seen 166 times: book -> author, new wording, trained name-first | 15.3 | 14.7 | -0.6 |
| Facts seen 166 times: book -> author, new wording, trained value-first | 6.7 | 21.3 | +14.6 |
| Facts seen 166 times: book -> author, new wording, trained both orders | 25.3 | 32.0 | +6.7 |
| Facts seen 166 times: book -> author, training wording, trained name-first | 6.7 | 6.0 | -0.7 |
| Facts seen 166 times: book -> author, training wording, trained value-first | 6.7 | 48.0 | +41.3 |
| Facts seen 166 times: book -> author, training wording, trained both orders | 7.3 | 46.7 | +39.4 |
| Never-seen facts: name -> value, % right (chance 6.25) | 5.4 | 4.8 | -0.6 |
| Confidence on facts seen 50x+ | 0.540 | 0.421 | -0.119 |
| Confidence on never-seen facts | 0.442 | 0.378 | -0.064 |
| Learned vs never-seen (0.5 = can't tell) | 0.625 | 0.570 | -0.055 |
| Training time (s) | 2046 | 2100 | +54 |
| Start to finish (s) | 2404 | 2515 | +111 |
| Word pieces per second | 128118 | 124827 | -3291 |
| Peak GPU memory (GB) | 6.39 | 6.97 | +0.58 |
| Hottest GPU (C) | 88 | 86 | -2 |
