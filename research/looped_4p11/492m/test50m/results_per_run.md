### Run 1: Whole text, try 1 (old code, seed 1)

| Score | Result |
|---|---|
| Text score, loss per letter (lower is better) | 0.7305 |
| Near / far loss (lower is better) | 2.5481 / 2.4074 |
| Reading quiz 100 / 400 / 900 back, % right | 72.3 / 20.0 / 4.3 |
| Reading quiz 100 / 400 / 900 back, log-chance (closer to 0 is better) | -1.204 / -2.645 / -3.509 |
| Never-seen facts, % right (chance 6.25) | 6.0 |
| Confidence: learned facts / never-seen facts | 0.567 / 0.465 |
| Learned vs never-seen (0.5 = can't tell) | 0.609 |
| Training time / start to finish | 2,301 s / 2,516 s |
| Word pieces per second / peak memory / hottest | 113,907 / 6.82 GB / 86 C |

Facts quiz, % right (chance 6.25):

| Times seen | Name -> value, new wording | Name -> value, training wording | Book -> author, new wording: name-first / value-first / both | Book -> author, training wording: name-first / value-first / both |
|---|---|---|---|---|
| 1.7 | 6.6 | 6.2 | 0.0 / 0.7 / 0.0 | 0.0 / 0.0 / 0.7 |
| 3.3 | 8.4 | 6.4 | 0.0 / 2.7 / 0.0 | 0.0 / 0.0 / 0.0 |
| 6.7 | 11.1 | 6.1 | 0.7 / 0.7 / 0.7 | 0.7 / 1.3 / 0.0 |
| 27 | 27.8 | 8.2 | 6.0 / 2.7 / 12.7 | 0.0 / 6.0 / 12.0 |
| 50 | 34.8 | 8.8 | 6.0 / 8.7 / 16.7 | 4.0 / 12.7 / 9.3 |
| 166 | 41.9 | 11.5 | 18.0 / 20.0 / 29.3 | 9.3 / 31.3 / 26.0 |

### Run 2: Whole text, try 2 (new code, seed 2)

| Score | Result |
|---|---|
| Text score, loss per letter (lower is better) | 0.7299 |
| Near / far loss (lower is better) | 2.5481 / 2.4050 |
| Reading quiz 100 / 400 / 900 back, % right | 73.3 / 23.3 / 5.3 |
| Reading quiz 100 / 400 / 900 back, log-chance (closer to 0 is better) | -1.072 / -2.623 / -3.562 |
| Never-seen facts, % right (chance 6.25) | 5.4 |
| Confidence: learned facts / never-seen facts | 0.540 / 0.442 |
| Learned vs never-seen (0.5 = can't tell) | 0.625 |
| Training time / start to finish | 2,046 s / 2,404 s |
| Word pieces per second / peak memory / hottest | 128,118 / 6.39 GB / 88 C |

Facts quiz, % right (chance 6.25):

| Times seen | Name -> value, new wording | Name -> value, training wording | Book -> author, new wording: name-first / value-first / both | Book -> author, training wording: name-first / value-first / both |
|---|---|---|---|---|
| 1.7 | 6.7 | 6.3 | 0.0 / 2.7 / 0.7 | 6.0 / 2.7 / 7.3 |
| 3.3 | 7.8 | 5.8 | 2.0 / 0.7 / 1.3 | 4.7 / 8.0 / 4.0 |
| 6.7 | 9.3 | 6.2 | 3.3 / 1.3 / 3.3 | 6.7 / 6.0 / 8.0 |
| 27 | 28.9 | 6.4 | 3.3 / 6.0 / 5.3 | 2.7 / 2.7 / 6.7 |
| 50 | 36.2 | 7.2 | 14.0 / 7.3 / 9.3 | 8.0 / 6.0 / 10.7 |
| 166 | 47.8 | 7.8 | 15.3 / 6.7 / 25.3 | 6.7 / 6.7 / 7.3 |

### Run 3: Look back 256, try 1 (old code, seed 1)

| Score | Result |
|---|---|
| Text score, loss per letter (lower is better) | 0.7267 |
| Near / far loss (lower is better) | 2.5379 / 2.3942 |
| Reading quiz 100 / 400 / 900 back, % right | 75.3 / 28.3 / 5.0 |
| Reading quiz 100 / 400 / 900 back, log-chance (closer to 0 is better) | -0.995 / -2.395 / -3.639 |
| Never-seen facts, % right (chance 6.25) | 5.1 |
| Confidence: learned facts / never-seen facts | 0.536 / 0.453 |
| Learned vs never-seen (0.5 = can't tell) | 0.586 |
| Training time / start to finish | 2,347 s / 2,767 s |
| Word pieces per second / peak memory / hottest | 111,704 / 3.94 GB / 88 C |

Facts quiz, % right (chance 6.25):

| Times seen | Name -> value, new wording | Name -> value, training wording | Book -> author, new wording: name-first / value-first / both | Book -> author, training wording: name-first / value-first / both |
|---|---|---|---|---|
| 1.7 | 6.9 | 5.2 | 0.0 / 1.3 / 0.0 | 0.0 / 0.0 / 1.3 |
| 3.3 | 8.6 | 5.1 | 3.3 / 0.0 / 1.3 | 2.7 / 0.0 / 0.7 |
| 6.7 | 13.5 | 5.5 | 2.7 / 1.3 / 2.0 | 0.7 / 3.3 / 4.7 |
| 27 | 27.2 | 6.1 | 10.0 / 2.7 / 10.7 | 3.3 / 8.0 / 7.3 |
| 50 | 31.5 | 7.5 | 11.3 / 6.7 / 12.0 | 5.3 / 16.7 / 12.0 |
| 166 | 38.9 | 8.9 | 12.0 / 6.7 / 21.3 | 9.3 / 23.3 / 20.0 |

### Run 4: Look back 256, try 2 (new code, seed 2)

| Score | Result |
|---|---|
| Text score, loss per letter (lower is better) | 0.7265 |
| Near / far loss (lower is better) | 2.5339 / 2.3944 |
| Reading quiz 100 / 400 / 900 back, % right | 75.0 / 29.7 / 5.0 |
| Reading quiz 100 / 400 / 900 back, log-chance (closer to 0 is better) | -0.981 / -2.510 / -3.811 |
| Never-seen facts, % right (chance 6.25) | 5.0 |
| Confidence: learned facts / never-seen facts | 0.493 / 0.479 |
| Learned vs never-seen (0.5 = can't tell) | 0.517 |
| Training time / start to finish | 2,070 s / 2,396 s |
| Word pieces per second / peak memory / hottest | 126,611 / 4.1 GB / 87 C |

Facts quiz, % right (chance 6.25):

| Times seen | Name -> value, new wording | Name -> value, training wording | Book -> author, new wording: name-first / value-first / both | Book -> author, training wording: name-first / value-first / both |
|---|---|---|---|---|
| 1.7 | 6.6 | 5.9 | 2.0 / 4.0 / 2.0 | 2.0 / 0.7 / 0.0 |
| 3.3 | 6.3 | 5.6 | 3.3 / 0.7 / 2.0 | 0.7 / 0.0 / 0.0 |
| 6.7 | 7.2 | 6.3 | 4.7 / 2.0 / 5.3 | 0.7 / 1.3 / 1.3 |
| 27 | 9.8 | 10.4 | 6.0 / 5.3 / 6.7 | 2.7 / 4.7 / 6.0 |
| 50 | 12.9 | 13.4 | 5.3 / 12.0 / 10.7 | 6.7 / 8.7 / 13.3 |
| 166 | 19.1 | 18.9 | 12.7 / 15.3 / 22.7 | 14.7 / 27.3 / 35.3 |

### Run 5: Look back 512, try 1 (old code, seed 1)

| Score | Result |
|---|---|
| Text score, loss per letter (lower is better) | 0.7271 |
| Near / far loss (lower is better) | 2.5356 / 2.3967 |
| Reading quiz 100 / 400 / 900 back, % right | 82.7 / 31.7 / 8.7 |
| Reading quiz 100 / 400 / 900 back, log-chance (closer to 0 is better) | -0.766 / -2.292 / -3.321 |
| Never-seen facts, % right (chance 6.25) | 5.0 |
| Confidence: learned facts / never-seen facts | 0.561 / 0.499 |
| Learned vs never-seen (0.5 = can't tell) | 0.576 |
| Training time / start to finish | 2,323 s / 2,445 s |
| Word pieces per second / peak memory / hottest | 112,828 / 3.94 GB / 87 C |

Facts quiz, % right (chance 6.25):

| Times seen | Name -> value, new wording | Name -> value, training wording | Book -> author, new wording: name-first / value-first / both | Book -> author, training wording: name-first / value-first / both |
|---|---|---|---|---|
| 1.7 | 6.3 | 5.6 | 1.3 / 1.3 / 0.7 | 0.7 / 0.0 / 3.3 |
| 3.3 | 8.4 | 5.8 | 1.3 / 2.0 / 1.3 | 2.0 / 2.7 / 0.7 |
| 6.7 | 11.1 | 6.2 | 2.0 / 2.7 / 2.0 | 0.0 / 2.0 / 5.3 |
| 27 | 23.3 | 7.2 | 8.0 / 2.7 / 7.3 | 4.7 / 6.0 / 8.7 |
| 50 | 27.7 | 8.9 | 14.0 / 8.7 / 15.3 | 8.0 / 6.0 / 16.7 |
| 166 | 35.4 | 10.9 | 21.3 / 8.7 / 22.7 | 12.7 / 18.0 / 24.0 |

### Run 6: Look back 512, try 2 (new code, seed 2)

| Score | Result |
|---|---|
| Text score, loss per letter (lower is better) | 0.7283 |
| Near / far loss (lower is better) | 2.5400 / 2.4008 |
| Reading quiz 100 / 400 / 900 back, % right | 75.7 / 31.3 / 6.3 |
| Reading quiz 100 / 400 / 900 back, log-chance (closer to 0 is better) | -1.019 / -2.351 / -3.676 |
| Never-seen facts, % right (chance 6.25) | 6.0 |
| Confidence: learned facts / never-seen facts | 0.573 / 0.532 |
| Learned vs never-seen (0.5 = can't tell) | 0.548 |
| Training time / start to finish | 2,134 s / 2,436 s |
| Word pieces per second / peak memory / hottest | 122,821 / 4.11 GB / 87 C |

Facts quiz, % right (chance 6.25):

| Times seen | Name -> value, new wording | Name -> value, training wording | Book -> author, new wording: name-first / value-first / both | Book -> author, training wording: name-first / value-first / both |
|---|---|---|---|---|
| 1.7 | 5.9 | 6.3 | 0.0 / 0.0 / 0.7 | 4.0 / 4.7 / 8.0 |
| 3.3 | 7.5 | 5.8 | 0.7 / 2.0 / 0.0 | 6.7 / 6.7 / 4.0 |
| 6.7 | 9.2 | 5.8 | 2.0 / 0.7 / 1.3 | 6.0 / 4.0 / 8.0 |
| 27 | 18.7 | 7.1 | 7.3 / 3.3 / 6.7 | 5.3 / 5.3 / 8.0 |
| 50 | 24.6 | 8.5 | 4.7 / 15.3 / 15.3 | 9.3 / 7.3 / 7.3 |
| 166 | 30.1 | 9.3 | 11.3 / 26.0 / 29.3 | 6.7 / 5.3 / 7.3 |

### Run 7: Look back 256 + sink (new code, seed 1)

| Score | Result |
|---|---|
| Text score, loss per letter (lower is better) | 0.7246 |
| Near / far loss (lower is better) | 2.5255 / 2.3891 |
| Reading quiz 100 / 400 / 900 back, % right | 87.3 / 42.0 / 6.3 |
| Reading quiz 100 / 400 / 900 back, log-chance (closer to 0 is better) | -0.691 / -2.136 / -3.409 |
| Never-seen facts, % right (chance 6.25) | 4.8 |
| Confidence: learned facts / never-seen facts | 0.576 / 0.455 |
| Learned vs never-seen (0.5 = can't tell) | 0.638 |
| Training time / start to finish | 2,074 s / 2,416 s |
| Word pieces per second / peak memory / hottest | 126,370 / 4.11 GB / 86 C |

Facts quiz, % right (chance 6.25):

| Times seen | Name -> value, new wording | Name -> value, training wording | Book -> author, new wording: name-first / value-first / both | Book -> author, training wording: name-first / value-first / both |
|---|---|---|---|---|
| 1.7 | 6.5 | 5.2 | 0.0 / 0.7 / 0.7 | 5.3 / 4.7 / 6.0 |
| 3.3 | 8.9 | 5.0 | 2.7 / 0.0 / 0.0 | 3.3 / 2.7 / 4.0 |
| 6.7 | 12.9 | 6.1 | 2.0 / 0.0 / 0.7 | 3.3 / 2.0 / 3.3 |
| 27 | 28.9 | 7.4 | 4.0 / 2.0 / 8.7 | 9.3 / 6.0 / 8.0 |
| 50 | 36.2 | 7.6 | 8.7 / 8.7 / 14.7 | 8.7 / 6.7 / 10.0 |
| 166 | 45.5 | 8.7 | 24.7 / 11.3 / 36.7 | 9.3 / 10.7 / 16.7 |

### Run 8: Whole text + Engram once (new code, seed 2)

| Score | Result |
|---|---|
| Text score, loss per letter (lower is better) | 0.7184 |
| Near / far loss (lower is better) | not scored |
| Reading quiz 100 / 400 / 900 back, % right | not scored |
| Reading quiz 100 / 400 / 900 back, log-chance (closer to 0 is better) | not scored |
| Never-seen facts, % right (chance 6.25) | 4.8 |
| Confidence: learned facts / never-seen facts | 0.421 / 0.378 |
| Learned vs never-seen (0.5 = can't tell) | 0.570 |
| Training time / start to finish | 2,100 s / 2,515 s |
| Word pieces per second / peak memory / hottest | 124,827 / 6.97 GB / 86 C |

Facts quiz, % right (chance 6.25):

| Times seen | Name -> value, new wording | Name -> value, training wording | Book -> author, new wording: name-first / value-first / both | Book -> author, training wording: name-first / value-first / both |
|---|---|---|---|---|
| 1.7 | 5.7 | 5.9 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| 3.3 | 5.6 | 5.4 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| 6.7 | 6.1 | 7.5 | 0.0 / 0.7 / 0.7 | 0.0 / 0.0 / 0.0 |
| 27 | 10.7 | 19.4 | 4.7 / 4.7 / 6.0 | 4.7 / 4.7 / 4.0 |
| 50 | 15.7 | 31.9 | 8.0 / 6.7 / 10.0 | 4.0 / 16.0 / 12.0 |
| 166 | 26.2 | 53.1 | 14.7 / 21.3 / 32.0 | 6.0 / 48.0 / 46.7 |
