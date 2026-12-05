"""Forecast a nano run's final held-out error from its curve so far (3 Dec, the 30B run on 8x RTX 5090).

Model (Tissue et al. 2024, "Scaling law with learning rate annealing"): L(s) = L0 + A * S1^-alpha - C * S2, where
S1 = the learning rate summed over the steps so far and S2 = the annealing area (the rate's drops, carried with a
momentum lam). The rate is train_nano's: warm-up over updates//50, then cosine over the whole run. alpha is searched,
L0/A/C fitted by least squares, for each lam. The back-test fits each lam only up to BACK steps before the end of the
log and reports its mean miss on the steps after (+ = too pessimistic). The lam that back-tests best is the one to quote.

    ssh ... 'grep "\\"update\\"" /data/runs/logs/slingergpt_nano.log' > curve.jsonl
    python research/nano/forecast_run.py curve.jsonl [--steps 57220] [--back 8000]

3 Dec readings (most-likely end): ~0.541 at step 28,000; 0.535 at 32,000; 0.529 at 34,000-36,000; 0.528 at 38,000;
0.5275 at 40,000 (lam 0.9999; the smaller lams were too pessimistic every time). The anneal-data switch in the last
10% is not in the model."""
import argparse
import json
import math

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("log")
p.add_argument("--steps", type=int, default=57220)
p.add_argument("--back", type=int, default=8000)
a = p.parse_args()
T, W = a.steps, a.steps // 50
eta = np.array([min(1.0, (s + 1) / W) * 0.5 * (1 + math.cos(math.pi * s / T)) for s in range(T + 1)])
S1 = np.cumsum(eta)


def s2(lam):
    d = np.zeros_like(eta)
    d[1:] = eta[:-1] - eta[1:]
    d[:W] = 0.0   # the warm-up's rises are not annealing
    m = np.zeros_like(eta)
    for i in range(1, len(eta)):
        m[i] = lam * m[i - 1] + d[i]
    return np.cumsum(m)


rows = [json.loads(l) for l in open(a.log, encoding="utf-8") if l.startswith("{") and '"update"' in l]
pts = np.array([(r["update"], r["loss_per_letter"]) for r in rows if r["update"] >= 2000], dtype=float)
s, y = pts[:, 0].astype(int), pts[:, 1]


def fit(S2, sel):
    best = None
    for alpha in np.arange(0.05, 1.5, 0.01):
        X = np.stack([np.ones(sel.sum()), S1[s[sel]] ** -alpha, -S2[s[sel]]], 1)
        cf, *_ = np.linalg.lstsq(X, y[sel], rcond=None)
        e = ((X @ cf - y[sel]) ** 2).sum()
        if cf[1] > 0 and cf[2] >= 0 and (best is None or e < best[0]):
            best = (e, alpha, cf)
    return best


def pred(S2, b, idx):
    return b[2][0] + b[2][1] * S1[idx] ** -b[1] - b[2][2] * S2[idx]


upto = s[-1] - a.back
print(f"last check: step {s[-1]:,}, error {y[-1]:.4f}; back-test fits up to step {upto:,}")
for lam in (0.99, 0.995, 0.999, 0.9995, 0.9999):
    S2 = s2(lam)
    b = fit(S2, s > 0)
    b2 = fit(S2, s <= upto)
    miss = (pred(S2, b2, s[s > upto]) - y[s > upto]).mean()
    print(f"lam {lam}: end {pred(S2, b, T):.4f} | back-test mean miss {miss:+.4f}")
