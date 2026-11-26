"""O8 Quick-Turn Muon: capped momentum memory, Muon's orthogonal step kept (module "quick_turn").

The model is the recipe unchanged; only the Muon group's update changes (the AdamW groups are untouched).
Per Muon matrix W (m x n), gradient G, stored buffer B' ("momentum_buffer"), beta = the group's momentum:
    1. B = beta B' + (1 - beta) G                       buf.lerp_(G, 1 - beta)
    2. N = beta B + (1 - beta) G                        Nesterov blend
    3. X = bf16(N) (transposed if m > n), nu = max(||X||_F, eps), X <- X / nu
    4. 5 Newton-Schulz steps X <- a X + (b A + c A A) X, A = X X'; X_k = the iterate after step k
    5. W <- W (1 - lr wd) - lr 0.2 sqrt(max(m, n)) X_5       exactly torch.optim.Muon (match_rms_adamw)
    6. NEW: knee = nu / a^k, E = N - knee X_k,  B' <- B - gamma E,  gamma = 1 / (1 + beta)
       knee X_k is N with its singular values soft-clipped at the knee, so a direction driven above the knee
       settles at 0.7-1.2 x knee and can turn round in a few steps; below the knee E is a small leak.
       Done as two in-place ops on the buffer (no new state, no extra matrix product, no sync).
    args:  gamma      0.513 (= 1/(1+0.95)); 0 = torch.optim.Muon exactly (the rule-off switch / controls)
           knee_iter  2 (knee = ||N|| / 11.9) or 1 (knee = ||N|| / 3.44)
           momentum   0.95 (0.9 = the existing-practice control, with gamma 0)
           measure    false; true = Gate B logging run (needs gamma 0: plain Muon steps, bitwise)
    probe: at the 25/55/85% marks, on 8 matrices (qkv, o, up, down of the first and last block): ||gamma E|| / ||B||
           (and what either knee would cut), singular values of N above each knee, min/median/max singular value
           of the update. In every arm, so the stock arm's spread is on file too.
    measure mode: at every 5% mark (in probe, off the clock) the SVD of N on the 8 matrices: all singular values,
           both knees, the top-8 pairs (u_i, v_i) and b_i = u_i'B v_i; then g_i(t) = u_i'G_t v_i for the next 100
           steps (GPU buffers, no sync), written to logs/quick_turn_gate.jsonl at the next mark.
    CPU checks (Gate A):  CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/quick_turn.py
    Gate B verdict:       python -P research/nls/mech/quick_turn.py gate      (GO / KILL from the logged run)
"""
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.utils._python_dispatch
from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, _adjust_lr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402

GAMMA = 1 / (1 + 0.95)
MARKS = (5, 11, 17)   # of the harness's 20 progress marks: 25%, 55%, 85%
FOLLOW, PAIRS = 100, 8
GATE_LOG = base.RESEARCH / "nls" / "logs" / "quick_turn_gate.jsonl"


class QuickTurnMuon(torch.optim.Muon):
    """torch.optim.Muon's single-tensor step with its own Newton-Schulz loop (same ops, so gamma 0 is bitwise
    Muon), plus step 6. `track` = {param: name} for the logs; `follow` (set by Model.probe) logs Gate B."""
    def __init__(self, params, gamma=GAMMA, knee_iter=2, track=None, **kw):
        super().__init__(params, **kw)
        self.gamma, self.k, self.track = gamma, knee_iter, track or {}
        self.last = {}     # tracked param -> (N, X_1, X_2, nu, O) of its latest step: references, nothing copied
        self.follow = {}   # measure mode: tracked param -> [U8, V8, g (FOLLOW x 8) on the device, steps filled, record]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd, beta = group["lr"], group["weight_decay"], group["momentum"]
            a, b, c = group["ns_coefficients"]
            for p in group["params"]:   # per matrix, as Muon itself; no rate-0 special case (Muon has none)
                G = p.grad
                if G is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(G, memory_format=torch.preserve_format)
                buf = st["momentum_buffer"]
                buf.lerp_(G, 1 - beta)                                              # 1
                N = G.lerp(buf, beta) if group["nesterov"] else buf                 # 2
                tall = G.size(0) > G.size(1)
                X = N.bfloat16()                                                    # 3
                if tall:
                    X = X.T
                nu = X.norm().clamp(min=group["eps"])
                X.div_(nu)
                its = []
                for _ in range(group["ns_steps"]):                                  # 4
                    A = X @ X.T
                    X = torch.addmm(X, torch.addmm(A, A, A, beta=b, alpha=c), X, beta=a)
                    its.append(X)
                O = X.T if tall else X
                p.mul_(1 - lr * wd)                                                 # 5
                p.add_(O, alpha=-_adjust_lr(lr, group["adjust_lr_fn"], p.shape))
                if self.gamma:                                                      # 6: B - g N + g (nu / a^k) X_k
                    Xk = its[self.k - 1]
                    buf.add_(N, alpha=-self.gamma).addcmul_(Xk.T if tall else Xk, nu, value=self.gamma / a ** self.k)
                if p in self.track:
                    self.last[p] = (N, its[0], its[1], nu, O)
                    f = self.follow.get(p)
                    if f and f[3] < FOLLOW:                                         # Gate B: u_i'G v_i, on the device
                        f[2][f[3]] = ((f[0].mT @ G) * f[1].mT).sum(1)
                        f[3] += 1
        return loss


class Model(base.Model):
    def __init__(self, c, gamma=GAMMA, knee_iter=2, momentum=0.95, measure=False):
        assert knee_iter in (1, 2), knee_iter
        assert not measure or gamma == 0, "measure-only mode logs plain Muon steps: gamma must be 0"
        super().__init__(c, gamma=gamma, knee_iter=knee_iter, momentum=momentum, measure=measure)
        self.opt, self.at = None, (0, 0.0)
        self.run = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"

    def make_optimizers(self, kind, lr):
        assert kind == "muon", "Quick-Turn changes Muon's step: needs muon=true"
        opts = base.optimizers(self, kind, lr)
        i = next(i for i, o in enumerate(opts) if isinstance(o, torch.optim.Muon))
        last = self.c.layers - 1
        want = {f"blocks.{b}.{t}.weight" for b in (0, last) for t in ("qkv", "o", "up", "down")}
        track = {p: n for n, p in self.named_parameters() if n in want}
        a = self.args
        opts[i] = self.opt = QuickTurnMuon(opts[i].param_groups, gamma=a["gamma"], knee_iter=a["knee_iter"],
                                           track=track)   # the same groups, "base_lr" kept
        for g in self.opt.param_groups:
            g["momentum"] = a["momentum"]
        return opts

    def before_step(self, idx, step, share):
        self.at = (step, share)

    @torch.no_grad()
    def probe(self):
        if self.opt is None or not self.opt.last:
            return {}
        step, share = self.at
        mark = int(20 * share) + 1   # probe runs right after the step that crossed this 5% mark
        out = self._spread(mark) if mark in MARKS else {}
        if self.args["measure"]:
            self._snapshot(step, mark)
        return out

    def _spread(self, mark):
        opt, rows = self.opt, {}
        for p, name in opt.track.items():
            if p not in opt.last:
                continue
            N, X1, X2, nu, O = opt.last[p]
            g = next(g for g in opt.param_groups if any(q is p for q in g["params"]))
            a, beta, tall = g["ns_coefficients"][0], g["momentum"], N.shape[0] > N.shape[1]
            E = {k: N - (nu.float() / a ** k) * (X.T if tall else X).float() for k, X in ((1, X1), (2, X2))}
            B = opt.state[p]["momentum_buffer"] + (opt.gamma * E[opt.k] if opt.gamma else 0)   # before the cut
            sN, sO = torch.linalg.svdvals(N.float()), torch.linalg.svdvals(O.float())
            nB = B.norm()
            rows[name] = {"cut": round((opt.gamma * E[opt.k].norm() / nB).item(), 5),
                          **{f"cut_if_k{k}": round((E[k].norm() / (1 + beta) / nB).item(), 5) for k in (1, 2)},
                          **{f"above_k{k}": int((sN > nu.float() / a ** k).sum()) for k in (1, 2)},
                          "O_min": round(sO.min().item(), 4), "O_med": round(sO.median().item(), 4),
                          "O_max": round(sO.max().item(), 4)}
        med = lambda key: statistics.median(r[key] for r in rows.values())
        keys = ("cut", "cut_if_k1", "cut_if_k2", "above_k1", "above_k2", "O_min", "O_med", "O_max")
        return {"mark": mark, **{k: med(k) for k in keys}, "matrices": rows} if rows else {}

    def _snapshot(self, step, mark):
        """Gate B: write the follows that finished, then SVD today's N and follow its top pairs for FOLLOW steps."""
        opt = self.opt
        done = [f for f in opt.follow.values() if f[3]]
        if done:
            GATE_LOG.parent.mkdir(exist_ok=True)
            with GATE_LOG.open("a", encoding="utf-8") as fh:
                for U, V, gs, n, rec in done:
                    fh.write(json.dumps({**rec, "g": [[float(f"{v:.6g}") for v in r] for r in gs[:n].tolist()]}) + "\n")
        opt.follow = {}
        if mark >= 20:
            return
        for p, name in opt.track.items():
            if p not in opt.last:
                continue
            N, _, _, nu, _ = opt.last[p]
            g = next(g for g in opt.param_groups if any(q is p for q in g["params"]))
            a = g["ns_coefficients"][0]
            U, S, Vh = torch.linalg.svd(N.float(), full_matrices=False)
            U8, V8 = U[:, :PAIRS].contiguous(), Vh[:PAIRS].mT.contiguous()
            b0 = ((U8.mT @ opt.state[p]["momentum_buffer"]) * V8.mT).sum(1)
            rec = {"run": self.run, "matrix": name, "step": step, "mark": mark, "beta": g["momentum"],
                   "nu": nu.float().item(), "knee1": nu.float().item() / a, "knee2": nu.float().item() / a ** 2,
                   "sv": [float(f"{v:.6g}") for v in S.tolist()], "b0": b0.tolist()}
            opt.follow[p] = [U8, V8, torch.zeros(FOLLOW, PAIRS, device=N.device), 0, rec]


# ---------------------------------------------------------------- Gate B, offline
def _clip(n, nu, k):
    """knee X_k along one singular direction: the scalar Newton-Schulz map, k steps, scaled by knee = nu / a^k."""
    a, b, c = DEFAULT_A, DEFAULT_B, DEFAULT_C
    x = min(abs(n) / nu, 1.0)
    for _ in range(k):
        x = a * x + b * x ** 3 + c * x ** 5
    return math.copysign(nu / a ** k * x, n)


def _replay(b0, g, beta, cap=None):
    """Nesterov values along a fixed pair: b <- beta b + (1-beta) g, n = beta b + (1-beta) g; with cap = (nu, k)
    also b <- b - (n - clip(n)) / (1 + beta), starting from the capped b0."""
    b = b0 if cap is None else math.copysign(min(abs(b0), cap[0] / DEFAULT_A ** cap[1]), b0)
    out = []
    for x in g:
        b = beta * b + (1 - beta) * x
        n = beta * b + (1 - beta) * x
        if cap:
            b -= (n - _clip(n, *cap)) / (1 + beta)
        out.append(n)
    return out


def _wrong(n, g, h=10):
    """Wrong-way steps: sign of n against the centred 21-step mean of g, where that mean is > 2 standard errors."""
    wrong = counted = 0
    for t in range(h, len(g) - h):
        w = g[t - h:t + h + 1]
        m = statistics.fmean(w)
        if abs(m) > 2 * statistics.stdev(w) / math.sqrt(len(w)):
            counted += 1
            wrong += (n[t] > 0) != (m > 0)
    return wrong, counted


def _reversal(g, s0, hold=10):
    """A sustained reversal: the centred 10-step mean of g, having agreed with the stored sign s0, flips against it
    and stays flipped `hold` steps in a row. Returns the step it flipped (None if never). "Having agreed" is what
    "flips" means: without it a time-shuffled series whose overall mean opposes s0 counts as reversed from step 0."""
    run, agreed = 0, False
    for t in range(4, len(g) - 5):
        if statistics.fmean(g[t - 4:t + 6]) * s0 > 0:
            agreed, run = True, 0
        elif agreed:
            run += 1
            if run == hold:
                return t - hold + 1
    return None


def _lag(n, t, s0):
    """Steps from a reversal at t until n has the new sign (a lower bound if it never does in the series)."""
    return next((u - t for u in range(t, len(n)) if n[u] * s0 < 0), len(n) - t)


def analyse(rows, seed=0):
    """Gate B numbers and verdict from the logged snapshots of one run."""
    rng = random.Random(seed)
    dirs = rev = rev_null = 0
    lags, lags_cap, lags_null = [], {1: [], 2: []}, []
    wrong = {f"{tag}{arm}": [0, 0] for tag in ("", "null_") for arm in ("stock", "k1", "k2")}
    above = {k: [sum(s > r[f"knee{k}"] for s in r["sv"]) for r in rows] for k in (1, 2)}
    for r in rows:
        if len(r["g"]) < 21:
            continue
        beta, nu = r["beta"], r["nu"]
        for i, b0 in enumerate(r["b0"]):
            if b0 == 0:
                continue
            g, s0 = [row[i] for row in r["g"]], math.copysign(1, b0)
            shuf = g[:]
            rng.shuffle(shuf)
            dirs += 1
            for series, tag in ((g, ""), (shuf, "null_")):
                n = _replay(b0, series, beta)
                ncap = {k: _replay(b0, series, beta, (nu, k)) for k in (1, 2)}
                for arm, values in (("stock", n), ("k1", ncap[1]), ("k2", ncap[2])):
                    w, c = _wrong(values, series)
                    wrong[tag + arm][0] += w
                    wrong[tag + arm][1] += c
                t = _reversal(series, s0)
                if t is None:
                    continue
                if tag:
                    rev_null += 1
                    lags_null.append(_lag(n, t, s0))
                else:
                    rev += 1
                    lags.append(_lag(n, t, s0))
                    for k in (1, 2):
                        lags_cap[k].append(_lag(ncap[k], t, s0))
    med = lambda v: statistics.median(v) if v else 0
    rate, rate_null = rev / max(dirs, 1), rev_null / max(dirs, 1)
    cut = lambda tag, k: 1 - wrong[f"{tag}k{k}"][0] / wrong[f"{tag}stock"][0] if wrong[f"{tag}stock"][0] else 0.0
    removed, removed_null = ({k: cut(tag, k) for k in (1, 2)} for tag in ("", "null_"))
    common = rate >= 0.30 and rate >= 1.5 * rate_null and med(lags) >= 6
    go = {k: common and med(above[k]) >= 4 and removed[k] >= 0.30 for k in (1, 2)}
    return {"snapshots": len(rows), "directions": dirs, "median_above": {k: med(above[k]) for k in (1, 2)},
            "reversal_rate": rate, "reversal_rate_null": rate_null, "median_lag": med(lags),
            "median_lag_null": med(lags_null), "median_lag_capped": {k: med(lags_cap[k]) for k in (1, 2)},
            "wrong_stock": wrong["stock"], "removed": removed, "removed_null": removed_null, "go": go}


def gate(path=None):
    path = Path(path or GATE_LOG)
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()] if path.exists() else []
    if not rows:
        print(f"no Gate B log at {path}: queue quick_turn_gate first")
        return None
    run = rows[-1]["run"]
    rows = [r for r in rows if r["run"] == run]
    s = analyse(rows)
    print(f"run {run}: {s['snapshots']} snapshots (8 matrices x marks), {s['directions']} followed directions")
    for k in (1, 2):
        print(f"  knee k={k}: median snapshot has {s['median_above'][k]} singular values above (need >= 4); "
              f"capped replay removes {s['removed'][k]:.0%} of stock's wrong-way steps (need >= 30%; "
              f"shuffled {s['removed_null'][k]:.0%}); median lag capped {s['median_lag_capped'][k]}")
    print(f"  sustained reversals in {s['reversal_rate']:.0%} of directions (need >= 30%), shuffled null "
          f"{s['reversal_rate_null']:.0%} (need real >= 1.5x null)")
    print(f"  stock median lag after a reversal {s['median_lag']} steps (need >= 6; shuffled {s['median_lag_null']}); "
          f"stock wrong-way steps {s['wrong_stock'][0]} of {s['wrong_stock'][1]} counted")
    arms = [k for k in (2, 1) if s["go"][k]]
    print("GO: run " + " and ".join(f"Quick-Turn k={k}" for k in arms) if arms
          else "KILL: no late turning to fix (no comparison runs)")
    return s


# ---------------------------------------------------------------- CPU checks (Gate A)
def _model(size="1m", seed=0, **args):
    torch.manual_seed(seed)
    return base.make(Model, size, device="cpu", vocab=4096, context=64, modern=False, rope=True, qknorm=True,
                     swiglu=True, engram=(1,), **args)


def _train(m, opts, x, steps, probes=None):
    losses = []
    for step in range(steps):
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"]
        m.before_step(x[:, :-1], step, step / steps)
        loss, _ = m.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if probes is not None and int(20 * (step + 1) / steps) > int(20 * step / steps):   # every 5% mark
            if p := m.probe():
                probes.append(p)
    return losses


def _toy(gamma, k, n=64, drives=(40.0, 60.0), flip=150, after=20, seed=0, momentum=0.95):
    """Two strongly driven directions plus unit noise, the drive flips sign at step `flip`. Returns per step the
    stored values u_i'B'v_i / knee, the update's projections u_i'O v_i and its singular values."""
    g = torch.Generator().manual_seed(seed)
    U, V = (torch.linalg.qr(torch.randn(n, 2, generator=g))[0] for _ in range(2))
    W = torch.nn.Parameter(torch.zeros(n, n))
    opt = QuickTurnMuon([W], gamma=gamma, knee_iter=k, track={W: "toy"}, lr=0.01, weight_decay=0.0,
                        momentum=momentum, adjust_lr_fn="match_rms_adamw")
    drive = U @ torch.diag(torch.tensor(drives)) @ V.T
    stored, proj, sv = [], [], []
    for t in range(flip + after):
        W.grad = (drive if t < flip else -drive) + torch.randn(n, n, generator=g)
        opt.step()
        N, X1, X2, nu, O = opt.last[W]
        knee = nu.float() / DEFAULT_A ** k
        stored.append(((U.T @ opt.state[W]["momentum_buffer"] @ V).diagonal() / knee).tolist())
        proj.append((U.T @ O.float() @ V).diagonal().tolist())
        sv.append(torch.linalg.svdvals(O.float()))
    return stored, proj, torch.stack(sv)


def _decay(gamma, k, n=384, planted=8, drive_steps=120, free=20, seed=0):
    """Effective per-step decay of weak (bulk-level) directions once their drive stops; noise keeps the bulk."""
    g = torch.Generator().manual_seed(seed)
    U, V = (torch.linalg.qr(torch.randn(n, planted, generator=g))[0] for _ in range(2))
    W = torch.nn.Parameter(torch.zeros(n, n))
    opt = QuickTurnMuon([W], gamma=gamma, knee_iter=k, lr=0.01, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
    level = 0.174 * math.sqrt(n)   # the RMS singular value of N from unit noise (beta 0.95)
    vals = []
    for t in range(drive_steps + free):
        Z = torch.randn(n, n, generator=g)
        if t < drive_steps:
            W.grad = Z + level * U @ V.T
        else:
            W.grad = Z - U @ (U.T @ Z @ V) @ V.T   # nothing along the planted pairs any more
        opt.step()
        if t >= drive_steps - 1:
            vals.append((U.T @ opt.state[W]["momentum_buffer"] @ V).diagonal())
    return ((vals[-1] / vals[0]).mean() ** (1 / free)).item()


class _Ops(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


def checks():
    import copy
    import tempfile
    global GATE_LOG, FOLLOW
    results = []

    def say(name, ok, detail=""):
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)

    torch.manual_seed(0)
    x = torch.randint(0, 4096, (4, 65))

    # 1. gamma 0 (rule off), measure mode, and the momentum-0.9 control = torch.optim.Muon + AdamW, 5 steps, bitwise
    ref = _model(gamma=0.0)
    _train(ref, base.optimizers(ref, "muon", 2e-3), x, 5)
    for args in ({"gamma": 0.0}, {"gamma": 0.0, "measure": True}):
        m = _model(**args)
        opts = m.make_optimizers("muon", 2e-3)
        _train(m, opts, x, 5)
        say(f"{args}: 5 steps on the 1M model bitwise equal to base.optimizers (torch Muon + AdamW)",
            all(torch.equal(a, b) for a, b in zip(m.parameters(), ref.parameters())))
    ref9 = _model(gamma=0.0)
    opts9 = base.optimizers(ref9, "muon", 2e-3)
    for o in opts9:
        if isinstance(o, torch.optim.Muon):
            for g in o.param_groups:
                g["momentum"] = 0.9
    _train(ref9, opts9, x, 5)
    m = _model(gamma=0.0, momentum=0.9)
    _train(m, m.make_optimizers("muon", 2e-3), x, 5)
    say("momentum 0.9, gamma 0 (the existing-practice control): bitwise equal to torch Muon at momentum 0.9",
        all(torch.equal(a, b) for a, b in zip(m.parameters(), ref9.parameters())))
    m = _model()
    opts = m.make_optimizers("muon", 2e-3)
    _train(m, opts, x, 5)
    muon = [p for g in m.opt.param_groups for p in g["params"]]
    moved = max(((a - b).norm() / (b - c).norm()).item() for a, b, c in
                zip(m.parameters(), ref.parameters(), _model(gamma=0.0).parameters()) if a.dim() == 2)
    say("gamma 0.513: no new state (only momentum_buffer), every group keeps base_lr, 8 matrices tracked, "
        "the rule changes the weights", all(set(m.opt.state[p]) == {"momentum_buffer"} for p in muon)
        and all("base_lr" in g for o in opts for g in o.param_groups) and len(m.opt.track) == 8 and moved > 1e-3,
        f"{len(muon)} Muon matrices; largest weight change vs Muon after 5 steps {moved:.1%} of Muon's travel")

    # 2. knee X_k is N with its singular values soft-clipped at the knee (wide and tall, both knees), as one step does it
    for shape in ((96, 160), (160, 96)):
        g = torch.Generator().manual_seed(1)
        Uq, _ = torch.linalg.qr(torch.randn(shape[0], 96, generator=g))
        Vq, _ = torch.linalg.qr(torch.randn(shape[1], 96, generator=g))
        S = torch.logspace(1, -1.5, 96)
        Gm = Uq @ torch.diag(S) @ Vq.T
        for k in (1, 2):
            W = torch.nn.Parameter(torch.zeros(*shape))
            opt = QuickTurnMuon([W], gamma=GAMMA, knee_iter=k, track={W: "w"}, lr=0.01, weight_decay=0.0, momentum=0.0)
            W.grad = Gm.clone()
            opt.step()   # momentum 0: B = N = G, so B' = G - gamma E and knee X_k = G - E
            N, X1, X2, nu, O = opt.last[W]
            got = Gm - (Gm - opt.state[W]["momentum_buffer"]) / GAMMA
            nuf = nu.float().item()
            want = Uq @ torch.diag(torch.tensor([_clip(s, nuf, k) for s in S.tolist()])) @ Vq.T
            err = ((got - want).norm() / want.norm()).item()
            say(f"{shape[0]}x{shape[1]} k={k}: knee X_k = N soft-clipped at nu/a^k (scalar map), buffer cut matches",
                err < 0.02, f"relative error {err:.4f} (bf16); knee {nuf / DEFAULT_A ** k:.3f}, "
                f"{int((S > nuf / DEFAULT_A ** k).sum())} of 96 singular values above")

    # 3. toy: two strong directions + noise; stored values settle at 0.7-1.2 x knee; the update turns within 3 steps
    #    after the drive flips (stock Muon: 8 or more). k=1 on the spec's 64x64; k=2 on 384x384, because at width 64
    #    the k=2 knee (||N|| / 11.9) sits below the noise bulk (0.67 x its RMS singular value), not above it.
    def turn(proj, flip):
        return [next((s + 1 for s, row in enumerate(proj[flip:]) if row[i] < 0), 99) for i in range(2)]
    for k, n, drives in ((1, 64, (40.0, 60.0)), (2, 384, (160.0, 240.0))):
        st_q, pr_q, sv_q = _toy(GAMMA, k, n, drives)
        st_m, pr_m, sv_m = _toy(0.0, k, n, drives)
        settle = [statistics.fmean(row[i] for row in st_q[140:150]) for i in range(2)]
        tq, tm = turn(pr_q, 150), turn(pr_m, 150)
        say(f"toy {n}x{n} k={k}: driven directions settle at 0.7-1.2 x knee", all(0.7 <= v <= 1.2 for v in settle),
            f"stored / knee {[round(v, 3) for v in settle]} (stock Muon stores {[round(v, 1) for v in st_m[149]]} x knee)")
        say(f"toy {n}x{n} k={k}: after the flip the update's projection turns within 3 steps (stock 8 or more)",
            max(tq) <= 3 and min(tm) >= 8, f"Quick-Turn {tq} steps, stock {tm}")
        say(f"toy {n}x{n} k={k}: the update's singular values stay in Muon's range",
            sv_q.max() <= 1.02 * sv_m.max() and sv_q.max() <= 1.25,
            f"max {sv_q.max():.3f} vs stock {sv_m.max():.3f}; median {sv_q.median():.3f} vs {sv_m.median():.3f}; "
            f"min {sv_q.min():.3f} vs {sv_m.min():.3f}")

    # 4. a below-knee (bulk-level) direction keeps its memory: effective per-step decay >= 0.94 with k = 1 (384 wide)
    d0, d1, d2 = _decay(0.0, 1), _decay(GAMMA, 1), _decay(GAMMA, 2)
    say("bulk-level direction at width 384: per-step decay >= 0.94 with k=1 (stock 0.95; k=2 reported)", d1 >= 0.94,
        f"stock {d0:.4f}, k=1 {d1:.4f}, k=2 {d2:.4f} (memory {1 / (1 - d0):.0f} / {1 / (1 - d1):.0f} / "
        f"{1 / (1 - d2):.0f} steps)")

    # 5. cost: extra ops per matrix in one step, no host sync (no .item() / _local_scalar_dense)
    def ops_of(make_opt):
        m = _model()
        opt = make_opt(m)
        m.loss(x[:, :-1], x[:, 1:])[0].backward()
        opt.step()   # buffers exist
        m.loss(x[:, :-1], x[:, 1:])[0].backward()
        with _Ops() as rec:
            opt.step()
        return rec.ops, len([p for g in opt.param_groups for p in g["params"]])
    muon_of = lambda m: next(o for o in base.optimizers(m, "muon", 2e-3) if isinstance(o, torch.optim.Muon))
    stock, nmat = ops_of(muon_of)
    qt, _ = ops_of(lambda m: next(o for o in m.make_optimizers("muon", 2e-3) if isinstance(o, QuickTurnMuon)))
    sync = [o for o in qt if "_local_scalar_dense" in o or "item" in o]
    say("cost: Quick-Turn adds at most 3 GPU ops per matrix to Muon's step, no host sync",
        len(qt) - len(stock) <= 3 * nmat and not sync,
        f"{len(stock) / nmat:.1f} -> {len(qt) / nmat:.1f} ops per matrix ({nmat} matrices); syncs {sync}")

    # 6. training on the 1M model (both knees): loss falls, no NaN; probes at marks 5, 11, 17 with the logged fields
    for k in (2, 1):
        m = _model(knee_iter=k)
        opts = m.make_optimizers("muon", 2e-3)
        logs = []
        losses = _train(m, opts, x, 40, logs)
        finite = all(torch.isfinite(p).all() for p in m.parameters()) and all(map(math.isfinite, losses))
        say(f"k={k}: 40 steps on the 1M model lower the loss, no NaN", finite and losses[-1] < losses[0] - 0.5,
            f"{losses[0]:.3f} -> {losses[-1]:.3f}")
        say(f"k={k}: probes at marks 5, 11, 17 on 8 matrices, cut > 0, update spread logged",
            [p["mark"] for p in logs] == list(MARKS) and all(len(p["matrices"]) == 8 and p["cut"] > 0 for p in logs),
            f"at 25%: cut {logs[0]['cut']:.4f}, above k1/k2 {logs[0]['above_k1']}/{logs[0]['above_k2']}, "
            f"update sv min/med/max {logs[0]['O_min']}/{logs[0]['O_med']}/{logs[0]['O_max']}")

    # 7. measure mode over a run with probes: weights bitwise equal to torch Muon, Gate B rows logged and readable
    with tempfile.TemporaryDirectory() as tmp:
        GATE_LOG, FOLLOW = Path(tmp) / "gate.jsonl", 2   # 60 steps: a mark every 3 steps
        ref = _model(gamma=0.0)
        _train(ref, base.optimizers(ref, "muon", 2e-3), x, 60)
        m = _model(gamma=0.0, measure=True)
        logs, opts = [], m.make_optimizers("muon", 2e-3)
        _train(m, opts, x, 60, logs)
        rows = [json.loads(line) for line in GATE_LOG.open(encoding="utf-8")]
        same = all(torch.equal(a, b) for a, b in zip(m.parameters(), ref.parameters()))
        shapes = all(len(r["g"]) == 2 and len(r["g"][0]) == PAIRS and len(r["b0"]) == PAIRS and r["sv"] for r in rows)
        say("measure mode, 60 steps with probes: weights bitwise equal to torch Muon; 19 marks x 8 matrices logged",
            same and shapes and len(rows) == 19 * 8 and [p["mark"] for p in logs] == list(MARKS),
            f"{len(rows)} rows; stock-arm spread at 25%: update sv {logs[0]['O_min']}/{logs[0]['O_med']}/{logs[0]['O_max']}")
        # replay check: along a followed pair the logged g reproduce the buffer's own projection
        m.at = (60, 0.5)   # a mid-run mark: snapshot now, follow the next 2 steps
        m.probe()
        _train(m, opts, x, 2)
        p = next(q for q, nm in m.opt.track.items() if nm == "blocks.0.o.weight")
        U8, V8, gs, nf, rec = m.opt.follow[p]
        b_now = ((U8.mT @ m.opt.state[p]["momentum_buffer"]) * V8.mT).sum(1)
        b_rep = torch.tensor(rec["b0"])
        for row in gs[:nf]:
            b_rep = 0.95 * b_rep + 0.05 * row
        err = ((b_rep - b_now).norm() / b_now.norm()).item()
        say("measure mode: replaying b <- 0.95 b + 0.05 g from b0 reproduces u'B v", err < 1e-5, f"relative error {err:.1e}")
    GATE_LOG, FOLLOW = base.RESEARCH / "nls" / "logs" / "quick_turn_gate.jsonl", 100

    # 8. the gate's verdicts on made-up logs: noise and steady drive KILL; overfull directions that flip GO
    def fake(kind, snaps=40, seed=0):
        rng = torch.Generator().manual_seed(seed)
        rows = []
        for s in range(snaps):
            sv = sorted((torch.rand(48, generator=rng) * 2).tolist(), reverse=True)
            nu = math.sqrt(sum(v * v for v in sv)) if kind == "noise" else 12.0
            if kind != "noise":
                sv[:6] = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0]
            g = torch.randn(FOLLOW, PAIRS, generator=rng)
            b0 = [abs(v) * 0.1 for v in torch.randn(PAIRS, generator=rng).tolist()]
            if kind != "noise":
                t = torch.arange(FOLLOW)
                for i in range(PAIRS):
                    if kind == "flip" and i < 5 or kind == "allflip":   # overfull pairs whose drive turns
                        at = int(torch.randint(10, 90, (1,), generator=rng))
                        g[:, i] += 5 * torch.where(t < at, 1.0, -1.0)
                        b0[i] = 5.0
                    else:
                        g[:, i] += 5
                        b0[i] = 5.0
            rows.append({"run": "fake", "beta": 0.95, "nu": nu, "knee1": nu / DEFAULT_A, "knee2": nu / DEFAULT_A ** 2,
                         "sv": sv, "b0": b0, "g": g.tolist()})
        return rows
    verdicts = {kind: analyse(fake(kind)) for kind in ("noise", "steady", "flip", "allflip")}
    v = verdicts["flip"]
    say("gate on made-up logs: pure noise KILL, steady drive KILL, overfull pairs that flip GO (both knees)",
        not any(verdicts["noise"]["go"].values()) and not any(verdicts["steady"]["go"].values()) and all(v["go"].values()),
        f"flip: reversals {v['reversal_rate']:.0%} vs null {v['reversal_rate_null']:.0%}, lag {v['median_lag']} "
        f"(capped {v['median_lag_capped']}), removed {[f'{x:.0%}' for x in v['removed'].values()]}; noise: "
        f"reversals {verdicts['noise']['reversal_rate']:.0%} vs null {verdicts['noise']['reversal_rate_null']:.0%}; "
        f"every pair flipping once at a uniform time: {verdicts['allflip']['reversal_rate']:.0%} vs null "
        f"{verdicts['allflip']['reversal_rate_null']:.0%} (ratio about 1.8: the 1.5x bar is tight)")

    # 9. 10M: the 8 tracked matrices are all four types in the first and last block
    big = _model("10m")
    big.make_optimizers("muon", 2e-3)
    names = sorted(big.opt.track.values())
    say("10M: tracked = qkv, o, up, down of blocks 0 and 5", names == sorted(
        f"blocks.{b}.{t}.weight" for b in (0, 5) for t in ("qkv", "o", "up", "down")), ", ".join(names))
    print(f"{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == "__main__":
    if sys.argv[1:] == ["gate"]:
        gate()
    else:
        sys.exit(0 if checks() else 1)
