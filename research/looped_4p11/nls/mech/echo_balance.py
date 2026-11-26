"""Echo Balance (O7): equal-payback step sizes per weight tensor (module "echo_balance").

Spec: research/nls/optimizer/pick_writer.json, id O7 ("final_update_rule", "cost", "gate", "full_test").
The model is the recipe unchanged; Muon's and AdamW's own rules are unchanged. Tracked tensors l: every Muon matrix
(each block's qkv, o, up, down; each Engram's k, v), the tied piece table tokens.weight, each Engram table.weight.
Each sits alone in a param group with a multiplier m_l (start 1): base_lr = lr0_l m_l, weight_decay = wd0_l / m_l
(the decay per step, lr x wd, stays the recipe's).

Every live step, at the top of EchoMuon.step() (after backward and clipping, before any weight moves), on the device
with no host sync; W = the tracked tensors as one flat float32 vector, G = their gradients:
    d1 = W_(t-1) - W_t (the step just taken), d2 = W_(t-2) - W_(t-1)
    e_l = <G_t, d1>_l,  b_l = <G_t, d2>_l,  q_l = e_prev_l - b_l = <G_(t-1) - G_t, d2>_l  (about d2'H d1)
    valid if: schedule factor >= 0.1, t >= 3, gradient norm < 0.999 at t and t-1 (not clipped), m unchanged for 2 steps
        P <- EMA (e + q)/m,  K <- EMA q/m^2   (beta 0.995; bias-corrected by the valid count n; per unit multiplier)
Every 100 steps once t >= warm-up + 300, n >= 200, factor >= 0.1 (one host sync):
    C = m^2 K/2, R = m P - C, r = R/C;  r_med = median r over C > 0 (r_med <= 0: no change)
    phi = clip((max(r, r_med/4)/r_med)^eta, 0.8, 1.25) (1 where C <= 0);  s = sqrt(sum C / sum phi^2 C) over C > 0
    m <- clip(m s phi, 1/clamp, clamp), applied at once to lr, base_lr and weight_decay
Rate-0 passes (the harness's untimed warm-up passes) do the measuring work and update nothing.

args:  rule          "echo" | "off" (base.optimizers exactly)
       measure_only  log everything, multipliers stay 1 (Gate B): exactly torch.optim.Muon + AdamW's updates
       pooled        one multiplier per tensor type (qkv, o, up, down, k, v, tokens, table), sums pooled per type
       frozen        {tensor name | type | "muon": multiplier}, or a run name (that run's seed-0 multipliers averaged
                     over its 50-80% marks); controller off, plain Muon, no overhead. three: reduce to the piece
                     table, the Engram tables and all Muon matrices (geometric means)
       beta 0.995, every 100, eta 0.5, clamp 4
probe (every 5% mark): names, m and r per tensor, counts (t live steps, valid, clipped), cumulative per-tensor sums
       E = sum e and Q = sum q over live steps (Gate B a), and the 50-step blocks since the last mark as
       [t_end, valid count, sum (e+q)/m per tensor..., sum q/m^2 per tensor...] over valid steps (Gate B b, c).
CPU checks (Gate A):  CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/echo_balance.py
Gate B verdict:       python -P research/nls/mech/echo_balance.py gate
"""
import math
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402

CLIP = 0.999   # the harness clips to norm 1.0, so a clipped gradient has norm 1
BLOCK = 50     # steps per logged block


def kind_of(name):
    return name.split(".")[-2]   # blocks.0.qkv.weight -> qkv, tokens.weight -> tokens, engram.1.table.weight -> table


class EchoMuon(torch.optim.Muon):
    """torch.optim.Muon with one group per matrix; step() first measures the echoes of every tracked tensor
    (its own matrices and the AdamW tensors in `others`' groups) and every `every` steps rebalances the multipliers."""
    def __init__(self, params, tracked, others, everything, units, adapt=True, beta=0.995, every=100, eta=0.5,
                 clamp=4.0, **kw):
        super().__init__(params, **kw)
        where = {id(p): g for g in (*self.param_groups, *others) for p in g["params"]}
        self.tracked, self.everything = tracked, everything
        self.groups = [where[id(p)] for p in tracked]
        for g in self.groups:
            assert len(g["params"]) == 1, "every tracked tensor needs a group of its own"
            g.setdefault("lr0", g["base_lr"])
            g.setdefault("wd0", g["weight_decay"])
        self.adapt, self.beta, self.every, self.eta, self.clamp = adapt, beta, every, eta, clamp
        dev, sizes = tracked[0].device, [p.numel() for p in tracked]
        self.C = math.gcd(*sizes)   # every tensor is a whole number of rows of this width: row sums, then segments
        self.bounds = torch.tensor([0, *torch.tensor(sizes).cumsum(0).div(self.C, rounding_mode="floor").tolist()],
                                   device=dev)
        self.wflat = [p.detach().view(-1) for p in tracked]   # views: the optimisers update the weights in place
        self.unit_host = torch.tensor(units)
        self.unit = self.unit_host.to(dev)
        N, T, U = sum(sizes), len(tracked), max(units) + 1
        z = lambda *s: torch.zeros(*s, device=dev)
        self.snap, self.dprev, self.eprev, self.nprev = z(N), z(N), z(T), z(())
        self.P, self.K, self.n = z(U), z(U), z(())
        self.m, self.mt = torch.ones(U, dtype=torch.float64), z(T) + 1   # per unit (host), per tensor (device)
        self.cum, self.acc, self.clipped = z(2, T), z(3, T), z(())
        self.blocks, self.t, self.changed, self.t_warm, self.last = [], 0, -10, None, 0.0

    def measure(self):
        """Steps 1-3: per tensor e = <G, d1> and b = <G, d2>; also d1, the weights and the gradient norm."""
        w = torch.cat(self.wflat)
        g = torch.cat([p.grad.reshape(-1) for p in self.tracked])
        nrm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in self.everything if p.grad is not None])))
        d1 = self.snap - w
        # ponytail: eager, about 0.8 GB of memory traffic per step at 10M; torch.compile this if Gate B (e) is tight
        rows = torch.stack(((g * d1).view(-1, self.C).sum(1), (g * self.dprev).view(-1, self.C).sum(1)))
        c = F.pad(rows.cumsum(1, dtype=torch.float64), (1, 0))[:, self.bounds]
        e, b = (c[:, 1:] - c[:, :-1]).float()
        return e, b, d1, w, nrm

    def record(self, e, b, d1, w, nrm, factor):
        """Steps 4-5."""
        self.t += 1
        q = self.eprev - b
        if self.t >= 3:
            self.cum += torch.stack((e, q))
            if factor >= 0.1 and self.t - self.changed > 2:
                v = ((nrm < CLIP) & (self.nprev < CLIP)).float()
                x, y = (e + q) / self.mt, q / self.mt ** 2
                self.P.lerp_(torch.zeros_like(self.P).index_add_(0, self.unit, x), (1 - self.beta) * v)
                self.K.lerp_(torch.zeros_like(self.K).index_add_(0, self.unit, y), (1 - self.beta) * v)
                self.n += v
                self.acc += torch.stack((x, y, torch.ones_like(x))) * v
        self.clipped += nrm >= CLIP
        self.snap, self.dprev, self.eprev, self.nprev = w, d1, e, nrm
        if self.t % BLOCK == 0:
            self.blocks.append((self.t, self.acc.clone()))
            self.acc.zero_()

    def stats(self):
        """Host copies (one sync): valid count n, bias-corrected P and K per unit (float64)."""
        h = torch.cat((self.n.view(1), self.P, self.K)).double().cpu()
        n, U = h[0].item(), len(self.P)
        bc = 1 - self.beta ** n
        return n, h[1:1 + U] / bc, h[1 + U:] / bc

    def control(self, factor):
        """Step 6."""
        if self.t_warm is None and factor <= self.last:
            self.t_warm = self.t   # the first step the schedule stops rising
        self.last = factor
        if not self.adapt or self.t % self.every or self.t_warm is None or self.t < self.t_warm + 300 or factor < 0.1:
            return
        n, P, K = self.stats()
        if n < 200:
            return
        m = self.m
        C = m * m * K / 2
        r = (m * P - C) / C
        pos = C > 0
        if not pos.any():
            return
        r_med = torch.quantile(r[pos], 0.5)
        if r_med <= 0:
            return
        phi = torch.where(pos, (torch.maximum(r, r_med / 4) / r_med).pow(self.eta).clamp(0.8, 1.25), 1.0)
        s = (C[pos].sum() / (phi[pos] ** 2 * C[pos]).sum()).sqrt()
        self.set_m((m * s * phi).clamp(1 / self.clamp, self.clamp))

    def set_m(self, m):
        self.m = m
        mt = m[self.unit_host]
        self.mt.copy_(mt)
        for g, ml in zip(self.groups, mt.tolist()):
            f = g["lr"] / g["base_lr"]
            g["base_lr"] = g["lr0"] * ml
            g["lr"], g["weight_decay"] = g["base_lr"] * f, g["wd0"] / ml
        self.changed = self.t

    @torch.no_grad()
    def step(self, closure=None):
        g0 = self.groups[0]
        factor = g0["lr"] / g0["base_lr"]
        e, b, d1, w, nrm = self.measure()   # at every pass, rate 0 included, so its cost is charged
        if factor > 0:
            self.record(e, b, d1, w, nrm, factor)
            self.control(factor)
        return super().step(closure)

    def log(self):
        n, P, K = self.stats()
        C = self.m * self.m * K / 2
        r = torch.where(C > 0, (self.m * P - C) / C, float("nan"))[self.unit_host]
        sig = lambda xs: [float(f"{v:.6g}") if math.isfinite(v) else None for v in xs]
        blocks, self.blocks = self.blocks, []
        return {"t": self.t, "valid": round(n), "clipped": round(self.clipped.item()),
                "m": sig(self.m[self.unit_host].tolist()), "r": sig(r.tolist()),
                "E": sig(self.cum[0].tolist()), "Q": sig(self.cum[1].tolist()),
                "blocks": [[t, round(a[2, 0].item()), *sig(a[0].tolist()), *sig(a[1].tolist())] for t, a in blocks]}


class Model(base.Model):
    def __init__(self, c, rule="echo", measure_only=False, pooled=False, frozen=None, three=False, beta=0.995,
                 every=100, eta=0.5, clamp=4.0):
        assert rule in ("echo", "off"), rule
        super().__init__(c, rule=rule, measure_only=measure_only, pooled=pooled, frozen=frozen, three=three,
                         beta=beta, every=every, eta=eta, clamp=clamp)
        self.opt = self.mult = self.names = None

    def make_optimizers(self, kind, lr):
        a = self.args
        opts = base.optimizers(self, kind, lr)
        if a["rule"] == "off":
            return opts
        assert kind == "muon" and len(opts) == 2, "Echo Balance rebuilds the recipe's Muon: needs muon=true"
        muon, adamw = opts
        mats = {id(p) for g in muon.param_groups for p in g["params"]}
        tables = self.table_params()
        named = [(n, p) for n, p in self.named_parameters() if id(p) in mats or n == "tokens.weight" or n in tables]
        ids = {id(p) for _, p in named}

        def split(o):   # one group per tracked tensor, the rest as they were
            out = []
            for g in o.param_groups:
                hp = {k: v for k, v in g.items() if k != "params"}
                out += [{**hp, "params": [p], "lr0": hp["base_lr"], "wd0": hp["weight_decay"]} for p in g["params"] if id(p) in ids]
                rest = [p for p in g["params"] if id(p) not in ids]
                out += [{**hp, "params": rest}] if rest else []
            return out

        adamw = torch.optim.AdamW(split(adamw), lr=lr, betas=(0.9, 0.95), fused=adamw.defaults["fused"])
        self.names = [n for n, _ in named]
        if a["frozen"] is not None:   # controls: fixed multipliers from step 0, stock optimisers
            frozen = a["frozen"] if isinstance(a["frozen"], dict) else multipliers_of(latest(a["frozen"]), a["three"])
            muon = torch.optim.Muon(split(muon), **muon.defaults)
            where = {id(p): g for o in (muon, adamw) for g in o.param_groups for p in g["params"]}
            self.mult = {}
            for n, p in named:
                ml = frozen.get(n, frozen.get(kind_of(n), frozen.get("muon", 1.0) if id(p) in mats else 1.0))
                g = where[id(p)]
                g["base_lr"] = g["lr"] = g["lr0"] * ml
                g["weight_decay"] = g["wd0"] / ml
                self.mult[n] = ml
            print("echo_balance frozen multipliers:", self.mult, flush=True)
            return [muon, adamw]
        kinds = [kind_of(n) for n in self.names]
        units = [sorted(set(kinds)).index(k) for k in kinds] if a["pooled"] else list(range(len(named)))
        self.opt = EchoMuon(split(muon), tracked=[p for _, p in named], others=adamw.param_groups,
                            everything=list(self.parameters()), units=units, adapt=not a["measure_only"],
                            beta=a["beta"], every=a["every"], eta=a["eta"], clamp=a["clamp"], **muon.defaults)
        return [self.opt, adamw]

    @torch.no_grad()
    def probe(self):
        if self.mult is not None:
            return {"frozen": self.mult}
        if self.opt is None or not self.opt.t:
            return {}
        return {"names": self.names, **self.opt.log()}


# ---------------------------------------------------------------- reading logged runs
def records(name):
    sys.path.insert(0, str(base.RESEARCH / "nls"))
    import nls_lab
    return nls_lab.records(name)


def latest(name):
    rows = [r for r in records(name) if r["config"].get("mech") == "echo_balance" and r["config"].get("seed", 0) == 0
            and "frozen" not in r["config"].get("args", {})]
    assert rows, f"no seed-0 echo_balance run named {name} in runs.jsonl yet"
    return rows[-1]


def at_marks(r):
    """{mark 1-20: (held-out loss, probe)} of a logged run."""
    per, T = r["tokens"] // r["steps"], r["config"].get("seconds")
    probes = {p["step"] * per: p for p in r["probes"]}
    return {round(20 * (sec / T if T else tok / r["tokens"])): (loss, probes[tok]) for tok, loss, sec in r["curve"] if tok in probes}


def multipliers_of(r, three=False):
    """The run's multipliers averaged over its 50-80% marks; three: piece table, Engram tables, Muon matrices."""
    at = at_marks(r)
    ps = [at[j][1] for j in range(10, 17) if j in at]
    m = {n: statistics.fmean(p["m"][i] for p in ps) for i, n in enumerate(ps[0]["names"])}
    if not three:
        return m
    geo = lambda keys: math.exp(statistics.fmean(math.log(m[k]) for k in keys))
    return {"tokens.weight": m["tokens.weight"], "table": geo([k for k in m if kind_of(k) == "table"]),
            "muon": geo([k for k in m if kind_of(k) not in ("tokens", "table")])}


def gate_verdict(g, ref, window=1000):
    """Gate B from a measure-only run g and the recipe's run ref (None if not run yet): (verdict, report lines)."""
    out, at = [], at_marks(g)
    names = next(iter(at.values()))[1]["names"]
    T = len(names)
    # (a) accounting: sum over tensors and steps of (e + q/2) against the held-out drop, 5% stretches from 25% to 85%
    S = {j: sum(p["E"]) + sum(p["Q"]) / 2 for j, (_, p) in at.items()}
    ratios = [(S[j + 1] - S[j]) / (at[j][0] - at[j + 1][0]) if at[j][0] > at[j + 1][0] else None
              for j in range(5, 17) if j in at and j + 1 in at]
    a = sum(x is not None and 0.5 <= x <= 2 for x in ratios) >= 8
    out.append(f"(a) accounting: estimate / held-out drop per stretch {[x and round(x, 2) for x in ratios]}: "
               f"{sum(x is not None and 0.5 <= x <= 2 for x in ratios)} of 12 within 0.5-2 -> {'ok' if a else 'FAIL'}")
    # (b), (c) from the 50-step blocks, per tensor and pooled by type
    blocks = [b for p in g["probes"] for b in p.get("blocks", [])]
    wins = {}
    for b in blocks:
        wins.setdefault((b[0] - 1) // window, []).append(b)
    wins = [bs for _, bs in sorted(wins.items()) if len(bs) == window // BLOCK
            and min(sum(b[1] for b in bs[0::2]), sum(b[1] for b in bs[1::2])) >= window // 10]

    def payback(bs, units):   # m = 1: r = R / C = 2 sum(e+q) / sum(q) - 1
        X = [sum(b[2 + i] or 0 for b in bs for i in u) for u in units]
        Q = [sum(b[2 + T + i] or 0 for b in bs for i in u) for u in units]
        return [2 * x / q - 1 if q > 0 else None for x, q in zip(X, Q)]

    def rank(r1, r2):
        pairs = [(x, y) for x, y in zip(r1, r2) if x is not None and y is not None]
        return statistics.correlation(*zip(*pairs), method="ranked") if len(pairs) >= 3 else float("nan")

    def spread(r):
        v = [x for x in r if x is not None]
        if len(v) < 2:
            return float("nan")
        qs = statistics.quantiles(v, n=10, method="inclusive")   # "exclusive" extrapolates past min/max with 8 units
        lo, hi = qs[0], qs[-1]
        return hi / lo if lo > 0 else (math.inf if hi > 0 else 0.0)

    med = lambda xs: statistics.median(xs) if xs else float("nan")
    kinds = sorted({kind_of(n) for n in names})
    grain = {"per tensor": [[i] for i in range(T)], "pooled": [[i for i, n in enumerate(names) if kind_of(n) == k] for k in kinds]}
    res = {}
    for label, units in grain.items():
        b_ = med([rank(payback(bs[0::2], units), payback(bs[1::2], units)) for bs in wins])
        rs = [payback(bs, units) for bs in wins]
        c1, c2 = med([spread(r) for r in rs]), med([rank(x, y) for x, y in zip(rs, rs[1:])])
        res[label] = (b_ >= 0.6, c1 >= 2 and c2 >= 0.5)
        out.append(f"{label} ({len(units)} units, {len(wins)} windows of {window} steps): (b) A/B-block rank "
                   f"correlation {b_:.2f} (>= 0.6); (c) p90/p10 of r {c1:.2f} (>= 2), consecutive windows {c2:.2f} (>= 0.5)")
    if wins:
        out.append("payback r per tensor, whole run: " + ", ".join(
            f"{n} {x:.2f}" if x is not None else f"{n} -" for n, x in zip(names, payback([b for bs in wins for b in bs], grain["per tensor"]))))
    use = "per tensor" if res["per tensor"][0] else "pooled"
    b, c = res[use][0], res[use][1]
    out.append(f"(b) -> {'ok per tensor' if res['per tensor'][0] else 'ok pooled only: run pooled' if b else 'FAIL'}; "
               f"(c) {use} -> {'ok' if c else 'FAIL'}")
    # (d) clipped steps between the 25% and 85% marks
    d_share = ((at[17][1]["clipped"] - at[5][1]["clipped"]) / (at[17][1]["t"] - at[5][1]["t"])) if 5 in at and 17 in at else float("nan")
    d = d_share < 0.10
    out.append(f"(d) clipped steps 25-85%: {d_share:.1%} (< 10%) -> {'ok' if d else 'FAIL'}")
    # (e) speed
    e = None if ref is None else g["tokens_per_s"] / ref["tokens_per_s"] >= 0.97
    out.append("(e) speed: no base_text_recipe seed-0 run yet" if ref is None else
               f"(e) tokens/s {g['tokens_per_s']} vs recipe {ref['tokens_per_s']}: {g['tokens_per_s'] / ref['tokens_per_s']:.1%} (>= 97%) -> {'ok' if e else 'FAIL'}")
    fails = [k for k, ok in (("a", a), ("b", b), ("c", c)) if not ok]
    if e is False:
        return "KILL", out
    if not d:   # clipping starves (b, c) of valid samples and biases q in (a): the spec says stop and ask, not kill
        return ("STOP: over 10% of steps clipped; ask the coordinator to pass the pre-clip norm from the harness"
                + (f" (also failing {', '.join(fails)}: judge again after that fix)" if fails else "")), out
    if fails:
        return "KILL", out
    if e is None:
        return "WAIT: (a)-(d) pass; run base_text_recipe seed 0 for (e)", out
    return f"GO ({use}{'' if use == 'per tensor' else ': set args pooled=true in the screen and seed runs'})", out


def gate():
    rows = [r for r in records("echo_balance_gate") if r["config"].get("args", {}).get("measure_only")]
    if not rows:
        print("no echo_balance_gate run in runs.jsonl yet")
        return
    g = rows[-1]
    want = {k: v for k, v in g["config"].items() if k not in ("mech", "args")}
    refs = [r for r in records("base_text_recipe") if {**r["config"], "seed": r["config"].get("seed", 0)} == {**want, "seed": 0}]
    verdict, lines = gate_verdict(g, refs[-1] if refs else None)
    print(f"Echo Balance gate B on {g['key']} ({g['steps']} steps, {g['tokens_per_s']} tok/s)")
    print("\n".join(lines))
    print(verdict)


# ---------------------------------------------------------------- CPU checks (Gate A)
def _model(size="1m", seed=0, **args):
    torch.manual_seed(seed)
    return base.make(Model, size, device="cpu", vocab=4096, context=64, modern=False, rope=True, qknorm=True,
                     swiglu=True, engram=(1,), **args)


def _train(m, opts, x, steps, factor=1.0, clip=True):
    losses = []
    for _ in range(steps):
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * factor
        loss, _ = m.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return losses


def _toy(seed, lr, adapt, steps=2000, a=(0.1, 0.01), sigma=3e-4, far=(1.0, 10.0), n=32):
    """Two 32 x 32 blocks, loss 0.5 (a1 |W1|^2 + a2 |W2|^2) with a1 = 10 a2, gradient = the true one + noise
    (norm well under 1: never clipped); the harness's schedule (2% warm-up, cosine to zero). Block 2 starts `far`
    times further out: equal multipliers' best rate is then inside the sweep and the curvature signal above the noise.
    (Found 17 Nov: at that rate both blocks end at their noise floor, which grows with the step length m, not with
    m^2 K; static (0.25, 1) beats (1, 1) by 8%, and the controller's (0.25, ~3) loses by about 30%.)"""
    g = torch.Generator().manual_seed(seed)
    W = [torch.nn.Parameter(torch.randn(n, n, generator=g) * f / n) for f in far]
    opt = EchoMuon([{"params": [w], "base_lr": lr} for w in W], tracked=W, others=[], everything=W, units=[0, 1],
                   adapt=adapt, lr=lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
    for t in range(steps):
        factor = min(1.0, (t + 1) / (0.02 * steps)) * 0.5 * (1 + math.cos(math.pi * t / steps))
        for gr in opt.param_groups:
            gr["lr"] = gr["base_lr"] * factor
        for ai, w in zip(a, W):
            w.grad = ai * w.detach() + sigma * torch.randn(n, n, generator=g)
        opt.step()
    return sum(0.5 * ai * w.detach().square().sum().item() for ai, w in zip(a, W)), opt


def checks():
    results = []

    def say(name, ok, detail=""):
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)

    torch.manual_seed(0)
    x = torch.randint(0, 4096, (4, 65))

    # 1. measure-only, frozen at 1, pooled measure-only and rule off: 5 steps bitwise equal to base.optimizers
    ref = _model()
    _train(ref, base.optimizers(ref, "muon", 2e-3), x, 5)
    for args in ({"measure_only": True}, {"measure_only": True, "pooled": True}, {"frozen": {}}, {"rule": "off"}):
        m = _model(**args)
        opts = m.make_optimizers("muon", 2e-3)
        _train(m, opts, x, 5)
        say(f"{args}: 5 steps bitwise equal to base.optimizers (torch Muon + AdamW)",
            all(torch.equal(p, q) for p, q in zip(m.parameters(), ref.parameters())),
            f"{m.opt.t} measured steps" if m.opt else "")

    # 2. groups: one per tracked tensor; frozen multipliers scale the rate and divide the weight decay
    m = _model(frozen={"muon": 2.0, "table": 0.5, "tokens.weight": 1.5})
    opts = m.make_optimizers("muon", 2e-3)
    base_opts = base.optimizers(_model(), "muon", 2e-3)
    want = {"tokens": 1.5, "table": 0.5}
    by_id = {id(p): (g, o) for o in opts for g in o.param_groups for p in g["params"]}
    ok = sum(len(g["params"]) for o in opts for g in o.param_groups) == len(list(m.parameters())) == len(by_id)
    for n, p in m.named_parameters():
        g, _ = by_id[id(p)]
        if n in m.names:
            ml = want.get(kind_of(n), 2.0)
            ok &= len(g["params"]) == 1 and g["base_lr"] == g["lr0"] * ml and math.isclose(g["base_lr"] * g["weight_decay"], g["lr0"] * g["wd0"])
        else:
            ok &= "lr0" not in g and g["base_lr"] in (2e-3,)
    say("frozen: every tracked tensor alone in a group, base_lr = lr0 m, lr x wd unchanged; the rest untouched",
        ok and len(m.names) == len([p for g in base_opts[0].param_groups for p in g["params"]]) + 2,
        f"{len(m.names)} tracked tensors ({sum(kind_of(n) not in ('tokens', 'table') for n in m.names)} Muon matrices)")

    # 3. the flat layout's sums equal the equations per tensor, written out directly in float64
    m = _model(measure_only=True)
    opts = m.make_optimizers("muon", 2e-3)
    tr = [p for n, p in m.named_parameters() if n in m.names]
    Ws, Gs = [], []
    for _ in range(4):
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"]
        m.loss(x[:, :-1], x[:, 1:])[0].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        Ws.append([p.detach().double().clone() for p in tr])
        Gs.append([p.grad.double().clone() for p in tr])
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
    dot = lambda G, A, B: torch.stack([(g * (a - b)).sum() for g, a, b in zip(G, A, B)])
    e3, e4 = dot(Gs[2], Ws[1], Ws[2]), dot(Gs[3], Ws[2], Ws[3])
    q3, q4 = dot(Gs[1], Ws[0], Ws[1]) - dot(Gs[2], Ws[0], Ws[1]), e3 - dot(Gs[3], Ws[1], Ws[2])
    want = torch.stack((e3 + e4, q3 + q4))
    err = ((m.opt.cum.double() - want).abs().max() / want.abs().max()).item()
    err_e = ((m.opt.eprev.double() - e4).abs().max() / e4.abs().max()).item()
    odd = [torch.nn.Parameter(torch.randn(*s)) for s in ((3, 5), (7, 2), (4, 4))]
    o2 = EchoMuon([{"params": [p], "base_lr": 1e-2} for p in odd], tracked=odd, others=[], everything=odd, units=[0, 1, 2],
                  lr=1e-2)
    for p in odd:
        p.grad = torch.randn_like(p)
    o2.snap.normal_()
    o2.dprev.normal_()
    e, b, *_ = o2.measure()
    sn, dp = o2.snap.split([p.numel() for p in odd]), o2.dprev.split([p.numel() for p in odd])
    err_odd = max((e - torch.stack([(p.grad.view(-1) * (s - p.view(-1))).sum() for p, s in zip(odd, sn)])).abs().max().item(),
                  (b - torch.stack([(p.grad.view(-1) * d).sum() for p, d in zip(odd, dp)])).abs().max().item())
    say("e, b, q per tensor from the flat buffers equal the equations (1M model, and odd shapes with no common row)",
        err < 1e-4 and err_e < 1e-4 and err_odd < 1e-5 and o2.C == 1,
        f"relative error {err:.1e} (sums of e and q), {err_e:.1e} (e); odd shapes {err_odd:.1e}; row width {m.opt.C} at 1M")

    # 4. accounting closes on a fixed batch (CPU stand-in for Gate B a): sum (e + q/2) = the training-loss drop
    m = _model(measure_only=True)
    opts = m.make_optimizers("muon", 1e-3)
    losses = _train(m, opts, x, 30, clip=False)
    est = (m.opt.cum[0] + m.opt.cum[1] / 2).sum().item()
    say("accounting: sum over tracked tensors of (e + q/2), steps 3-30, within 0.8-1.25x the loss drop on a fixed batch",
        0.8 <= est / (losses[1] - losses[-1]) <= 1.25, f"estimate {est:.4f}, real drop {losses[1] - losses[-1]:.4f}")

    # 5. rate 0: the measuring work runs; weights and every statistic stay bitwise
    m = _model()
    opts = m.make_optimizers("muon", 2e-3)
    _train(m, opts, x, 6)
    o = m.opt
    keys = ("snap", "dprev", "eprev", "nprev", "P", "K", "n", "m", "mt", "cum", "acc", "clipped")
    before = [p.detach().clone() for p in m.parameters()], {k: getattr(o, k).clone() for k in keys}, (o.t, o.changed, o.last, len(o.blocks))
    calls, real = [], o.measure
    o.measure = lambda: calls.append(1) or real()
    _train(m, opts, x, 1, factor=0.0)
    o.measure = real
    same = (all(torch.equal(p, w) for p, w in zip(m.parameters(), before[0]))
            and all(torch.equal(getattr(o, k), v) for k, v in before[1].items()) and (o.t, o.changed, o.last, len(o.blocks)) == before[2])
    say("rate 0: echoes measured (overhead charged); weights and all statistics bitwise unchanged", same and calls == [1])

    # 6. no host sync in a step that does not rebalance: .item(), .tolist(), bool(), float() raise inside step()
    banned = ("item", "tolist", "__bool__", "__float__", "__int__", "cpu")
    saved = {k: getattr(torch.Tensor, k) for k in banned}

    def trap(k):
        def f(*a, **kw):
            raise RuntimeError(f"host sync: Tensor.{k}")
        return f
    real_step, err = EchoMuon.step, None

    def guarded(self, closure=None):
        for k in banned:
            setattr(torch.Tensor, k, trap(k))
        try:
            return real_step(self, closure)
        finally:
            for k, v in saved.items():
                setattr(torch.Tensor, k, v)
    EchoMuon.step = guarded
    try:
        m = _model()
        _train(m, m.make_optimizers("muon", 2e-3), x, 4)
    except RuntimeError as ex:
        err = str(ex)
    EchoMuon.step = real_step
    say("no host sync per step (measure, record, Muon)", err is None, err or "4 steps with syncs trapped")

    # 7. the controller's arithmetic: total shaking conserved, multipliers move towards slope / curvature
    o = EchoMuon([{"params": [p], "base_lr": 1e-2} for p in odd], tracked=odd, others=[], everything=odd, units=[0, 1, 2], lr=1e-2)
    o.P.copy_(torch.tensor([1.0, 2.0, 4.0]) * 0.1)
    o.K.copy_(torch.tensor([1.0, 1.0, 1.0]) * 0.1)
    o.n.fill_(1000.0)
    o.t, o.t_warm = 400, 0
    n, P, K = o.stats()
    C0 = (o.m ** 2 * K / 2).sum().item()
    o.control(1.0)
    C1 = (o.m ** 2 * K / 2).sum().item()
    moved = o.m.tolist()
    o.P.fill_(-0.1)
    o.t = 500
    o.control(1.0)
    say("controller: sum C conserved, m ordered as P/K, lr and wd written, r_med <= 0 changes nothing",
        abs(C1 / C0 - 1) < 1e-9 and moved[0] < moved[1] < moved[2] and o.m.tolist() == moved
        and math.isclose(o.groups[2]["base_lr"], 1e-2 * moved[2]) and math.isclose(o.groups[2]["weight_decay"], 0.1 / moved[2]),
        f"m {[round(v, 3) for v in moved]}")

    # 8. toy: K ratio near 10; the controller moves towards slope / curvature and beats equal multipliers 5 of 5
    #    (seed 9 picks equal multipliers' best rate; seeds 0-4 test). K measures a <d1, d2>: below a where steps
    #    turn more often, so "near 10" is 0.5-2x.
    rate = min((1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2), key=lambda lr: _toy(9, lr, False)[0])
    ratios, wins, rows, toward = [], 0, [], []
    for seed in range(5):
        l0, o0 = _toy(seed, rate, False)
        l1, o1 = _toy(seed, rate, True)
        _, P0, K0 = o0.stats()
        ratios.append((K0[0] / K0[1]).item())
        toward.append((o1.m[1] / o1.m[0]).item() > 1 and (P0[1] / K0[1] / (P0[0] / K0[0])).item() > 1)
        wins += l1 < l0
        rows.append(f"{l0:.3g}/{l1:.3g} m {o1.m[0]:.2f},{o1.m[1]:.2f}")
    say("toy: measured K1/K2 within 0.5-2x of the curvature ratio 10 (5 seeds, measure-only)",
        all(5 <= v <= 20 for v in ratios), f"{[round(v, 2) for v in ratios]}")
    say("toy: the controller raises m2/m1 where P/K is higher (towards slope over curvature, 5 of 5)", all(toward))
    say(f"toy: the controller ends lower than equal multipliers at their best rate {rate} (5 of 5)", wins == 5,
        f"{wins} of 5; loss equal/echo, final m: {'; '.join(rows)}")

    # 9. logging: a harness-like run with probes at every 5% mark feeds the gate analysis and the frozen controls
    m = _model(measure_only=True)
    opts = m.make_optimizers("muon", 2e-3)
    steps, curve, probes = 400, [], []
    held = torch.randint(0, 4096, (4, 65))
    for step in range(steps):
        done = step / steps
        _train(m, opts, torch.randint(0, 4096, (4, 65)), 1, factor=min(1.0, (step + 1) / 8) * 0.5 * (1 + math.cos(math.pi * done)))
        if (step + 1) % (steps // 20) == 0:
            with torch.no_grad():
                curve.append([(step + 1) * 256, m.loss(held[:, :-1], held[:, 1:])[0].item(), 30.0 * len(curve) + 30.0])
            probes.append({"step": step + 1, **m.probe()})
    run = {"config": {"seconds": 600, "args": {"measure_only": True}}, "curve": curve, "probes": probes, "steps": steps,
           "tokens": steps * 256, "tokens_per_s": 1000}
    verdict, lines = gate_verdict(run, {"tokens_per_s": 1010}, window=100)
    fr = multipliers_of(run, three=True)
    say("logging: 20 probes, every 50-step block once, gate analysis and frozen multipliers run from them",
        len(at_marks(run)) == 20 and [b[0] for p in probes for b in p["blocks"]] == list(range(50, steps + 1, 50))
        and len(lines) >= 6 and fr == {"tokens.weight": 1.0, "table": 1.0, "muon": 1.0},
        f"toy verdict '{verdict}'; " + lines[0][:90])

    # 10. memory at 10M: the new state is two float32 copies of the tracked tensors
    big = _model("10m", measure_only=True)
    opts = big.make_optimizers("muon", 2e-3)
    _train(big, opts, x[:2], 2)
    mb = (big.opt.snap.nbytes + big.opt.dprev.nbytes) / 2**20
    n_tr = sum(p.numel() for n, p in big.named_parameters() if n in big.names)
    say("10M: persistent state = 2 float32 copies of the tracked tensors (+ the step's copies of W, G, d1)",
        mb == 2 * n_tr * 4 / 2**20, f"{mb:.0f} MB for {len(big.names)} tensors, {n_tr / 1e6:.1f}M numbers, row width {big.opt.C}")
    print(f"{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == "__main__":
    if sys.argv[1:] == ["gate"]:
        gate()
    else:
        sys.exit(0 if checks() else 1)
