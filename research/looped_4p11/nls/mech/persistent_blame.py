"""Trail Gain: persistence-aimed Muon (module "persistent_blame"; the "add those two too" design, problem 2).

The model is the recipe unchanged; only the step of every Muon matrix changes (the AdamW groups are untouched).
For each Muon matrix W (m x n), r = min(m, n), at step t:
    1. dW = W - MuonStep(W)                 torch.optim.Muon's own step (with its small weight-decay part), L = ||dW||
    2. D  = sqrt(r) dW / L                  the whitened step: singular values about 1
    3. T  = beta T + (1 - beta) D,  That = T / (1 - beta^t)                  the trail (about 1/(1-beta) steps)
    4. P  = That' That'^T  (m <= n)  or  That'^T That'  (m > n),  That' = the trail BEFORE today's step
       P along a direction = (net travel / path length)^2 there: 1 = all kept, about 0.04 = noise
    5. U  = dW + kappa P dW  (m <= n)  or  dW + kappa dW P  (m > n)          re-aim towards kept directions
    6. W <- W - (L / ||U||) U                                                Muon's step length, new allocation
At t = 1, P = 0: plain Muon. Control S ("replay"): U = dW + kappa (L / sqrt(r)) That', restored to length L.

    args:  rule  "gain" (K, default) | "replay" (control S) | "off" (base.optimizers exactly)
           kappa (2.0; 0 = keep the trail and log it, but take Muon's step unchanged: gate B)
           beta  (0.998, about 500 steps)
    probe: at the harness's 25%, 55% and 85% marks, per Muon matrix: C (share of P's trace in its top 10% of
           directions), top_med (top / median eigenvalue), R_prev (the previous mark's top-10% directions: their mean
           v'Pv now, against an average direction), eigenvalue deciles; and the medians over matrices.
    CPU checks:  CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/persistent_blame.py
    rules:       python -P research/nls/mech/persistent_blame.py report    (gate and full-test verdicts)
"""
import copy
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402


def kept(H):
    """P = the kept-travel matrix of a (bias-corrected) trail H, on the small side (r x r)."""
    return H @ H.mT if H.shape[0] <= H.shape[1] else H.mT @ H


class TrailMuon(torch.optim.Muon):
    """torch.optim.Muon, then steps 1 to 6 of the module docstring on each matrix."""
    def __init__(self, params, rule="gain", kappa=2.0, beta=0.998, **kw):
        super().__init__(params, **kw)
        self.rule, self.kappa, self.beta = rule, kappa, beta

    def trail(self, p):
        st = self.state[p]
        return st["trail"] / (1 - self.beta ** max(1, st["trail_t"]))   # zero before the first step

    @torch.no_grad()
    def step(self, closure=None):
        # Rate 0: the harness fixes the step count by TIMING rate-0 passes, so they must do the rule's full work
        # (else the overhead is never charged at equal wall-clock). dW is then exactly 0: weights stay bitwise
        # unchanged, and the trail and its counter are left as they are.
        ps = [(p, bool(g["lr"])) for g in self.param_groups for p in g["params"] if p.grad is not None]
        old = [p.clone() for p, _ in ps]
        loss = super().step(closure)
        for (p, live), w in zip(ps, old):
            st = self.state[p]
            if "trail" not in st:
                st["trail"], st["trail_t"] = torch.zeros_like(p), 0
            dW = w - p                                       # 1
            L, r = dW.norm(), min(p.shape)
            if self.kappa:                                   # at t = 1 the trail is 0, so U = dW: plain Muon
                H = self.trail(p)                            # the trail before today's step
                if self.rule == "gain":                      # 4-5
                    P = kept(H)
                    U = dW + self.kappa * (P @ dW if p.shape[0] <= p.shape[1] else dW @ P)
                else:                                        # control S: replay the slow average
                    U = dW + (self.kappa / math.sqrt(r)) * L * H
                p.copy_(w.sub_(U * (L / U.norm().clamp_min(1e-30))))      # 6
            st["trail"].lerp_(dW * (math.sqrt(r) / L.clamp_min(1e-30)), (1 - self.beta) * live)   # 2-3
            st["trail_t"] += live
        return loss


def structure(P, prev=None):
    """Gate B numbers for one P: C, top/median eigenvalue, R against an earlier mark's top-10% eigenvectors `prev`
    (None without one); also returns this mark's top-10% eigenvectors and all eigenvalues (ascending)."""
    P = P.double()
    ev, V = torch.linalg.eigh(P)
    r = len(ev)
    k = max(1, round(0.1 * r))
    C = (ev[-k:].sum() / ev.sum()).item()
    ratio = (ev[-1] / ev.median().clamp_min(1e-12)).item()
    R = None if prev is None else ((prev * (P @ prev)).sum(0).mean() / (P.trace() / r)).item()
    return C, ratio, R, V[:, -k:], ev


MARKS = (5, 11, 17)   # of the harness's 20 progress marks: 25%, 55%, 85%


class Model(base.Model):
    def __init__(self, c, rule="gain", kappa=2.0, beta=0.998):
        assert rule in ("gain", "replay", "off"), rule
        super().__init__(c, rule=rule, kappa=kappa, beta=beta)
        self.opt, self.at, self.top = None, (0, 0.0), {}

    def make_optimizers(self, kind, lr):
        opts = base.optimizers(self, kind, lr)
        if self.args["rule"] == "off":
            return opts
        assert kind == "muon", "Trail Gain changes Muon's step: needs muon=true"
        i = next(i for i, o in enumerate(opts) if isinstance(o, torch.optim.Muon))
        opts[i] = self.opt = TrailMuon(opts[i].param_groups, **self.args)   # the same groups, "base_lr" kept
        return opts

    def before_step(self, idx, step, share):
        self.at = (step, share)

    @torch.no_grad()
    def probe(self):
        step, share = self.at
        mark = round(20 * (step + 1) * share / step) if share else 0   # step / share = the run's step count
        if self.opt is None or mark not in MARKS:
            return {}
        out = {}
        for name, p in self.named_parameters():
            if not self.opt.state.get(p, {}).get("trail_t"):
                continue
            C, ratio, R, self.top[name], ev = structure(kept(self.opt.trail(p)), self.top.get(name))
            out[name] = {"C": round(C, 4), "top_med": round(ratio, 2), "R_prev": None if R is None else round(R, 3),
                         "deciles": [round(v, 5) for v in torch.quantile(ev, torch.linspace(0, 1, 11, dtype=ev.dtype,
                                                                                              device=ev.device)).tolist()]}
        med = lambda key: statistics.median(vals) if (vals := [v[key] for v in out.values() if v[key] is not None]) else None
        return {"mark": mark, **{key: med(key) for key in ("C", "top_med", "R_prev")}, "matrices": out}


# ---------------------------------------------------------------- verdicts from the run log
RECIPE = {"muon": True, "rope": True, "qknorm": True, "swiglu": True, "engram": True}


def report():
    sys.path.insert(0, str(base.RESEARCH / "nls"))
    import nls_lab
    mean = statistics.mean
    rows = nls_lab.records()
    arg = lambda r: {"rule": "gain", "kappa": 2.0, "beta": 0.998, **r["config"].get("args", {})}
    mine = lambda name: [r for r in rows if r["name"] == name and r["config"].get("mech") == "persistent_blame"]

    def plain(r, extra, wall):   # the recipe itself (shared baselines, or rule off), any lr and seed, `wall` s of training
        c = {k: v for k, v in r["config"].items() if k not in ("seed", "lr", "seconds", "rounds")}
        if c.get("mech") == "persistent_blame" and arg(r)["rule"] == "off":
            c.pop("mech"), c.pop("args")
        took = r["config"].get("seconds") or r["seconds"]   # a rounds run (steps fixed from a seed-0 speed): measured
        return nls_lab.label(c) == nls_lab.label({**RECIPE, **extra}) and abs(took / wall - 1) < 0.25

    # Overhead: from throughput over the whole run. Step counts come from a 5-step timing sample and jitter by about
    # 7% between identical runs (5,046 to 5,435), far more than the 3% allowed.
    slower = lambda a, b: 1 - a["tokens_per_s"] / b["tokens_per_s"]
    B = {(r["config"].get("lr"), r["config"].get("seed", 0)): r for r in rows if plain(r, {}, 600)}
    gate = mine("persistent_blame_gate")
    g = next((r for r in reversed(gate) if arg(r)["rule"] != "off"), None)
    if g:
        at = {p["mark"]: p for p in g["probes"] if "mark" in p}
        C, T, R = [at[m]["C"] for m in (5, 11)], [at[m]["top_med"] for m in (5, 11)], [at[m]["R_prev"] for m in (11, 17)]
        ok = min(C) >= 0.30 and min(T) >= 5 and min(R) >= 2
        print(f"gate B (medians over Muon matrices at 25% / 55%): C {C}, top/median {T}, R {R} -> "
              + ("GO" if ok else "KILL: no lasting structure to act on"))
        ref = B.get((g["config"].get("lr"), 0))
        if ref:
            print(f"gate: throughput {slower(g, ref):+.1%} against the recipe at the same rate (the trail alone)")

    def arms(rs):
        out = {}
        for r in rs:
            a = arg(r)
            out.setdefault((a["rule"], a["kappa"], r["config"]["lr"]), {})[r["config"].get("seed", 0)] = r
        return out

    # Every arm is judged against the recipe at ITS best rate (seed 0), not at the arm's own rate: a gain that only
    # mimics a higher rate, or that rescues a rate too high for the recipe, must not count.
    # Coordinator (17 Nov): the shared recipe rate is 0.008 (0.008 and 0.016 tied within 0.0011 per letter in the
    # learning-rate check; base_text_recipe runs seeds 0-2 there). Prefer the rate with the most seeds, then the best.
    lr_b = max((lr for lr, s in B if s == 0), key=lambda lr: (sum(1 for l2, _ in B if l2 == lr), -B[(lr, 0)]["per_letter"]), default=None)
    text = arms(r for r in mine("persistent_blame_full") if "mix" not in r["config"])
    S = {a: by for a, by in text.items() if a[0] == "replay"}
    print(f"recipe B: best rate {lr_b} (seed 0) of {sorted({lr for lr, s in B if s == 0})}")
    for (rule, kappa, lr), by in sorted(text.items()):
        seeds = [s for s in sorted(by) if (lr_b, s) in B]
        if not seeds:
            print(f"full {rule} kappa={kappa} lr={lr}: no recipe baseline for its seeds yet")
            continue
        gain = [B[(lr_b, s)]["per_letter"] - by[s]["per_letter"] for s in seeds]
        lost = mean(slower(by[s], B[(lr_b, s)]) for s in seeds)
        r0 = by.get(0)
        print(f"full {rule} kappa={kappa} lr={lr}: seeds {seeds}, gain per letter vs B at {lr_b} {[round(x, 4) for x in gain]}, "
              f"mean {mean(gain):+.4f}, throughput lost {lost:+.1%}"
              + (f"; seeds 1-2 at rounds={round(600 * r0['tokens_per_s'] / (r0['tokens'] / r0['steps']))}" if r0 else ""))
        if rule == "replay":
            continue
        if seeds == [0] and mean(gain) < 0.002:
            print("  screen: KILL for this arm (seed 0 gain under 0.002)")
        elif len(seeds) >= 3:
            # S on the seeds it ran (only seed 0 if it lost to B there, as the design allows), paired with K's
            vs = [(len(c), mean(Sb[s]["per_letter"] - by[s]["per_letter"] for s in c), c)
                  for Sb in S.values() if (c := [s for s in seeds if s in Sb])]
            _, d, c = max(vs, key=lambda v: (v[0], -v[1])) if vs else (0, None, [])
            beats_s = d is not None and d >= 0.002
            passed = min(gain) > 0 and mean(gain) >= 0.004 and beats_s and lost <= 0.03
            killed = mean(gain) < 0.002 or min(gain) < -0.002
            print("  " + ("PASS" if passed else "KILL" if killed else "TIE (stop)" if mean(gain) < 0.004 else "no pass")
                  + (f"; vs the best S on seeds {c}: {d:+.4f}" if d is not None else "; S not run")
                  + ("" if beats_s or d is None else ": the new use adds nothing over replaying a slow average"))

    Bm = {(r["config"].get("lr"), r["config"].get("seed", 0)): r for r in rows
          if plain(r, {"ctx": 512, "mix": {"facts": 0.1}}, 1200)}
    recall = lambda r, lv: mean(v for k, v in r["evals"]["facts"].items() if k.startswith("forward") and k.endswith(f"level {lv}"))
    for (rule, kappa, lr), by in sorted(arms(r for r in mine("persistent_blame_full") if "mix" in r["config"]).items()):
        seeds = [s for s in sorted(by) if (lr, s) in Bm]
        if seeds:
            d = {lv: mean(recall(by[s], lv) - recall(Bm[(lr, s)], lv) for s in seeds) for lv in (1, 2, 4, 16, 30, 100)}
            print(f"facts guard {rule} kappa={kappa} lr={lr} seeds {seeds}: recall vs B by exposures "
                  f"{ {lv: round(100 * v, 1) for lv, v in d.items()} } points -> "
                  + ("OK" if min(d.values()) >= -0.03 else "FAIL (more than 3 points below B)"))


# ---------------------------------------------------------------- CPU checks
def _model(rule="gain", kappa=2.0, beta=0.998, size="1m", seed=0):
    torch.manual_seed(seed)
    return base.make(Model, size, device="cpu", vocab=4096, context=64, modern=False, rope=True, qknorm=True,
                     swiglu=True, engram=(1,), rule=rule, kappa=kappa, beta=beta)


def _train(m, opts, x, steps):
    losses = []
    for _ in range(steps):
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"]
        loss, _ = m.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return losses


def _reference(W, grads, lr, wd, rule, kappa, beta, mom=0.95):
    """Muon and the design's steps 1-6 written out directly (float64), for a fixed sequence of gradients."""
    from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, EPS, _zeropower_via_newtonschulz
    W, buf, T = W.clone(), torch.zeros_like(W), torch.zeros_like(W)
    m, n = W.shape
    r = min(m, n)
    for t, G in enumerate(grads):
        buf = buf.lerp(G, 1 - mom)
        O = _zeropower_via_newtonschulz(G.lerp(buf, mom), (DEFAULT_A, DEFAULT_B, DEFAULT_C), 5, EPS).double()
        dW = lr * wd * W + lr * 0.2 * math.sqrt(max(m, n)) * O
        L = dW.norm()
        H = T / (1 - beta ** t) if t else torch.zeros_like(W)
        P = H @ H.T if m <= n else H.T @ H
        if rule == "gain":
            U = dW + kappa * (P @ dW if m <= n else dW @ P)
        else:
            U = dW + kappa * L / math.sqrt(r) * H
        W = W - L / U.norm() * U
        T = beta * T + (1 - beta) * math.sqrt(r) * dW / L
    return W


def _toy(kappa, seed, lr, steps=300, sigma=1.0):
    """64 x 64, loss 0.5 ||W - W*||^2 with W* of rank 4 (4 persistent directions), gradient = the true one + noise;
    the rate decays to zero by cosine, as in the harness."""
    g = torch.Generator().manual_seed(seed)
    Q1, Q2 = torch.linalg.qr(torch.randn(64, 4, generator=g))[0], torch.linalg.qr(torch.randn(64, 4, generator=g))[0]
    target = 3 * Q1 @ Q2.T
    W = torch.nn.Parameter(torch.zeros(64, 64))
    opt = TrailMuon([W], rule="gain", kappa=kappa, beta=0.998, lr=lr, weight_decay=0.0)
    for t in range(steps):
        opt.param_groups[0]["lr"] = lr * 0.5 * (1 + math.cos(math.pi * t / steps))
        W.grad = (W.detach() - target) + sigma * torch.randn(64, 64, generator=g)
        opt.step()
    return 0.5 * (W.detach() - target).square().sum().item(), opt, W, Q1


def checks():
    results = []

    def say(name, ok, detail=""):
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")

    torch.manual_seed(0)
    x = torch.randint(0, 4096, (4, 65))

    # 1. rule off = base.optimizers; kappa 0 (trail kept and logged) = torch.optim.Muon: 5 steps, bitwise
    ref = _model("off")
    _train(ref, base.optimizers(ref, "muon", 2e-3), x, 5)
    for rule, kappa in (("off", 2.0), ("gain", 0.0)):
        m = _model(rule, kappa)
        opts = m.make_optimizers("muon", 2e-3)
        _train(m, opts, x, 5)
        same = all(torch.equal(a, b) for a, b in zip(m.parameters(), ref.parameters()))
        say(f"rule={rule} kappa={kappa}: 5 steps bitwise equal to base.optimizers (torch Muon + AdamW)", same)
    muon = [p for g in m.opt.param_groups for p in g["params"]]
    trails = [m.opt.state[p]["trail"] for p in muon]
    say("state: one trail buffer per Muon matrix, same shape, nothing else new",
        all(t.shape == p.shape for t, p in zip(trails, muon))
        and all(set(m.opt.state[p]) == {"momentum_buffer", "trail", "trail_t"} for p in muon)
        and all(g["base_lr"] for o in opts for g in o.param_groups), f"{len(muon)} matrices")

    # 2. the design's equations: wide and tall matrices, gain and replay, against a direct float64 version
    for shape in ((12, 20), (20, 12)):
        for rule in ("gain", "replay"):
            g = torch.Generator().manual_seed(1)
            W0 = torch.randn(*shape, generator=g, dtype=torch.float64) * 0.1
            grads = [torch.randn(*shape, generator=g, dtype=torch.float64) + 0.5 for _ in range(6)]   # partly persistent
            W = torch.nn.Parameter(W0.clone())
            opt = TrailMuon([W], rule=rule, kappa=2.0, beta=0.9, lr=0.01, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
            for G in grads:
                W.grad = G
                opt.step()
            want = _reference(W0, grads, 0.01, 0.1, rule, 2.0, 0.9)
            err = ((W.detach() - want).norm() / (want - W0).norm()).item()
            plain = _reference(W0, grads, 0.01, 0.1, rule, 0.0, 0.9)
            moved = ((want - plain).norm() / (plain - W0).norm()).item()
            say(f"{rule} {shape[0]}x{shape[1]}: 6 steps equal the design's equations", err < 1e-9 and moved > 1e-2,
                f"relative error {err:.1e} (the rule moves the weights {moved:.1%} away from plain Muon)")

    # 3. kappa 2 on the 1M model: each matrix's step has Muon's length, in a different direction
    m = _model("gain", 2.0)
    opts = m.make_optimizers("muon", 2e-3)
    _train(m, opts, x, 3)
    m.loss(x[:, :-1], x[:, 1:])[0].backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    muon = [p for g in m.opt.param_groups for p in g["params"]]
    w0 = [p.detach().clone() for p in muon]
    saved = {p: copy.deepcopy(m.opt.state[p]) for p in muon}
    m.opt.step()
    step_k = [w - p.detach() for w, p in zip(w0, muon)]
    for p, w in zip(muon, w0):
        p.data.copy_(w)
        m.opt.state[p] = copy.deepcopy(saved[p])
    m.opt.kappa = 0.0
    m.opt.step()
    step_m = [w - p.detach() for w, p in zip(w0, muon)]
    rel = max(abs(a.norm() / b.norm() - 1).item() for a, b in zip(step_k, step_m))
    turn = min((a - b).norm().item() / b.norm().item() for a, b in zip(step_k, step_m))
    say("kappa=2: every Muon matrix's step length equals Muon's (relative difference under 1e-5)", rel < 1e-5 and turn > 1e-3,
        f"largest length difference {rel:.1e}; smallest change of direction {turn:.1%}")

    # 3b. rate 0 (the passes the harness times to fix the step count): the rule's full work runs, nothing moves
    global kept
    calls, real = [], kept
    kept = lambda H: calls.append(1) or real(H)
    m.opt.kappa = 2.0
    before = [(p.detach().clone(), m.opt.state[p]["trail"].clone(), m.opt.state[p]["trail_t"]) for p in muon]
    m.loss(x[:, :-1], x[:, 1:])[0].backward()
    for g in m.opt.param_groups:
        g["lr"] = 0.0
    m.opt.step()
    kept = real
    same = all(torch.equal(p, w) and torch.equal(m.opt.state[p]["trail"], tr) and m.opt.state[p]["trail_t"] == n
               for p, (w, tr, n) in zip(muon, before))
    say("rate 0: the gain is computed for every matrix (overhead is timed) and weights, trail and counter stay bitwise",
        same and len(calls) == len(muon), f"{len(calls)} of {len(muon)} matrices")

    # 4. toy: 4 persistent directions + noise, at plain Muon's best rate of a sweep (seed 9, not one of the test seeds).
    #    P (kappa 0) singles out exactly the planted directions; kappa 2 ends lower than Muon. (Above Muon's best rate,
    #    where noise drift dominates, kappa 2 ties or loses: the boost is not free.)
    rate = min((0.005, 0.01, 0.02, 0.04), key=lambda lr: _toy(0.0, 9, lr)[0])
    wins, found, losses = 0, [], []
    for seed in range(5):
        lm, opt, W, Q1 = _toy(0.0, seed, rate)
        lk = _toy(2.0, seed, rate)[0]
        ev, V = torch.linalg.eigh(kept(opt.trail(W)))
        found.append(ev[-4].item() > 5 * ev.median().item() and (Q1.T @ V[:, -4:]).square().sum().item() / 4 > 0.9)
        wins += lk < lm
        losses.append(f"{lm:.2f}/{lk:.2f}")
    say("toy 64x64: P's top 4 eigenvalues exceed 5x its median and are the planted directions (5 seeds)", all(found),
        f"seed 4: eigenvalues {[round(v, 3) for v in ev[-6:].flip(0).tolist()]}, median {ev.median():.4f}, "
        f"{int((ev > 5 * ev.median()).sum())} above 5x median")
    say(f"toy 64x64: kappa 2 beats plain Muon after 300 steps at Muon's best rate {rate} (5 of 5 seeds)", wins == 5,
        f"loss Muon/kappa 2: {', '.join(losses)}")

    # 4b. gate B's null: pure-noise gradients, the real beta and about the real run's 5,000 steps (marks 25% / 55%),
    #     on a 1:3 matrix like most at 10M (on square ones C and top/median sit near the bar from noise alone; R decides)
    gn = torch.Generator().manual_seed(3)
    Wn = torch.nn.Parameter(torch.zeros(32, 96))
    opt_n = TrailMuon([Wn], kappa=0.0, beta=0.998, lr=0.01, weight_decay=0.0)
    gate, prev = [], None
    for t in range(5000):
        Wn.grad = torch.randn(32, 96, generator=gn)
        opt_n.step()
        if t + 1 in (1250, 2750):
            C, ratio, Rn, prev, _ = structure(kept(opt_n.trail(Wn)), prev)
            gate.append((round(C, 3), round(ratio, 2), Rn and round(Rn, 2)))
    say("gate B kills pure noise: C < 0.30, top/median < 5 and R < 2", all(c < 0.3 and q < 5 for c, q, _ in gate)
        and gate[1][2] < 2, f"(C, top/median, R) at 25% / 55%: {gate}")

    # 5. a few training steps lower the loss, no NaN, for K and S; gate-B probes appear at 25 / 55 / 85%
    for rule in ("gain", "replay"):
        m = _model(rule, 2.0)
        opts = m.make_optimizers("muon", 2e-3)
        logs, losses = [], []
        steps = 40
        marks = {round(steps * f / 20) for f in range(1, 21)}
        for step in range(steps):
            m.before_step(x[:, :-1], step, step / steps)
            losses += _train(m, opts, x, 1)
            if step + 1 in marks and (p := m.probe()):
                logs.append(p)
        finite = all(torch.isfinite(p).all() for p in m.parameters()) and all(math.isfinite(v) for v in losses)
        say(f"rule={rule}: 40 steps lower the loss, no NaN", finite and losses[-1] < losses[0] - 0.5,
            f"{losses[0]:.3f} -> {losses[-1]:.3f}")
        if rule == "gain":
            ok = ([p["mark"] for p in logs] == list(MARKS) and logs[0]["R_prev"] is None
                  and all(math.isfinite(p[k]) for p in logs for k in ("C", "top_med")) and logs[1]["R_prev"] is not None
                  and len(logs[2]["matrices"]) == len(muon))
            say("probes: C, top/median, R and deciles per matrix at marks 5, 11, 17 of 20", ok,
                f"medians at 25%: C {logs[0]['C']:.3f}, top/median {logs[0]['top_med']:.1f}; R at 55% {logs[1]['R_prev']:.2f}")

    # 6. memory at 10M after one real step: the new state is exactly one float32 copy of the Muon matrices
    big = _model("gain", 2.0, size="10m")
    opts = big.make_optimizers("muon", 2e-3)
    _train(big, opts, x[:2], 1)
    muon = [p for g in big.opt.param_groups for p in g["params"]]
    mb = sum(big.opt.state[p]["trail"].nbytes for p in muon) / 2**20
    want = sum(p.numel() for p in muon) * 4 / 2**20
    say("10M: trail state = one float32 copy of the Muon matrices (the per-step weight copy is the same size)",
        mb == want and mb < 45, f"{mb:.1f} MB for {len(muon)} matrices (the design estimated under 40 MB)")
    print(f"{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        sys.exit(0 if checks() else 1)
