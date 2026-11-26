"""I15 Sameness Heads (research/nls/invent/shortlist.md).

Every position gets a 32-number situation tag phi_t = W RMSNorm(x_t), read from the stream in front of the last
block. The tag is the kernel of an in-context lookup, "what came next the last times I was in a situation like
this": r_t = sum_{j<t} K(t,j) E[x_{j+1}] / (1 + sum_j K), K = exp(-|phi_t - phi_j|^2 / tau), written as ONE
single-head causal attention call with a sink slot. E is the tied piece table, detached and RMS-normalised per row
(so the gain g lives at O(1) under AdamW). It is added in front of the last block behind a gate:
    x_t += g * sigmoid(u . RMSNorm(x_t) + a * log(1 + sum K) + b) * r_t
The sameness rule (beta > 0) trains the tag so that tag distance matches how different the futures are: on a
stride-4 grid, with s_t = sqrt(P_t) R (P = the model's own next-piece odds, detached; R frozen random V x 64 / 8,
so |s_t - s_j|^2 ~ 2 x squared Hellinger) and same(t,j) = [x_{t+1} == x_{j+1}]:
    target = |s_t - s_j|^2 + gamma * stopgrad D(t+1, j+1)
    L_same = mean over pairs j < t of  same * (D - target)^2 + (1 - same) * relu(|s_t - s_j|^2 - D)^2
beta = 0 keeps the same head, trained only by the next-piece loss (the plain learned cache of the gate).

Source: the gate's automaton windows (a fresh random machine per window) and evaluate() = total-variation distance
between the model's next-piece odds and the true ones over the last third of each window, plus a real-text
"second sighting" score.

    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/sameness.py        every CPU check
    python -P research/nls/mech/sameness.py next                           (CPU, after each stage) picks tau, judges
                                                                           the gate / full test, writes the next stage
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import base  # noqa: E402

TAG, SKETCH, GAMMA, STRIDE = 32, 64, 0.8, 4


def sqdist(a):
    """(b, n, d) -> (b, n, n) squared distances, by differences (exact in float32 even where TF32 is on)."""
    return (a[:, :, None] - a[:, None]).square().sum(-1)


def sameness_loss(phi, s, y, grid):
    """phi (b, t, TAG) tags; s (b, g, SKETCH) prediction sketches on the grid; y (b, t) next pieces."""
    now = sqdist(s)
    d = sqdist(phi[:, grid])
    d_next = sqdist(phi[:, grid + 1].detach())
    nxt = y[:, grid]
    same = nxt[:, :, None] == nxt[:, None, :]
    cost = torch.where(same, (d - now - GAMMA * d_next).square(), F.relu(now - d).square())
    pairs = torch.ones(len(grid), len(grid), dtype=torch.bool, device=phi.device).tril(-1)
    return cost[:, pairs].mean(), d[:, pairs].mean()


def _pad8(z):
    return F.pad(z, (0, -z.shape[-1] % 8))


class Model(base.Model):
    def __init__(self, c, tau=None, beta=0.1, gain=0.25):
        if tau is None:
            raise ValueError("sameness: no tau given; run `python -P research/nls/mech/sameness.py next` to pick it")
        super().__init__(c, tau=tau, beta=beta, gain=gain)
        assert c.vocab <= 8192, "the rule needs the full (positions x vocab) odds table: word-piece sizes up to 8,192"
        assert not (c.hourglass or c.gate or c.skips), "sameness supports the plain block stack only"
        self.tau, self.beta = float(tau), float(beta)
        w = c.width
        self.tag = nn.Linear(w, TAG, bias=False)   # 2-D: Muon in the recipe
        nn.init.normal_(self.tag.weight, std=0.01)
        self.same_u = nn.Parameter(torch.zeros(w))
        self.same_a = nn.Parameter(torch.zeros(()))
        self.same_b = nn.Parameter(torch.zeros(()))
        self.same_g = nn.Parameter(torch.tensor(float(gain)))
        self.register_buffer("sketch", torch.randn(c.vocab, SKETCH, generator=torch.Generator().manual_seed(0)) / 8)
        self.last = self.seen = None

    def read(self, x, idx):
        """The tag lookup: one causal attention call. Query t = [2 phi_t/tau, 1, |phi_t|^2/tau]; slot 0 is a sink
        (key [0, 0, 1], value [0, 1]); slot s >= 1 holds position s-1 (key [phi, -|phi|^2/tau, 0], value [E[x_s], 0]).
        q.k = |phi_t|^2/tau - D(t, s-1)/tau against |phi_t|^2/tau for the sink, so the weights are K / (1 + sum K)
        and the last output channel is w0 = 1 / (1 + sum K)."""
        w = x.shape[-1]
        with torch.autocast("cuda", enabled=False):
            n = F.rms_norm(x.float(), (w,))
            phi = self.tag(n)
            sq = phi.square().sum(-1, keepdim=True)
            one, zero = torch.ones_like(sq), torch.zeros_like(sq)
            q = torch.cat((2 * phi / self.tau, one, sq / self.tau), -1)
            k = torch.cat((phi, -sq / self.tau, zero), -1)
            k = torch.cat((torch.cat((torch.zeros_like(phi[:, :1]), zero[:, :1], one[:, :1]), -1), k[:, :-1]), 1)
            e = F.rms_norm(self.tokens.weight.detach()[idx[:, 1:]].float(), (w,))
            v = torch.cat((torch.cat((torch.zeros_like(n[:, :1]), one[:, :1]), -1), torch.cat((e, zero[:, 1:]), -1)), 1)
            o = F.scaled_dot_product_attention(_pad8(q)[:, None], _pad8(k)[:, None], _pad8(v)[:, None],
                                               is_causal=True, scale=1.0)[:, 0]
            r, w0 = o[..., :w], o[..., w:w + 1]
            evidence = -torch.log(w0.clamp_min(1e-12))
            gate = torch.sigmoid(n @ self.same_u[:, None] + self.same_a * evidence + self.same_b)
            x = x + self.same_g * gate * r
        return x, phi, torch.stack((gate.mean(), evidence.mean())).detach()

    def features(self, idx, tagged=False):
        """arch.GPT.features for the plain stack, with the tag lookup in front of the last block."""
        b, t = idx.shape
        last = len(self.blocks) - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            for i, block in enumerate(self.blocks):
                if str(i) in self.engram:
                    x = self.engram[str(i)](x, idx)
                if i == last:
                    x, phi, stats = self.read(x, idx)
                x = block(x, cos, sin)
            h = self.norm(x).to(torch.bfloat16)
        return (h, phi, stats) if tagged else h

    def loss(self, idx, y):
        f = self.compiled_features if self.training and self.compiled_features is not None else self.features
        h, phi, stats = f(idx, True)
        logits = self.head(h).float()
        per = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        if self.training:
            grid = torch.arange(0, idx.shape[1] - 1, STRIDE, device=idx.device)
            with torch.no_grad():
                s = logits[:, grid].softmax(-1).sqrt() @ self.sketch
            self.last = (phi, s, grid, stats)
        return per.mean(), per

    def aux_loss(self, idx, y, per):
        phi, s, grid, stats = self.last
        self.last = None
        with torch.set_grad_enabled(self.beta > 0):   # beta = 0: measured for the probe, never trained on
            l_same, dist = sameness_loss(phi, s, y, grid)
        self.seen = torch.cat((stats, torch.stack((l_same, dist)).detach(), self.same_g.detach()[None]))
        return self.beta * l_same if self.beta > 0 else 0.0

    def probe(self):
        if self.seen is None:
            return {}
        gate, evidence, l_same, dist, gain = self.seen.tolist()
        return {"gate": round(gate, 4), "evidence": round(evidence, 3), "l_same": round(l_same, 4),
                "tag_dist": round(dist, 4), "gain": round(gain, 4)}


# ------------------------------------------------------------------ the gate's automaton windows
STATES, SYMBOLS, EMITTERS, MIN_AMBIGUITY = 16, 32, 4, 0.1


def machine(rng):
    """A random machine: 8-16 states, 8-32 symbols. Every symbol is emitted by 4 states and leads each of them to a
    different state (so the last symbol never names the state); each state emits >= 2 symbols with Dirichlet(1)
    odds. Kept only if irreducible and the best guess from the last two symbols (knowing the machine) is still off by
    a total-variation distance of >= 0.1 on average. Returns odds (n, k), next state (n, k), that distance."""
    while True:
        n, k = int(rng.integers(8, STATES + 1)), int(rng.integers(8, SYMBOLS + 1))
        emit = np.zeros((n, k), bool)
        emit[np.argsort(rng.random((k, n)), 1)[:, :EMITTERS], np.arange(k)[:, None]] = True
        for q in np.flatnonzero(emit.sum(1) < 2):
            emit[q, rng.choice(np.flatnonzero(~emit[q]), 2 - emit[q].sum(), replace=False)] = True
        nxt = np.argsort(rng.random((n, k)), 0)   # each symbol permutes the states
        p = np.where(emit, rng.exponential(size=(n, k)), 0.0)
        p /= p.sum(1, keepdims=True)
        lazy = 0.5 * (np.eye(n) + np.einsum("qa,qar->qr", p, np.eye(n)[nxt]))
        for i in range(12):
            lazy = lazy @ lazy
            if i == 3 and not (lazy > 0).all():   # lazy^16 > 0 everywhere iff every state reaches every state
                break
        else:
            a2 = last2_error(p, nxt, lazy[0] / lazy[0].sum())
            if a2 >= MIN_AMBIGUITY:
                return p, nxt, a2


def last2_error(p, nxt, pi):
    """Expected TV between the true next-symbol odds and the best guess from the last two symbols, in the long run."""
    n, k = p.shape
    w = (pi[:, None] * p)[:, :, None] * p[nxt]              # (q0, a, b): weight of reading a then b from q0
    q0, a, b = np.nonzero(w)
    w = w[q0, a, b]
    odds = p[nxt[nxt[q0, a], b]]                            # (pairs, k): true odds after "a b"
    key = a * k + b
    mix = np.bincount(np.repeat(key * k, k) + np.tile(np.arange(k), len(key)), (w[:, None] * odds).ravel(),
                      k * k * k).reshape(k * k, k) / np.maximum(np.bincount(key, w, k * k), 1e-30)[:, None]
    return float((w * 0.5 * np.abs(odds - mix[key]).sum(1)).sum() / w.sum())


def run_machines(machines, length, rng):
    """Symbols (r, length) and states (r, length + 1) from state 0; states[:, t + 1] is the state after symbol t."""
    r = len(machines)
    cum, nxt = np.zeros((r, STATES, SYMBOLS)), np.zeros((r, STATES, SYMBOLS), np.int64)
    for i, (p, nx, _) in enumerate(machines):
        cum[i, : p.shape[0], : p.shape[1]] = p
        nxt[i, : p.shape[0], : p.shape[1]] = nx
    cum = cum.cumsum(-1)
    rows, q = np.arange(r), np.zeros(r, np.int64)
    sym, states = np.zeros((r, length), np.int64), np.zeros((r, length + 1), np.int64)
    for t in range(length):   # data generation on the CPU, vectorised over windows
        c = cum[rows, q]
        a = (c <= (rng.random(r) * c[:, -1])[:, None]).sum(1)
        sym[:, t], q = a, nxt[rows, q, a]
        states[:, t + 1] = q
    return sym, states


def vocab_of(tok):
    return 256 if tok == "bytes" else json.loads((base.RESEARCH.parent / "data/pieces" / tok / "manifest.json").read_text())["vocabulary"]


class Source:
    def __init__(self, tok, ctx, seed=0):
        self.tok, self.ctx, self.vocab = tok, ctx, vocab_of(tok)
        self.lo = 256 if self.vocab > 1024 else 0   # symbols are ordinary pieces, not single bytes
        self.rng = np.random.default_rng(seed + 515)

    def windows(self, count, rng):
        machines = [machine(rng) for _ in range(count)]
        sym, states = run_machines(machines, self.ctx + 1, rng)
        ids = np.stack([np.pad(rng.choice(np.arange(self.lo, self.vocab), p.shape[1], replace=False), (0, SYMBOLS - p.shape[1]))
                        for p, _, _ in machines])
        return machines, ids, sym, states

    def next(self, count):
        _, ids, sym, _ = self.windows(count, self.rng)
        return np.take_along_axis(ids, sym, 1)

    @torch.no_grad()
    def evaluate(self, model, device, count=512, seed=4242):
        was = model.training
        model.eval()
        machines, ids, sym, states = self.windows(count, np.random.default_rng(seed))
        x = np.take_along_axis(ids, sym, 1)
        t0 = 2 * self.ctx // 3
        odds = np.zeros((count, STATES, SYMBOLS))
        for i, (p, _, _) in enumerate(machines):
            odds[i, : p.shape[0], : p.shape[1]] = p
        truth = odds[np.arange(count)[:, None], states[:, t0 + 1: self.ctx + 1]]     # (count, pos, SYMBOLS)
        valid = np.arange(SYMBOLS)[None] < np.array([p.shape[1] for p, _, _ in machines])[:, None]
        mask = torch.zeros(1, self.ctx, dtype=torch.bool, device=device)
        mask[:, t0:] = True
        tv, tv_in, off = [], [], []
        step = max(1, 2 ** 25 // ((self.ctx - t0) * self.vocab))
        for at in range(0, count, step):
            xb = torch.from_numpy(x[at:at + step]).to(device)
            lp = model.token_logprobs(xb[:, :-1], mask.expand(len(xb), -1)).view(len(xb), self.ctx - t0, -1)
            pm = lp.exp().gather(2, torch.from_numpy(ids[at:at + step]).to(device)[:, None].expand(-1, lp.shape[1], -1))
            pm = pm.double().cpu().numpy() * valid[at:at + step, None]
            inside = pm.sum(-1)
            tv.append(0.5 * (np.abs(pm - truth[at:at + step]).sum(-1) + 1 - inside))
            tv_in.append(0.5 * np.abs(pm / inside[..., None] - truth[at:at + step]).sum(-1))
            off.append(1 - inside)
        out = {"tv": float(np.mean(np.concatenate(tv))), "tv_in_symbols": float(np.mean(np.concatenate(tv_in))),
               "mass_off_symbols": float(np.mean(np.concatenate(off))),
               "ref_last2_counts": counts_tv(sym[:, :-1] * (SYMBOLS + 1) + np.pad(sym[:, :-2], ((0, 0), (1, 0)), constant_values=SYMBOLS),
                                             sym, truth, valid, t0),
               "ref_state_counts": counts_tv(states[:, 1:-1], sym, truth, valid, t0),
               "machine_last2_tv": float(np.mean([a2 for _, _, a2 in machines]))}
        out = {k: round(v, 4) for k, v in out.items()}
        out.update(self.second_sighting(model, device))
        model.train(was)
        return out

    @torch.no_grad()
    def second_sighting(self, model, device, count=512, seed=11):   # 512 x 18% repeats: ~24k positions, a usable gap
        """Real held-out text: loss per piece where the last two pieces already occurred together earlier in the window."""
        if self.tok == "bytes":
            return {}
        data = np.memmap(base.RESEARCH.parent / "data/pieces" / self.tok / "val.bin", dtype=np.uint16, mode="r")
        at = np.random.default_rng(seed).integers(0, len(data) - self.ctx - 1, count)
        w = data[at[:, None] + np.arange(self.ctx + 1)].astype(np.int64)
        pair = w[:, :-1] * (self.vocab + 1) + np.pad(w[:, :-2], ((0, 0), (1, 0)), constant_values=self.vocab)
        repeat = np.zeros(pair.shape, bool)
        for r in range(count):
            _, first, inv = np.unique(pair[r], return_index=True, return_inverse=True)
            repeat[r] = first[inv] < np.arange(self.ctx)
        repeat[:, 0] = False
        loss = []
        step = max(1, 2 ** 25 // (self.ctx * self.vocab))
        for s in range(0, count, step):
            xb = torch.from_numpy(w[s:s + step]).to(device)
            lp = model.token_logprobs(xb[:, :-1], torch.ones_like(xb[:, :-1], dtype=torch.bool))
            loss.append(-lp.gather(1, xb[:, 1:].reshape(-1, 1)).view(len(xb), -1).float().cpu().numpy())
        loss = np.concatenate(loss)
        return {"text_repeat_loss": round(float(loss[repeat].mean()), 4), "text_other_loss": round(float(loss[~repeat].mean()), 4),
                "text_repeat_share": round(float(repeat.mean()), 4)}


def counts_tv(keys, sym, truth, valid, t0, alpha=0.1):
    """Reference: in-context counts of the next symbol over earlier positions with the same key (add-alpha), TV to the
    truth. keys (r, ctx) per position; key = last two symbols is a surface lookup, key = true state a perfect tag."""
    out = []
    ctx = keys.shape[1]
    earlier = np.tri(ctx, ctx, -1, dtype=bool)
    for r in range(len(keys)):
        hits = ((keys[r][:, None] == keys[r][None, :]) & earlier)[t0:].astype(float)   # (pos, j): j < t, same key
        counts = hits @ np.eye(SYMBOLS)[sym[r, 1:]] + alpha * valid[r]
        out.append(0.5 * np.abs(counts / counts.sum(1, keepdims=True) - truth[r]).sum(1).mean())
    return float(np.mean(out))


# ------------------------------------------------------------------ stages of the kill test (CPU bookkeeping)
PLAN = HERE.parent / "plans" / "sameness.json"
NEXT = HERE.parent / "plans" / "sameness_next.json"


def gate_verdict(tv0, tv1):
    """GATE: beta = 0.1 at least 10% lower than beta = 0 (relative, means over seeds), by more than 2 seed SDs."""
    m0, m1 = np.mean(tv0), np.mean(tv1)
    sd = max(np.std(tv0, ddof=1), np.std(tv1, ddof=1))
    ok = m1 <= 0.9 * m0 and m0 - m1 > 2 * sd
    return ok, f"TV beta=0: {m0:.4f} (seeds {np.round(tv0, 4).tolist()}), beta=0.1: {m1:.4f} (seeds {np.round(tv1, 4).tolist()}); " \
               f"{1 - m1 / m0:+.1%} relative, gap {m0 - m1:.4f} vs 2 SD {2 * sd:.4f}: GATE {'PASSED' if ok else 'FAILED'}"


def plan_next(plan, recs, key):
    """(entries to queue next, report). Picks each arm's best tau on the seed-0 sweep, fills it in, and holds the full
    test back unless the gate passed."""
    done = {r["key"]: r for r in recs}
    run = lambda e: done.get(key(e["name"], e["size"], e["config"]))
    stage = lambda s: [e for e in plan if e["stage"] == s]
    todo = [e for e in stage("gate-sweep") if not run(e)]
    if todo:
        return todo, "gate sweep not finished"
    best = {}
    for beta in (0.0, 0.1):
        sweep = [(run(e)["evals"]["sameness"]["tv"], e["config"]["args"]["tau"]) for e in stage("gate-sweep") if e["config"]["args"]["beta"] == beta]
        best[beta] = min(sweep)[1]
    report = [f"best tau: beta=0 -> {best[0.0]}, beta=0.1 -> {best[0.1]}"]
    taus = sorted({e["config"]["args"]["tau"] for e in stage("gate-sweep")})
    edge = [f"beta={b}" for b, t in best.items() if t in (taus[0], taus[-1])]
    if edge:   # the rule ties D to prediction distances (<= 2 / (1 - gamma)), so its best tau can sit lower than the cache's
        report.append(f"note: best tau at the edge of the sweep {taus} for {', '.join(edge)}; the optimum may lie outside it")

    def filled(e):
        e = json.loads(json.dumps(e))
        if e["config"].get("mech") == "sameness" and e["config"]["args"]["tau"] is None:
            e["config"]["args"]["tau"] = best[e["config"]["args"]["beta"]]
        return e
    seeds = [filled(e) for e in stage("gate-seeds")]
    if [e for e in seeds if not run(e)]:
        return [e for e in seeds if not run(e)], "\n".join(report)
    tv = {beta: [run(e)["evals"]["sameness"]["tv"] for e in [filled(e) for e in stage("gate-sweep")] + seeds
                 if e["config"]["args"]["beta"] == beta and e["config"]["args"]["tau"] == best[beta]] for beta in best}
    ok, line = gate_verdict(tv[0.0], tv[0.1])
    report.append(line)
    if not ok:
        return [], "\n".join(report + ["stop: I15 is dropped"])
    full = [filled(e) for e in stage("full")]
    if [e for e in full if not run(e)]:
        return [e for e in full if not run(e)], "\n".join(report)
    recipe, normal = shared_text(recs)
    if len(recipe) < 2:
        return [], "\n".join(report + [f"full test waiting for the coordinator's shared text baselines: 10m-bpe4096 {RECIPE_TEXT} "
                                       "at seeds 0/1/2 (any run name)"])
    rows = [run(e) | {"arm": e["arm"]} for e in full] + [r | {"arm": "A recipe"} for r in recipe]
    return [], "\n".join(report + [full_verdict(rows, normal)])


RECIPE_TEXT = {"muon": True, "rope": True, "qknorm": True, "swiglu": True, "engram": True, "lr": 0.008, "seconds": 600}


def shared_text(recs):
    """The coordinator's shared text baselines, found by size and config whatever their run name (one row per seed):
    the recipe, and normal practice (10m-gpt2, 600 s) at its best rate."""
    by_seed = lambda rs: list({r["config"].get("seed", 0): r for r in rs}.values())
    bare = lambda r, *drop: {k: v for k, v in r["config"].items() if k not in ("seed", *drop)}
    recipe = by_seed(r for r in recs if r["size"] == "10m-bpe4096" and bare(r) == RECIPE_TEXT)
    normal = {}
    for r in recs:
        if r["size"] == "10m-gpt2" and bare(r, "lr") == {"seconds": 600}:
            normal.setdefault(r["config"].get("lr"), []).append(r)
    normal = min((by_seed(rs) for rs in normal.values()), key=lambda rs: np.mean([r["per_letter"] for r in rs]), default=[])
    return recipe, normal


def full_verdict(rows, normal=()):
    """PASS (all) / KILL (any) of the full test, from its finished runs (each tagged with its arm). KILL wins; no kill line
    on real text is tighter than 2 seed SDs of the recipe (house rule)."""
    arm = lambda a: [r for r in rows if r["arm"] == a]
    bpb = lambda a: np.array([r["per_letter"] for r in arm(a)]) / math.log(2)
    tv = lambda a: np.mean([r["evals"]["sameness"]["tv"] for r in arm(a)])
    cost = bpb("A sameness").mean() - bpb("A recipe").mean()
    sd2 = 2 * np.std(bpb("A recipe"), ddof=1)
    limit = max(0.010, sd2)
    gain = 1 - tv("B sameness") / tv("B beta0")
    repeat = [np.mean([r["evals"]["sameness"]["text_repeat_loss"] for r in arm(a)]) for a in ("A beta0", "A sameness")]
    slow = np.mean([r["tokens_per_s"] for r in arm("A recipe")]) / np.mean([r["tokens_per_s"] for r in arm("A sameness")])
    killed = gain < 0.05 or cost > max(0.015, sd2) or slow > 1.10
    passed = not killed and cost <= limit and gain >= 0.15 and repeat[1] <= repeat[0]
    head = (f"normal practice (10m-gpt2, lr {normal[0]['config'].get('lr')}, {len(normal)} seeds): "
            f"{np.mean([r['per_letter'] for r in normal]) / math.log(2):.4f} bits per letter vs sameness {bpb('A sameness').mean():.4f}; "
            if normal else "normal practice: no shared 10m-gpt2 600 s runs yet; ")
    return (head + f"real text: {cost:+.4f} bits per letter against the recipe (limit {limit:.4f}); automaton TV {gain:+.1%} below beta=0 "
            f"(needs 15%); second-sighting loss {repeat[1]:.4f} vs beta=0 {repeat[0]:.4f}; step time {slow:.2f}x the recipe. "
            f"FULL TEST: {'KILL' if killed else 'PASS' if passed else 'neither pass nor kill (report as inconclusive)'}")


def next_stage():
    sys.path.insert(0, str(HERE.parent))
    import nls_lab
    todo, report = plan_next(json.loads(PLAN.read_text(encoding="utf-8")), nls_lab.records(), nls_lab.key)
    print(report)
    if todo:
        NEXT.write_text(json.dumps(todo, indent=1), encoding="utf-8")
        print(f"{len(todo)} runs written to {NEXT}: python -P research/nls/nls_lab.py queue {NEXT}")
    elif NEXT.exists():
        NEXT.unlink()


# ------------------------------------------------------------------ CPU checks
def check(name, ok, detail=""):
    ok = bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}", flush=True)
    return bool(ok)


RECIPE = dict(vocab=4096, modern=False, rope=True, qknorm=True, swiglu=True, engram=(1,))   # as nls_lab builds the recipe


def tiny(cls=None, seed=0, **args):
    torch.manual_seed(seed)
    return base.make(cls or Model, "1m", device="cpu", **RECIPE, **args)


def toy_two_states(rng, rows, length):
    """Two states, two surfaces each: pieces 300/301 lead to state 0, 302/303 to state 1; state 0 says 300/301 with
    odds .35 each and 302/303 with .15 each, state 1 the other way round. Returns windows and the state after each piece."""
    odds = np.array([[.35, .35, .15, .15], [.15, .15, .35, .35]])
    s, st = np.zeros((rows, length), np.int64), np.zeros((rows, length), np.int64)
    q = np.zeros(rows, np.int64)
    for t in range(length):
        s[:, t] = (odds[q].cumsum(1) <= rng.random(rows)[:, None]).sum(1)
        q = st[:, t] = s[:, t] // 2
    return torch.from_numpy(300 + s), torch.from_numpy(st)


def train(m, batches, steps, lr):
    opts = base.optimizers(m, "muon", lr)
    curve = []
    for i in range(steps):
        x = batches(i)
        loss, per = m.loss(x[:, :-1], x[:, 1:])
        total = loss + m.aux_loss(x[:, :-1], x[:, 1:], per)
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        curve.append(loss.item())
    return curve


def checks():
    import warnings
    warnings.filterwarnings("ignore", message="CUDA is not available")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    ok = True
    rng = np.random.default_rng(0)

    # 1. the lookup equals its plain formula
    m = tiny(tau=0.3)
    x = torch.randint(0, 4096, (3, 40))
    with torch.no_grad():
        m.tag.weight.normal_(0, 0.01)   # 0.02 gives sum K ~ 0.01: the lookup would be nearly off and the check weak
        h0 = m.tokens(x)
        _, phi, _ = m.read(h0, x)
        e = F.rms_norm(m.tokens.weight[x[:, 1:]], (m.c.width,))
        K = torch.exp(-sqdist(phi) / m.tau).tril(-1)[:, :, :-1]                # K(t, j), j < t, j <= T-2
        r = (K @ e) / (1 + K.sum(-1, keepdim=True))
        m.same_a.fill_(0.7)   # u = 0, b = 0
        got, _, _ = m.read(h0, x)
        want = h0 + m.same_g * torch.sigmoid(m.same_b + 0.7 * torch.log1p(K.sum(-1, keepdim=True))) * r
    ok &= check("lookup = sum_j K e / (1 + sum K) with evidence log(1 + sum K)", torch.allclose(got, want, atol=1e-5)
                and K.sum(-1).mean() > 0.5, f"max error {(got - want).abs().max():.2e}, mean sum K {K.sum(-1).mean():.2f} (lookup active)")

    # 2. causality: a late piece changes no earlier output (lookup switched well on)
    with torch.no_grad():
        m.same_g.fill_(2.0)
        m.same_u.normal_()
        x2 = x.clone()
        x2[:, 25] = (x2[:, 25] + 7) % 4096
        for mode in (m.eval, m.train):
            mode()
            a, b = m.features(x), m.features(x2)
            ok &= check(f"causality ({'train' if m.training else 'eval'} mode)",
                        torch.equal(a[:, :25], b[:, :25]) and not torch.equal(a[:, 25:], b[:, 25:]),
                        f"earliest change at position {int((a != b).any(-1).any(0).float().argmax())} after editing 25")
        a1 = m.features(x)
        m.features(torch.randint(0, 4096, (5, 40)))
        ok &= check("stateless (no memory kept between calls)", torch.equal(a1, m.features(x)))

    # 3. switched off = the base model, number for number
    plain, off = tiny(base.Model), tiny(gain=0.0, tau=0.3)
    x = torch.randint(0, 4096, (4, 64))
    with torch.no_grad():
        same_feats = torch.equal(plain.features(x), off.features(x))
        la, lb = plain.loss(x[:, :-1], x[:, 1:])[0], off.loss(x[:, :-1], x[:, 1:])[0]
    ok &= check("gain 0 reproduces the base model", same_feats and torch.equal(la, lb), f"loss {la:.6f} vs {lb:.6f}")
    off0 = tiny(gain=0.0, tau=0.3, beta=0.0)
    off0.train()
    per = off0.loss(x[:, :-1], x[:, 1:])[1]
    ok &= check("beta 0 adds no training loss", off0.aux_loss(x[:, :-1], x[:, 1:], per) == 0.0)

    # 4. the rule equals its plain formula, pair by pair
    phi, s = torch.randn(2, 16, TAG), torch.rand(2, 4, SKETCH)
    y = torch.randint(0, 3, (2, 16))
    grid = torch.arange(0, 15, STRIDE)
    got = sameness_loss(phi, s, y, grid)[0]
    terms = []
    for b in range(2):
        for i in range(len(grid)):
            for j in range(i):
                t, u = int(grid[i]), int(grid[j])
                now = (s[b, i] - s[b, j]).square().sum()
                d = (phi[b, t] - phi[b, u]).square().sum()
                if y[b, t] == y[b, u]:
                    terms.append((d - now - GAMMA * (phi[b, t + 1] - phi[b, u + 1]).square().sum()) ** 2)
                else:
                    terms.append(F.relu(now - d) ** 2)
    ok &= check("sameness loss = its formula pair by pair", torch.allclose(got, torch.stack(terms).mean(), rtol=1e-5))

    # 5. the sketch measures twice the squared Hellinger distance
    P = torch.distributions.Dirichlet(torch.full((4096,), 0.05)).sample((400,))
    s = P.sqrt() @ m.sketch
    hell2 = (P[:200].sqrt() - P[200:].sqrt()).square().sum(-1)
    ratio = ((s[:200] - s[200:]).square().sum(-1) / hell2)
    ok &= check("|s_t - s_j|^2 ~ 2 x squared Hellinger", abs(ratio.mean().item() - 1) < 0.05 and ratio.std().item() < 0.3,
                f"ratio mean {ratio.mean():.3f}, sd {ratio.std():.3f}")

    # 6. the automaton windows
    t0 = time.time()
    src = Source("bpe4096", 256, seed=0)
    w = src.next(26)
    took = time.time() - t0
    machines, ids, sym, states = src.windows(200, np.random.default_rng(1))
    n = np.array([p.shape[0] for p, _, _ in machines])
    k = np.array([p.shape[1] for p, _, _ in machines])
    a2 = np.array([a for _, _, a in machines])
    legal = all((machines[i][0][states[i, :-1], sym[i]] > 0).all() and (machines[i][1][states[i, :-1], sym[i]] == states[i, 1:]).all()
                for i in range(len(machines)))
    shared = all(((p > 0).sum(0) >= EMITTERS).all() and all(len(set(nx[p[:, a] > 0, a])) == (p[:, a] > 0).sum() for a in range(p.shape[1]))
                 for p, nx, _ in machines)
    ok &= check("automaton windows: shape, piece ids, sizes", w.shape == (26, 257) and w.dtype == np.int64 and 256 <= w.min()
                and w.max() < 4096 and n.min() >= 8 and n.max() <= 16 and k.min() >= 8 and k.max() <= 32,
                f"26 windows in {took * 1000:.0f} ms; states {n.min()}-{n.max()}, symbols {k.min()}-{k.max()}")
    ok &= check("every step follows the machine (legal symbol, right next state)", legal)
    ok &= check("state not readable from the last symbol: each symbol has >= 4 emitters going to different states", shared)
    ok &= check("state not readable from the last two symbols: machine's own best last-two guess is off",
                a2.min() >= MIN_AMBIGUITY, f"TV of that guess {a2.min():.3f} min, {a2.mean():.3f} mean")
    long = run_machines([machines[0]] * 1, 60000, np.random.default_rng(2))
    p0 = machines[0][0]
    freq = np.zeros_like(p0)
    np.add.at(freq, (long[1][0, :-1], long[0][0]), 1)
    freq /= freq.sum(1, keepdims=True)
    ok &= check("sampled odds match the machine's odds", np.abs(freq - p0).max() < 0.05, f"max gap {np.abs(freq - p0).max():.3f}")

    # 7. the scorer: a model that knows the truth scores TV 0; an untrained one does not
    class Oracle:
        training = False
        def __init__(self, src):
            ms, idz, sy, st = src.windows(16, np.random.default_rng(4242))
            self.rows = {tuple(np.take_along_axis(idz, sy, 1)[i, :-1]): (ms[i][0], idz[i], st[i]) for i in range(16)}
        def eval(self): pass
        def train(self, mode=True): pass
        def token_logprobs(self, x, mask):
            out = []
            for r in range(len(x)):
                p, idz, st = self.rows[tuple(x[r].tolist())]
                full = torch.full((mask.shape[1], 4096), 1e-30, dtype=torch.float64)
                full[:, idz[: p.shape[1]]] = torch.from_numpy(p[st[1:-1]])
                out.append(full.log()[mask[r]])
            return torch.cat(out).float()
    small = Source("bpe4096", 96, seed=0)
    small.second_sighting = lambda model, device: {}
    e = small.evaluate(Oracle(small), "cpu", count=16)
    ok &= check("scorer: the true odds score TV 0", e["tv"] < 1e-4 and e["mass_off_symbols"] < 1e-4, json.dumps(e))
    m = tiny(tau=0.3)
    e = small.evaluate(m, "cpu", count=16)
    ok &= check("scorer: an untrained model scores TV near 1; references between", e["tv"] > 0.9
                and e["ref_state_counts"] < e["ref_last2_counts"] < 1, json.dumps(e))
    t0 = time.time()
    e = Source("bpe4096", 256).second_sighting(m, "cpu", count=8)
    ok &= check("second-sighting text score", 0.05 < e["text_repeat_share"] < 0.9 and e["text_repeat_loss"] > 0,
                f"{json.dumps(e)} in {time.time() - t0:.1f} s")

    # 8. training lowers the loss; the rule reaches the tag weights; beta 0 leaves them to the next-piece loss
    for beta in (0.1, 0.0):
        m = tiny(tau=0.3, beta=beta)
        m.train()
        src = Source("bpe4096", 64, seed=0)
        data = [torch.from_numpy(src.next(16)) for _ in range(30)]
        curve = train(m, lambda i: data[i], 30, 1e-2)
        m.loss(data[0][:, :-1], data[0][:, 1:])
        aux = m.aux_loss(data[0][:, :-1], data[0][:, 1:], None)
        ok &= check(f"training lowers the loss (beta {beta})", np.mean(curve[-5:]) < curve[0] - 0.1,
                    f"{curve[0]:.3f} -> {np.mean(curve[-5:]):.3f}; probe {m.probe()}")
        if beta:
            aux.backward()
            ok &= check("the rule's gradient reaches the tag weights", m.tag.weight.grad.abs().sum() > 0)

    # 9. the two-state toy machine: same-state tags end closer than different-state tags
    toy_rng = np.random.default_rng(5)
    batches = [toy_two_states(toy_rng, 32, 65) for _ in range(300)]
    test, st = toy_two_states(np.random.default_rng(6), 32, 65)
    for beta in (0.0, 0.1):
        m = tiny(tau=0.3, beta=beta)
        m.train()
        with torch.no_grad():
            before = state_ratio(m, test, st)
        train(m, lambda i: batches[i][0], 300, 1e-2)
        with torch.no_grad():
            after = state_ratio(m, test, st)
        detail = f"mean D same state, other surface / mean D other state: {before:.3f} at start -> {after:.3f}"
        if beta:
            ok &= check("toy machine: same-state tags end below different-state tags (beta 0.1)", after < 0.5 * before and after < 0.5, detail)
        else:
            print(f"info  toy machine with beta 0 (no rule): {detail}")

    # 10. torch.compile can trace features() in one graph (CPU has no C compiler here: aot_eager backend)
    m = tiny(tau=0.3)
    m.train()
    x = torch.randint(0, 4096, (2, 32))
    try:
        cf = torch.compile(m.features, backend="aot_eager", fullgraph=True)
        a, b = cf(x, True), m.features(x, True)
        ok &= check("torch.compile traces features() whole (fullgraph)", torch.allclose(a[0].float(), b[0].float(), atol=1e-4)
                    and torch.allclose(a[1], b[1], atol=1e-5))
    except Exception as err:   # noqa: BLE001
        ok &= check("torch.compile traces features() whole (fullgraph)", False, f"{type(err).__name__}: {str(err)[:300]}")

    # 11. memory and time at the 10M size, batch 32 x 256 on the CPU (float32; the GPU keeps most of this in bfloat16)
    sizes = {}
    for name, cls, args in (("recipe", base.Model, {}), ("sameness", Model, {"tau": 0.3, "beta": 0.1})):
        torch.manual_seed(0)
        mm = base.make(cls, "10m", device="cpu", **RECIPE, **args)
        mm.train()
        x = torch.randint(0, 4096, (32, 257))
        stores = {}
        t0 = time.time()
        def pack(t):
            stores[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss, per = mm.loss(x[:, :-1], x[:, 1:])
            total = loss + mm.aux_loss(x[:, :-1], x[:, 1:], per)
        total.backward()
        sizes[name] = (sum(stores.values()) / 2**30, time.time() - t0, sum(p.numel() for p in mm.parameters()))
    extra = 4 * (sizes["sameness"][0] - sizes["recipe"][0])
    ok &= check("memory: extra saved activations at batch 128 x 256 (x4 of the 32-row measure, float32)", extra < 1.0,
                f"{extra:.2f} GB on top of the recipe's {4 * sizes['recipe'][0]:.2f} GB; "
                f"{sizes['sameness'][2] - sizes['recipe'][2]} extra parameters; CPU step {sizes['sameness'][1] / sizes['recipe'][1]:.2f}x the recipe")

    # 12. the stage bookkeeping: tau picked per arm, gate judged, full test held back on a failed gate
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    key = lambda name, size, cfg: name + json.dumps(cfg, sort_keys=True)
    fake = lambda e, tv: {"key": key(e["name"], e["size"], e["config"]), "size": e["size"], "config": e["config"],
                          "evals": {"sameness": {"tv": tv}}}
    todo, _ = plan_next(plan, [], key)
    sweep = [fake(e, 0.5 if e["config"]["args"]["tau"] != 0.3 else 0.3 if e["config"]["args"]["beta"] else 0.4)
             for e in plan if e["stage"] == "gate-sweep"]
    seeds, report = plan_next(plan, sweep, key)
    picked = {e["config"]["args"]["tau"] for e in seeds}
    bad, verdict_bad = plan_next(plan, sweep + [fake(e, 0.4) for e in seeds], key)   # 8% better: not enough
    good, verdict_good = plan_next(plan, sweep + [fake(e, 0.3 if e["config"]["args"]["beta"] else 0.41) for e in seeds], key)
    ok &= check("stage bookkeeping", len(todo) == 6 and len(seeds) == 4 and picked == {0.3} and bad == [] and "FAILED" in verdict_bad
                and "PASSED" not in verdict_bad and len(good) == len([e for e in plan if e["stage"] == "full"]) and "PASSED" in verdict_good
                and not any(e["name"].startswith("base_") for e in plan), verdict_good.splitlines()[-1])
    gate = sweep + [fake(e, 0.3 if e["config"]["args"]["beta"] else 0.41) for e in seeds]
    def finished(e, tps):   # a full-stage run: TV 0.3 with the rule, 0.4 without; same text and second-sighting scores
        r = fake(e, 0.3 if e["config"].get("args", {}).get("beta") else 0.4)
        r["evals"]["sameness"]["text_repeat_loss"] = 2.0
        return r | {"per_letter": 3.0, "tokens_per_s": tps if e["config"].get("mech") else 100}
    shared = [{"key": f"x{s}", "name": "any_name", "size": "10m-bpe4096", "config": {**RECIPE_TEXT, "seed": s},
               "per_letter": 3.0 + 0.001 * s, "tokens_per_s": 100} for s in range(3)]
    waiting = plan_next(plan, gate + [finished(e, 100) for e in good], key)
    fine = plan_next(plan, gate + [finished(e, 100) for e in good] + shared, key)
    slow = plan_next(plan, gate + [finished(e, 85) for e in good] + shared, key)
    ok &= check("full verdict: shared baselines found by config, KILL beats PASS", waiting[0] == [] and "waiting" in waiting[1]
                and fine[1].endswith("FULL TEST: PASS") and slow[1].endswith("FULL TEST: KILL"), fine[1].splitlines()[-1])
    print("ALL CPU CHECKS PASSED" if ok else "SOME CPU CHECKS FAILED")
    return ok


def state_ratio(m, x, st):
    """Mean tag distance between positions in the same state but on a different piece, over that between states."""
    _, phi, _ = m.features(x[:, :-1], True)
    d = sqdist(phi)
    s, tok = st[:, :-1], x[:, :-1]
    same = (s[:, :, None] == s[:, None, :]) & (tok[:, :, None] != tok[:, None, :])
    diff = s[:, :, None] != s[:, None, :]
    return (d[same].mean() / d[diff].mean()).item()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:] == ["next"]:
        next_stage()
    else:
        sys.exit(0 if checks() else 1)
