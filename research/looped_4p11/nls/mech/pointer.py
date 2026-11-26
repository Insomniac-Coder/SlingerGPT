"""I08 Pointer Registers (research/nls/invent/shortlist.md, "## I08"): attention that keeps the address of what it found.

Every position s of a sequence gets a random address code addr_s (r numbers, |addr| = 1, from r/2 frequencies drawn
fresh per sequence). The first `hp` heads of every block are pointer heads, run as one fused attention call with
every head padded to one width (hd + 2r) so the fast kernel is not swapped for the slow one:
    q' = [q ; sqrt(hd) (KEEP P1_t + HOP P2_t + SLIDE Rot P1_{t-1}) ; 0]   k' = [k ; addr ; 0]   v' = [v ; addr ; P1]
    [o ; P1new ; P2new] = sdpa(q', k', v', causal, scale = hd^-0.5)
P1new_t = sum_s A_ts addr_s is where the head looked; P2new_t = sum_s A_ts P1_s is where those places had looked.
P1, P2 are a side channel (zeros before block 0), not the residual stream. The dials KEEP, HOP, SLIDE (hp x hp per
block, logit units) start at 0, where every score is the recipe's: the model starts exactly as the recipe.

    args  hp=2     pointer heads per block (0: the plain recipe through this file, for reference arms)
          r=32     address size (64 if the one-hot check below shows false peaks)
          calls=2  pointer heads in their own padded call, the other heads in a plain call; 1: every head padded, one call
The dials train like the lookup tables (Adam at 5x the rate, no weight decay): they start at 0 and live in logit units.
Adam walks even an unused dial to about 1 logit at that rate, so report() reads the dial lines against that noise walk.

Source: the 1M capability tasks (k-hop chains, span-follow); mix {"pointer": 1.0}. While a Source is alive in the
process, probe() scores it at every progress mark, so the log holds steps-to-90%.

    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/pointer.py    CPU checks (PASS/FAIL lines)
    python -P research/nls/mech/pointer.py report                     kill-test numbers and verdict from nls/logs/runs.jsonl
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402
from base import arch  # noqa: E402

DIALS = ("keep", "hop", "slide")
RECIPE_TEXT = dict(muon=True, rope=True, qknorm=True, swiglu=True, engram=True, lr=0.008, seconds=600)   # B's config
_LIVE = None   # the capability Source of this process, if any


def sdpa(q, k, v, **kw):
    with sdpa_kernel(arch.ATTENTION, set_priority=True):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, **kw)


def shift(P, w):
    """Rot(w): maps addr_s to addr_{s+1}. Linear, so it moves any weighted sum of addresses one place on."""
    c, s = P.chunk(2, -1)
    co, si = w.cos().to(P.dtype), w.sin().to(P.dtype)
    return torch.cat((c * co - s * si, s * co + c * si), -1)


class Model(base.Model):
    def __init__(self, c, hp=2, r=32, calls=2):
        super().__init__(c, hp=hp, r=r, calls=calls)
        assert not (c.skips or c.hourglass or c.gate), "pointer.Model runs the recipe's switches only"
        assert 0 <= hp <= c.heads and r % 2 == 0 and calls in (1, 2)
        self.hp, self.r, self.calls, self._backend = hp, r, calls, None
        if hp:
            self.dials = nn.Parameter(torch.zeros(c.layers, 3, hp, hp))   # KEEP, HOP, SLIDE of every block

    def table_params(self):
        return super().table_params() | ({"dials"} if self.hp else set())

    def addresses(self, b, t, device):
        """addr (b, 1, t, r) and frequencies w (b, 1, 1, r/2): fresh per sequence in training, a fixed draw for scoring."""
        if self.training:
            w = torch.rand(b, 1, 1, self.r // 2, device=device) * math.pi
        else:
            g = torch.Generator(device=device).manual_seed(0)
            w = torch.rand(b, 1, 1, self.r // 2, device=device, generator=g) * math.pi
        ang = torch.arange(t, device=device, dtype=torch.float32)[:, None] * w
        return torch.cat((ang.cos(), ang.sin()), -1) / math.sqrt(self.r / 2), w

    def pointer_attention(self, i, q, k, v, addr, w, P1, P2):
        b, H, t, hd = q.shape
        hp, r = self.hp, self.r
        n = hp if self.calls == 2 else H   # heads in the padded call
        if P1 is None:
            P1 = P2 = q.new_zeros(b, hp, t, r)
        keep, hop, slide = self.dials[i].to(q.dtype).unbind(0)
        mix = lambda M, P: torch.einsum("gh,bhtr->bgtr", M, P)
        left = F.pad(P1, (0, 0, 1, 0))[:, :, :t]   # the register of token t-1 (zeros at t = 0)
        qp = (mix(keep, P1) + mix(hop, P2) + mix(slide, shift(left, w))) * hd ** 0.5
        heads = (0, 0, 0, 0, 0, n - hp)   # one call: the other heads get zero pointer dims (their scores unchanged)
        qp, P1v = F.pad(qp, heads), F.pad(P1, heads)
        A = addr.to(q.dtype).expand(b, n, t, r)
        z = torch.zeros_like(A)
        o = sdpa(torch.cat((q[:, :n], qp, z), -1), torch.cat((k[:, :n], A, z), -1), torch.cat((v[:, :n], A, P1v), -1),
                 scale=hd ** -0.5)
        a, P1, P2 = o[..., :hd], o[:, :hp, :, hd:hd + r], o[:, :hp, :, hd + r:]
        if n < H:
            a = torch.cat((a, sdpa(q[:, n:], k[:, n:], v[:, n:])), 1)
        return a, P1, P2

    def block(self, i, blk, x, cos, sin, reg):
        """arch.Block.forward (without the speed-run skips) with the pointer heads' attention."""
        b, t, width = x.shape
        q, k, v = blk.qkv(blk.n1(x)).view(b, t, 3, -1, blk.hd).transpose(1, 3).unbind(2)
        if self.c.qknorm:
            q, k = blk.qn(q), blk.kn(k)
        if self.c.rope:
            q, k = arch.rope(q, cos, sin), arch.rope(k, cos, sin)
        if self.hp:
            addr, w, P1, P2 = reg
            a, P1, P2 = self.pointer_attention(i, q, k, v, addr, w, P1, P2)
            reg = addr, w, P1, P2
        else:
            a = sdpa(q, k, v)
        x = x + blk.o(a.transpose(1, 2).reshape(b, t, width))
        h = blk.up(blk.n2(x))
        if blk.gated:
            h = F.silu(h[..., : h.shape[-1] // 2]) * h[..., h.shape[-1] // 2:]
        else:
            h = F.relu(h).square() if self.c.relu2 else F.gelu(h)
        return x + blk.down(h), reg

    def features(self, idx):
        b, t = idx.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            reg = self.addresses(b, t, idx.device) + (None, None) if self.hp else None
            for i, blk in enumerate(self.blocks):
                if str(i) in self.engram:
                    x = self.engram[str(i)](x, idx)
                x, reg = self.block(i, blk, x, cos, sin, reg)
            return self.norm(x).to(torch.bfloat16)

    def backend(self):
        """The first attention routine in arch.ATTENTION's order that runs the padded pointer call (forward and
        backward, bf16, causal) at this run's window: the one training uses."""
        if self._backend is None:
            self._backend = "cpu"
            if self.dials.is_cuda:
                hd = self.c.width // self.c.heads
                n = self.hp if self.calls == 2 else self.c.heads
                x = torch.randn(2, n, self.c.context, hd + 2 * self.r, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                self._backend = "none"
                for kind in arch.ATTENTION:
                    try:
                        with sdpa_kernel([kind]), torch.enable_grad():   # under no_grad .backward() would fail every kind
                            F.scaled_dot_product_attention(x, x, x, is_causal=True, scale=hd ** -0.5).sum().backward()
                        self._backend = kind.name
                        break
                    except RuntimeError:
                        continue
        return self._backend

    def probe(self):
        out = {}
        if self.hp:
            d = self.dials.detach().abs().amax(dim=(2, 3)).float().cpu()   # (blocks, 3)
            out = {f"{name} max": round(float(d[:, j].max()), 3) for j, name in enumerate(DIALS)}
            out["dials by block (keep, hop, slide)"] = [[round(float(v), 3) for v in row] for row in d]
            out["attention backend"] = self.backend()
        if _LIVE is not None:   # capability run: score the tasks now, so the log shows steps to 90%
            out.update(_LIVE.evaluate(self, next(self.parameters()).device, windows=128))
        return out


# ---------------------------------------------------------------- the 1M capability tasks
SEP, ASK, CUE, HOP1 = 10, 11, 16, 12   # markers; HOP1 + k - 1 says "k-th successor"
CUE0, NCUES = 20, 80                   # span names
POOL0, NPOOL = 200, 1024               # symbols
CHAINS, LINKS = 12, 4                  # 12 chains of 5 symbols: 48 pairs "a b ,", asked for up to the 4th successor
SPAN, ALPHABET, MUTATE = 64, 32, 0.3   # spans of 64 from 32 symbols; distractors are the target with 30% changed


def distinct(rng, n, k, first, size):
    return first + rng.random((n, size)).argsort(1)[:, :k]


def chain_windows(rng, n, L):
    """48 shuffled pairs 'a b ,' from 12 chains x0 -> x1 -> ... -> x4, then '? a k answer' queries to the end.
    Returns windows (n, L), the input positions that must name an answer, and each answer's k."""
    ch = distinct(rng, n, CHAINS * (LINKS + 1), POOL0, NPOOL).reshape(n, CHAINS, LINKS + 1)
    a, b = ch[:, :, :-1].reshape(n, -1), ch[:, :, 1:].reshape(n, -1)
    order = rng.random(a.shape).argsort(1)
    a, b = np.take_along_axis(a, order, 1), np.take_along_axis(b, order, 1)
    pairs = np.stack((a, b, np.full_like(a, SEP)), -1).reshape(n, -1)
    m = (L - pairs.shape[1]) // 4
    k = rng.integers(1, LINKS + 1, (n, m))
    c = rng.integers(0, CHAINS, (n, m))
    i = (rng.random((n, m)) * (LINKS + 1 - k)).astype(np.int64)
    rows = np.arange(n)[:, None]
    asks = np.stack((np.full_like(k, ASK), ch[rows, c, i], HOP1 + k - 1, ch[rows, c, i + k]), -1).reshape(n, -1)
    w = np.concatenate((pairs, asks, np.full((n, L - pairs.shape[1] - 4 * m), SEP)), 1)
    return w, pairs.shape[1] + 4 * np.arange(m) + 2, k


def span_windows(rng, n, L):
    """Named spans '§ name s1..s64' (one target, the rest distractors that share 70% of its tokens) after random
    filler, then '§ name' of the target and its copy. Returns windows (n, L) and the positions that predict the copy."""
    ns = max(2, (L - SPAN - 2) // (SPAN + 2))
    fill = L - (ns + 1) * (SPAN + 2)
    assert fill >= 0, "span-follow needs a window of at least 197 pieces"
    alph = distinct(rng, n, ALPHABET, POOL0, NPOOL)
    pick = lambda *shape: np.take_along_axis(alph, rng.integers(0, ALPHABET, (n, math.prod(shape))), 1).reshape(n, *shape)
    target = pick(SPAN)
    body = np.concatenate((target[:, None], np.where(rng.random((n, ns - 1, SPAN)) < MUTATE, pick(ns - 1, SPAN), target[:, None])), 1)
    names = distinct(rng, n, ns, CUE0, NCUES)   # names[:, 0] is the target's
    order = rng.random((n, ns)).argsort(1)
    named = np.concatenate((np.full((n, ns, 1), CUE), np.take_along_axis(names, order, 1)[..., None],
                            np.take_along_axis(body, order[..., None], 1)), 2).reshape(n, -1)
    w = np.concatenate((pick(fill), named, np.full((n, 1), CUE), names[:, :1], target), 1)
    return w, L - SPAN - 1 + np.arange(SPAN)


class Source:
    """Windows of ctx + 1 pieces, half k-hop chains and half span-follow (ids 10..1223, any vocabulary of 4,096+)."""
    def __init__(self, tok, ctx, seed=0):
        global _LIVE
        vocab = int(tok[3:]) if tok.startswith("bpe") else 50257 if tok == "gpt2" else 256
        assert vocab > POOL0 + NPOOL, f"the capability tasks need a vocabulary above {POOL0 + NPOOL} ({tok})"
        self.ctx, self.rng = ctx, np.random.default_rng(seed + 77)
        _LIVE = self

    def next(self, count):
        L = self.ctx + 1
        chains, spans = chain_windows(self.rng, count, L)[0], span_windows(self.rng, count, L)[0]
        return np.where((self.rng.random(count) < 0.5)[:, None], chains, spans).astype(np.int64)

    @staticmethod
    def hits(model, device, w, at, batch=64):
        """(windows, len(at)): is the model's top piece right at each asked position."""
        out = []
        for s in range(0, len(w), batch):
            x = torch.from_numpy(np.ascontiguousarray(w[s:s + batch])).to(device)
            mask = torch.zeros(len(x), x.shape[1] - 1, dtype=torch.bool, device=device)
            mask[:, torch.as_tensor(at, device=device)] = True
            lp = model.token_logprobs(x[:, :-1], mask)
            out.append((lp.argmax(-1) == x[:, 1:][mask]).view(len(x), len(at)).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def evaluate(self, model, device, windows=512):
        """Accuracy (top piece over the whole vocabulary) on fresh test windows, the same for every run."""
        was = model.training
        model.eval()
        rng, L = np.random.default_rng(12345), self.ctx + 1
        w, at, k = chain_windows(rng, windows, L)
        hit = self.hits(model, device, w, at)
        out = {f"chain k={j}": round(float(hit[k == j].mean()), 4) for j in range(1, LINKS + 1)}
        w, at = span_windows(rng, windows, L)
        hit = self.hits(model, device, w, at)
        out.update({"span token": round(float(hit.mean()), 4), "span whole": round(float(hit.all(1).mean()), 4)})
        model.train(was)
        return out


# ---------------------------------------------------------------- the kill test's verdict
def noise_walk(steps, n, lr, trials=200):
    """5th and 95th percentile of the largest |dial| of n dials after `steps` Adam steps (the harness's warm-up and
    cosine) on pure-noise gradients: how far a dial goes without being used."""
    g = torch.Generator().manual_seed(0)
    p = torch.zeros(trials, n, requires_grad=True)
    opt = torch.optim.AdamW([p], lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, steps // 50)
    for s in range(steps):
        opt.param_groups[0]["lr"] = lr * min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / steps))
        p.grad = torch.randn(trials, n, generator=g)
        opt.step()
    top = p.detach().abs().amax(1)
    return top.quantile(0.05).item(), top.quantile(0.95).item()


def report():
    """Reads nls/logs/runs.jsonl and applies the shortlist's rules (bits per byte = per-letter loss / ln 2)."""
    import statistics as st
    sys.path.insert(0, str(base.RESEARCH / "nls"))
    from nls_lab import records
    rows = records()
    per_seed = lambda runs: list({r["config"].get("seed", 0): r for r in runs}.values())   # a rerun replaces its seed
    get = lambda name: per_seed([r for r in rows if r["name"] == name])
    # the shared text baselines are the coordinator's runs: found by size and config, whatever plan named them
    protocol = lambda size, **cfg: per_seed([r for r in rows if r["size"] == size
                                             and {k: v for k, v in r["config"].items() if k != "seed"} == cfg])
    stats = lambda v: (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None
    ref = stats([r["tokens_per_s"] for r in get("pointer_gate_recipe")])
    best = None
    for arm in ("pointer_gate", "pointer_gate_onecall"):
        for r in get(arm):
            ratio = ref[0] / r["tokens_per_s"] if ref else float("nan")
            best = ratio if best is None else min(best, ratio)
            print(f"timing {arm} (calls={r['config']['args'].get('calls', 2)}): {ratio:.3f}x the recipe's step time, "
                  f"backend {(r['probes'] or [{}])[-1].get('attention backend')}, peak {r['peak_GB']} GB")
    if best is not None:
        print(f"  timing gate: {'incomplete (no pointer_gate_recipe run)' if not ref else 'STOP (over 1.12x)' if best > 1.12 else 'go'}")
    bits = lambda runs: stats([r["per_letter"] / math.log(2) for r in runs])
    c, b = bits(get("pointer_full")), bits(protocol("10m-bpe4096", **RECIPE_TEXT))
    a = {lr: bits(protocol("10m-gpt2", lr=lr, seconds=600)) for lr in sorted({r["config"].get("lr", 0) for r in rows if r["size"] == "10m-gpt2"})}
    gain = None
    for label, s in (("C recipe + pointer", c), ("B recipe", b), *((f"A normal practice, lr {lr}", s) for lr, s in a.items())):
        if s:
            print(f"text {label}: {s[0]:.4f} bits per byte (sd {s[1]:.4f}, {s[2]} seeds)")
    if c and b and min(c[2], b[2]) >= 2:
        gain = b[0] - c[0]
        print(f"  C is {gain:+.4f} bits per byte below B; 2 sd of B = {2 * b[1]:.4f}")
    else:
        print(f"  text test incomplete: need 2+ seeds of C and of B (B = 10m-bpe4096 {RECIPE_TEXT} at seeds 0/1/2, any name)")
    def reach(r, key="chain k=3", level=0.9):
        return next((p["step"] for p in r["probes"] if p.get(key, 0) >= level), None)
    steps = {}
    for arm in ("pointer_cap", "pointer_cap_wide"):
        for r in get(arm):
            e = r["evals"].get("pointer", {})
            print(f"capability {arm} seed {r['config'].get('seed', 0)}: 90% on 3-hop at step {reach(r)} (50% at "
                  f"{reach(r, level=0.5)}), 4-hop at {reach(r, 'chain k=4')} (of {r['steps']}); final "
                  + ", ".join(f"{k} {v}" for k, v in e.items()))
            steps.setdefault(arm, []).append(reach(r) or 2 * r["steps"])   # never: counted as twice the run (a bound)
    speedup = None
    if len(steps) == 2:
        speedup = st.mean(steps["pointer_cap_wide"]) / st.mean(steps["pointer_cap"])
        print(f"  3-hop speed-up over widened B: {speedup:.2f}x (runs that never reach 90% count as twice their length)")
    # Adam moves every dial about one rate step per step whatever its gradient's size, so pure noise alone walks the
    # largest of ~50 dials to about 1 logit at the 5x rate: the shortlist's 0.5 and 0.1 lines are read against that walk.
    dials = []
    for n in ("pointer_full", "pointer_cap"):
        for r in get(n):
            p = (r["probes"] or [{}])[-1]
            if "dials by block" in p:
                live = (3 * len(p["dials by block"]) - 4) * r["config"].get("args", {}).get("hp", 2) ** 2   # block 0 and block 1's HOP get no gradient
                lo, hi = noise_walk(r["steps"], live, 5 * r["config"].get("lr", 2e-3))
                dials.append((max(p[f"{d} max"] for d in DIALS), lo, hi))
                print(f"largest learned dial, {n} seed {r['config'].get('seed', 0)}: {dials[-1][0]} "
                      f"(pure noise under Adam would give {lo:.2f} to {hi:.2f})")
    used = any(d > max(0.5, hi) for d, lo, hi in dials) if dials else None
    if None in (gain, speedup, used):
        print("verdict: incomplete")
        return
    noise = 2 * b[1]
    kills = [why for bad, why in ((gain < -max(0.005, noise), "worse than B on text"),
                                  (gain < 0.004 and speedup < 1.3, "no text gain and no chain speed-up"),
                                  (all(d < max(0.1, lo) for d, lo, hi in dials), "dials held below the noise walk (unused)")) if bad]
    if kills:
        print("verdict: KILL (" + "; ".join(kills) + ")")
    elif gain >= max(0.010, noise) and speedup >= 2 and used:
        print("verdict: PASS")
    elif speedup >= 2 and gain < max(0.010, noise):   # the shortlist's PARK: a clear chain win (the pass line), no text gain
        print("verdict: PARK, do not ship (chain win without a text gain)")
    else:
        print("verdict: between the lines (neither pass nor kill)")


# ---------------------------------------------------------------- CPU checks
def checks():
    import warnings
    warnings.filterwarnings("ignore", "CUDA is not available")
    torch.manual_seed(0)
    failed = []

    def say(name, good, detail=""):
        print(f"{'PASS' if good else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
        if not good:
            failed.append(name)

    recipe = dict(rope=True, qknorm=True, swiglu=True, engram=(1,))

    # 1. address maths at r = 32 over a 520-position window
    T = 520
    big = base.make(Model, "10m", device="cpu", vocab=4096, context=T, **recipe).train()
    addr, w = big.addresses(64, T, "cpu")
    gram = addr[:, 0] @ addr[:, 0].transpose(1, 2)
    off = gram[:, ~torch.eye(T, dtype=torch.bool)]
    say("address codes have length 1", (addr.norm(dim=-1) - 1).abs().max() < 1e-5)
    say("Rot(w) maps addr_s to addr_s+1", torch.allclose(shift(addr[:, :, :-1], w), addr[:, :, 1:], atol=1e-4))
    say("false matches are about N(0, 1/r)", abs(off.std().item() - 32 ** -0.5) < 0.02,
        f"sd {off.std():.3f} (1/sqrt(32) = 0.177), largest {gram.masked_fill(torch.eye(T, dtype=torch.bool), -1).amax(-1).mean():.2f} per row on average")

    # 2. forced one-hot reads with 500+ distractor keys: position 20 and 515 read position 7, which had read 3
    hd, b, H = 64, 64, 6
    q, k, v = torch.randn(b, H, T, hd) * 0.1, torch.randn(b, H, T, hd) * 0.1, torch.randn(b, H, T, hd)
    u = F.normalize(torch.randn(hd), dim=0) * 30
    at = torch.tensor([20, 515])
    q[:, 0, at], k[:, 0, 7] = u, u
    P1 = torch.zeros(b, 2, T, 32)
    P1[:, 0, 7] = addr[:, 0, 3]
    decode = lambda P, pos: (P[:, 0, pos] @ addr[:, 0].transpose(1, 2)).argmax(-1)   # (b, len(pos))
    with torch.no_grad():
        outs = {calls: Model.pointer_attention(type("M", (), dict(hp=2, r=32, calls=calls, dials=big.dials))(), 1, q, k, v, addr, w, P1, P1 * 0)
                for calls in (1, 2)}
    a, R1, R2 = outs[2]
    say("one padded call equals two calls", all(torch.allclose(x, y, atol=1e-5) for x, y in zip(outs[1], outs[2])))
    say("register decodes to 7 (500+ distractors)", bool((decode(R1, at) == 7).all()), f"{(decode(R1, at) == 7).float().mean():.3f} of {b * 2} reads")
    say("slide decodes to 8", bool((decode(shift(R1, w), at) == 8).all()))
    say("second register (hop) decodes to 3", bool((decode(R2, at) == 3).all()))
    peak = (R1[:, 0, at] @ addr[:, 0].transpose(1, 2)).scatter(-1, torch.full((b, 2, 1), 7), -1.0).amax(-1)
    say("largest false peak stays well below the true match", peak.max() < 0.85, f"mean {peak.mean():.2f}, max {peak.max():.2f} (true 1.0); r = 32 kept")

    # 3. the three moves in the next block: content scores flat, one dial at 12 logits
    zero = torch.zeros(b, H, T, hd)
    for move, pos, want in (("keep", at, 7), ("hop", at, 3), ("slide", at + 1, 8)):
        dials = torch.zeros_like(big.dials)
        dials[2, DIALS.index(move), 0, 0] = 12.0
        m = type("M", (), dict(hp=2, r=32, calls=2, dials=dials))()
        with torch.no_grad():
            _, S1, _ = Model.pointer_attention(m, 2, zero, zero, zero, addr, w, R1, R2)
        mass = (S1[:, 0, pos] * addr[:, 0, want][:, None]).sum(-1)
        say(f"{move} move reads position {want}", bool((decode(S1, pos) == want).all()), f"attention there {mass.mean():.2f} on average")

    # 3b. the score formula itself against a naive reference: explicit scores, rotation by complex numbers
    torch.manual_seed(4)
    qq, kk, vv = (torch.randn(3, 4, 40, 32) for _ in range(3))
    a40, w40 = big.addresses(3, 40, "cpu")
    Q1, Q2, dd = torch.randn(3, 2, 40, 32) * 0.3, torch.randn(3, 2, 40, 32) * 0.3, torch.randn(3, 2, 2) * 3
    zc = torch.complex(*torch.cat((Q1[:, :, :1] * 0, Q1[:, :, :-1]), 2).double().chunk(2, -1)) * torch.exp(1j * w40.double())
    gain = lambda M, X: torch.einsum("gh,bhtr,bsr->bgts", M, X, a40[:, 0])
    s = qq @ kk.transpose(-1, -2) / 32 ** 0.5
    s[:, :2] += gain(dd[0], Q1) + gain(dd[1], Q2) + gain(dd[2], torch.cat((zc.real, zc.imag), -1).float())
    att = s.masked_fill(~torch.ones(40, 40, dtype=torch.bool).tril(), float("-inf")).softmax(-1)
    want = (att @ vv, att[:, :2] @ a40, att[:, :2] @ Q1)
    for calls in (1, 2):
        m = type("M", (), dict(hp=2, r=32, calls=calls, dials=dd[None]))()
        got = Model.pointer_attention(m, 0, qq, kk, vv, a40, w40, Q1, Q2)
        err = max((g - w_).abs().max().item() for g, w_ in zip(got, want))
        say(f"scores = content + KEEP.A + HOP.AA + SLIDE.A(t-1, s-1), outputs [o; P1; P2] (calls={calls})", err < 1e-4, f"max error {err:.1e}")

    # 4. switched off equals the recipe
    torch.manual_seed(1)
    plain = base.make(base.Model, "1m", device="cpu", vocab=4096, context=64, **recipe)
    x = torch.randint(0, 4096, (4, 64))
    for mode in ("eval", "train"):
        getattr(plain, mode)()
        want = plain.head(plain.features(x)).float()
        for args in (dict(hp=0), dict(calls=2), dict(calls=1)):
            m = base.make(Model, "1m", device="cpu", vocab=4096, context=64, **recipe, **args)
            missing = m.load_state_dict(plain.state_dict(), strict=False).missing_keys
            getattr(m, mode)()
            got = m.head(m.features(x)).float()
            same = torch.equal(got, want) if not args.get("hp", 2) else torch.allclose(got, want, atol=1e-5)
            say(f"{args} with dials at 0 reproduces the recipe ({mode})", same and missing == (["dials"] if m.hp else []),
                f"largest difference {(got - want).abs().max():.1e}")

    # 5. causality, with large random dials: a later piece changes no earlier output (scoring and training draws)
    for calls in (1, 2):
        m = base.make(Model, "1m", device="cpu", vocab=4096, context=64, **recipe, calls=calls)
        with torch.no_grad():
            m.dials.normal_(0, 4)
        for mode in ("eval", "train"):
            getattr(m, mode)()
            ok = True
            for j in (1, 17, 40, 63):
                y = x.clone()
                y[:, j:] = torch.randint(0, 4096, y[:, j:].shape)
                torch.manual_seed(5)
                h1 = m.features(x).float()
                torch.manual_seed(5)
                h2 = m.features(y).float()
                ok &= torch.allclose(h1[:, :j], h2[:, :j], atol=1e-5) and not torch.allclose(h1[:, j:], h2[:, j:])
            store = {}   # and no gradient path at all from a later piece's embedding to output 20
            hook = m.tokens.register_forward_hook(lambda mod, i, o: store.update(e=o) or o.retain_grad())
            m.features(x)[:, 20].float().sum().backward()
            hook.remove()
            g = store["e"].grad.abs().sum(-1)
            m.zero_grad(set_to_none=True)
            ok &= bool((g[:, 21:] == 0).all() and (g[:, :21] > 0).any())
            say(f"causal, calls={calls} ({mode})", ok)
    m.eval()
    say("scoring draws are fixed", torch.equal(m.features(x), m.features(x)))

    # 6. training on the capability tasks lowers the loss, and the dials get gradient from the first step
    torch.manual_seed(2)
    src = Source("bpe4096", 256, seed=0)
    m = base.make(Model, "1m", device="cpu", vocab=4096, context=256, **recipe)
    opts = base.optimizers(m, "muon", 2e-3)
    say("dials train as tables (5x rate, no weight decay)", any(any(q is m.dials for q in g["params"]) and g["lr"] == 1e-2
                                                              and g["weight_decay"] == 0 for o in opts for g in o.param_groups))
    losses = []
    for step in range(40):
        win = torch.from_numpy(src.next(16))
        loss, _ = m.loss(win[:, :-1], win[:, 1:])
        loss.backward()
        if step == 0:
            g = m.dials.grad.abs().amax(dim=(2, 3))
            say("dials get gradient at step 0", bool((g[1:, 0] > 0).all() and (g[2:, 1] > 0).all() and (g[1:, 2] > 0).all()),
                "keep and slide from block 1, hop from block 2 (block 0 has empty registers)")
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        losses.append(loss.item())
    say("40 training steps lower the loss", np.mean(losses[-5:]) < losses[0] - 0.5, f"{losses[0]:.2f} -> {np.mean(losses[-5:]):.2f}")
    say("probe logs the dials", set(m.probe()) >= {"keep max", "hop max", "slide max", "attention backend", "chain k=3", "span token"})

    # 7. the tasks: answers follow from the window, and the scorer reads the right positions
    rng = np.random.default_rng(3)
    wc, atc, kc = chain_windows(rng, 50, 257)
    ok = True
    for row, ks in zip(wc, kc):
        succ = dict(zip(row[0:144:3].tolist(), row[1:144:3].tolist()))
        ok &= len(succ) == 48 and all(row[p] == HOP1 + kk - 1 and row[p - 2] == ASK for p, kk in zip(atc, ks))
        for p, kk in zip(atc, ks):   # '? a k answer': the k marker is at p, the asked-about symbol at p - 1
            s = row[p - 1]
            for _ in range(kk):
                s = succ[s]
            ok &= s == row[p + 1]
    say("chain answers are the k-th successors", ok, f"{len(atc)} queries per window")
    ws, ats = span_windows(rng, 50, 257)
    ok = True
    for row in ws:
        name = row[-SPAN - 1]
        start = [p for p in range(len(row) - SPAN - 2) if row[p] == CUE and row[p + 1] == name]
        ok &= len(start) == 1 and (row[start[0] + 2: start[0] + 2 + SPAN] == row[-SPAN:]).all()
    say("span copy matches its named span", ok, f"{(257 - 2 * (SPAN + 2)) // (SPAN + 2)} distractor span(s) at ctx 256")
    batch = src.next(32)
    say("windows are int64 (count, ctx+1) with ids below 4096", batch.dtype == np.int64 and batch.shape == (32, 257) and batch.max() < 4096 and batch.min() >= 0)

    class Oracle:   # knows every window's next pieces: the scorer must then report 1.0 everywhere
        training = False
        def __init__(self, s):
            self.known = {}
            r = np.random.default_rng(12345)
            for wins in (chain_windows(r, 512, 257)[0], span_windows(r, 512, 257)[0]):
                self.known.update({tuple(row[:-1]): row[1:] for row in wins})
        def eval(self): pass
        def train(self, mode=True): pass
        def token_logprobs(self, idx, mask):
            y = torch.stack([torch.from_numpy(self.known[tuple(row.tolist())]) for row in idx])
            return F.one_hot(y[mask], 4096).float().log()
    res = src.evaluate(Oracle(src), "cpu")
    say("scorer gives a perfect model 1.0", all(v == 1.0 for v in res.values()), str(res))
    res = src.evaluate(base.make(Model, "1m", device="cpu", vocab=4096, context=256, **recipe), "cpu", windows=64)
    say("untrained model scores near chance", max(res.values()) < 0.2, str(res))

    # 8. torch.compile traces features() whole (no graph breaks), forward and backward, and matches eager
    m.train()
    try:
        f = torch.compile(m.features, fullgraph=True, backend="aot_eager")
        torch.manual_seed(9)
        h1 = f(x)
        h1.float().sum().backward()
        torch.manual_seed(9)
        say("compiles whole (aot_eager, CPU)", torch.allclose(h1.float(), m.features(x).float(), atol=1e-5))
    except Exception as e:   # noqa: BLE001
        say("compiles whole (aot_eager, CPU)", False, repr(e)[:300])

    # 9. widened reference: recipe at ffn_scale 1.5 does the same counted arithmetic as the pointer model at 1M, ctx 256
    from torch.utils.flop_counter import FlopCounterMode
    def flops(model):
        with FlopCounterMode(display=False) as fc:
            model.loss(win[:2, :-1], win[:2, 1:])[0].backward()
        return fc.get_total_flops()
    cost = {name: flops(base.make(Model, "1m", device="cpu", vocab=4096, context=256, **recipe, **kw).eval())
            for name, kw in (("recipe", dict(hp=0)), ("pointer", {}), ("wide", dict(hp=0, ffn_scale=1.5)))}
    say("widened recipe (ffn_scale 1.5) matches the pointer model's arithmetic", abs(cost["wide"] / cost["pointer"] - 1) < 0.05,
        f"pointer {cost['pointer'] / cost['recipe']:.3f}x the recipe, widened {cost['wide'] / cost['recipe']:.3f}x")

    # 10. report() on made-up logs: B found by config under another plan's name, the dial lines read against the noise walk
    import contextlib, io, json, tempfile
    sys.path.insert(0, str(base.RESEARCH / "nls"))
    import nls_lab
    R = {k: v for k, v in RECIPE_TEXT.items() if k != "seconds"}
    def logs(gain, at, dial):
        run = lambda name, size, cfg, pl=1.0, probes=(), steps=5000: dict(name=name, size=size, config=cfg, per_letter=pl,
                                                                         tokens_per_s=1e5, peak_GB=5, probes=list(probes), evals={}, steps=steps)
        dp = lambda blocks: {**{f"{d} max": dial for d in DIALS}, "dials by block": [[0, 0, 0]] + [[dial] * 3] * (blocks - 1)}
        rows = [run("unattended_recipe", "10m-bpe4096", dict(RECIPE_TEXT, seed=s), pl=1 + j) for s, j in ((0, 0), (1, .002), (2, -.002))]
        rows += [run("pointer_full", "10m-bpe4096", dict(R, mech="pointer", args={}, seconds=600, seed=s), pl=1 + j - gain * math.log(2),
                     probes=[dp(6)], steps=3600) for s, j in ((0, 0), (1, .002), (2, -.002))]
        rows += [run(n, "1m-bpe4096", dict(R, mech="pointer", seed=s), probes=[{"step": t, "chain k=3": 0.95 * (t >= a), **(dp(4) if n == "pointer_cap" else {})}
                     for t in range(250, 5001, 250)]) for s in (0, 1) for n, a in (("pointer_cap", at), ("pointer_cap_wide", 3000))]
        return rows
    with tempfile.TemporaryDirectory() as tmp:
        nls_lab.RUNS, ok = Path(tmp) / "runs.jsonl", True
        for rows, want in (([], "incomplete"), (logs(0.02, 1000, 3.0), "PASS"), (logs(0.002, 1000, 3.0), "PARK"),
                           (logs(0.02, 1000, 0.9), "between the lines"), (logs(0.001, 3000, 3.0), "KILL (no text gain"),
                           (logs(0.02, 1000, 0.05), "KILL (dials")):
            nls_lab.RUNS.write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                report()
            ok &= f"verdict: {want}" in out.getvalue()
    say("report verdicts on made-up logs (incomplete, PASS, PARK, between, both KILLs)", ok)

    print("ALL PASS" if not failed else f"FAILED: {failed}")
    return not failed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:] == ["report"]:
        report()
    else:
        sys.exit(0 if checks() else 1)
