"""I04 Unattended Credit (research/nls/invent/shortlist.md). The forward pass is unchanged; only the gradient that
attention sends into its scores (and so into queries and keys) changes. With A the attention weights, g_i the
gradient at output i and C[i,j] = g_i . v_j:
    exact:  dS = A * (C - sum_j A C)
    here:   dS = (1-lam) * A * (C - sum_j A C) + lam * U * (C - sum_j U C),   U[i,j] = 1/(i+1) for j <= i
so an ignored but useful earlier piece still hears that it would have helped. Built as the plain fused attention call
(its inputs and output pass through two identity autograd functions: views, no forward work, no extra memory). One
scales the fused call's query/key gradient by (1-lam); the other adds lam x the uniform part as a few causal-masked
matmuls in the backward, the same t x t x d shape as attention's own backward. Values, MLPs, norms and head stay exact.
lam = lam0 x the harness's learning-rate factor (warm-up, then cosine), so it reaches zero at the end of the run.

    args:  lam0 (0.25), rows (128: query rows per block of the uniform part; a block multiplies only the keys it can
           see, so t=256 does 3/4 of the dense t x t work and t=512 5/8; any value gives the same result),
           probe_every (250 steps; 0 = harness marks only)
    probe: copy score (loss on the second copy of a repeated random 32-piece string), per-head attention entropy
           on held-out text (1.0 = fully even), per-head induction score (attention from the second copy to the
           piece after the first occurrence), logged every probe_every steps and at each harness mark.
    CPU checks:  CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/unattended.py
    rules:       python -P research/nls/mech/unattended.py report     (gate and full-test verdicts from logs/runs.jsonl)
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402
from base import arch  # noqa: E402


class KeepGrad(torch.autograd.Function):
    """Identity on q and k (views of them: no copy, no saved memory); their gradient is scaled by (1 - lam)."""
    @staticmethod
    def forward(ctx, q, k, lam):
        ctx.save_for_backward(lam)
        return q.view_as(q), k.view_as(k)

    @staticmethod
    def backward(ctx, dq, dk):
        keep = 1 - ctx.saved_tensors[0]
        return keep * dq, keep * dk, None


class UniformCredit(torch.autograd.Function):
    """Identity on the attention output a (a view). Backward hands a's gradient g on unchanged and adds lam x the
    query/key gradient of causal attention with uniform weights U[i,j] = 1/n_i (n_i = i + 1), as explicit matmuls:
        C = g v^T,   dS[i,j] = (C[i,j] - mean_{j'<=i} C[i,j']) / n_i  for j <= i (else 0),   dq = s dS k,   dk = s dS^T q
    Query rows go in blocks of `rows`, each against only the keys it can see (rows lo..hi-1: keys 0..hi-1).
    Matmuls run in the input dtype (bfloat16 on the GPU, float32 accumulation); the mean and its subtraction in float32,
    inside one fused pass over C. Values get nothing here: their gradient comes exact from the fused attention.
    k and v are first centred by their window mean: exact (rows of dS sum to zero over j, and a shift of v shifts a
    row of C by a constant), and without it a shared key/value direction cancels in bfloat16 (CPU check: at an offset
    of 10 spreads the backward's own error is 0.4% centred, about 2.5% not). The centring reads later positions,
    but only through rounding: exact in float64, about 0.5% of an early query's credit in bf16 (the backward's own
    error); harmless, as exact backprop's dq_i already depends on later positions through g_i."""
    @staticmethod
    def forward(ctx, a, q, k, v, lam, rows):
        ctx.save_for_backward(q, k, v, lam)
        ctx.rows = rows
        return a.view_as(a)

    @staticmethod
    def backward(ctx, g):
        q, k, v, lam = ctx.saved_tensors
        t, wt = q.shape[2], torch.float64 if q.dtype == torch.float64 else torch.float32
        k, v = k - k.mean(2, keepdim=True), v - v.mean(2, keepdim=True)
        f = lam.to(wt) * q.shape[-1] ** -0.5
        at = [*range(0, t, ctx.rows), t]
        dq, dk = [], 0
        for lo, hi in zip(at, at[1:]):
            i = torch.arange(lo, hi, device=q.device)[:, None]
            seen = torch.arange(hi, device=q.device) <= i
            n = (i + 1).to(wt)
            C = torch.where(seen, (g[:, :, lo:hi] @ v[:, :, :hi].mT).to(wt), 0)
            dS = torch.where(seen, (C - C.sum(-1, keepdim=True) / n) * (f / n), 0).to(q.dtype)
            dq.append(dS @ k[:, :, :hi])
            dk = dk + F.pad(dS.mT @ q[:, :, lo:hi], (0, 0, 0, t - hi))
        return g, torch.cat(dq, 2), dk, None, None, None


def credit_attention(q, k, v, lam, rows=128):
    """Causal attention whose forward is exactly F.scaled_dot_product_attention; its query/key gradient is
    (1-lam) x exact + lam x the uniform-weight one. lam: a 0-dim tensor (a buffer, so torch.compile never re-traces)."""
    with arch.sdpa_kernel(arch.ATTENTION, set_priority=True):
        if not (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # RoPE's float32 tables leave q, k in float32 on the GPU (v is bf16); autocast would cast them inside the fused
        # call. Cast here instead (the same cast, so the same forward): the rule then saves the bf16 q, k the fused call
        # saves (not 0.56 GB of float32 copies at 10M) and its dq, dk matmuls run in bf16, not TF32.
        q, k = q.to(v.dtype), k.to(v.dtype)
        a = F.scaled_dot_product_attention(*KeepGrad.apply(q, k, lam), v, is_causal=True)
    return UniformCredit.apply(a, q, k, v, lam, rows)


class UBlock(arch.Block):
    """arch.Block with the attention call replaced (same parameters and names)."""
    def forward(self, x, cos, sin, x0=None, v0=None):
        b, t, w = x.shape
        if x0 is not None:
            x = x + self.a * x0
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, -1, self.hd).transpose(1, 3).unbind(2)
        if v0 is not None:
            v = v + self.b * (v0 - v)
        if self.c.qknorm:
            q, k = self.qn(q), self.kn(k)
        if self.c.rope:
            q, k = arch.rope(q, cos, sin), arch.rope(k, cos, sin)
        if self.tap is not None:   # probes only (eager, no grad)
            self.tap(q, k)
        a = credit_attention(q, k, v, self.lam, self.rows)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, w))
        h = self.up(self.n2(x))
        if self.gated:
            h = F.silu(h[..., : h.shape[-1] // 2]) * h[..., h.shape[-1] // 2:]
        else:
            h = F.relu(h).square() if self.c.relu2 else F.gelu(h)
        x = x + self.down(h)
        return (x, v) if self.c.skips else x


# ---------------------------------------------------------------- probes
def attention(q, k):
    """Explicit causal attention weights (b, h, t, t), float32: probes only."""
    with torch.autocast("cuda", enabled=False):
        t = q.shape[2]
        s = (q.float() @ k.float().mT) * q.shape[-1] ** -0.5
        return s.masked_fill(~torch.ones(t, t, dtype=torch.bool, device=q.device).tril(), float("-inf")).softmax(-1)


def entropy(a):
    """Per head: attention entropy / log(number of visible positions), averaged over rows 1.. (1.0 = fully even)."""
    n = torch.arange(1, a.shape[-1] + 1, device=a.device, dtype=a.dtype)
    h = -(a * a.clamp_min(1e-30).log()).sum(-1)
    return (h[..., 1:] / n[1:].log()).mean((0, 2))


def induction(a, length):
    """Per head: weight from the second copy's piece m to the piece after its first occurrence (m + 1)."""
    return a[:, :, torch.arange(length, 2 * length - 1), torch.arange(1, length)].mean((0, 2))


PIECES = {1024: "bpe1024", 4096: "bpe4096", 16384: "bpe16384", 50304: "gpt2", 65536: "phrase65k"}


def probe_batches(c, count=8, copies=16, length=32):
    """8 held-out text windows (the pieces' val.bin; for bytes a held-out megabyte of the text, as lab.Windows) and
    16 random 32-piece strings, each written twice. Fixed seeds, so every run and every probe sees the same ones."""
    root = base.RESEARCH.parent
    if c.vocab in PIECES:
        data = np.memmap(root / "data/pieces" / PIECES[c.vocab] / "val.bin", dtype=np.uint16, mode="r")
    else:
        data = np.memmap(root / "data/corpus/mix_v2.txt", dtype=np.uint8, mode="r")[99 << 20: 100 << 20]
    at = np.random.default_rng(7).integers(0, len(data) - c.context, count)
    text = torch.from_numpy(data[at[:, None] + np.arange(c.context)].astype(np.int64))
    r = torch.randint(0, c.vocab, (copies, length), generator=torch.Generator().manual_seed(1234))
    return text, torch.cat((r, r), 1)


class Model(base.Model):
    def __init__(self, c, lam0=0.25, rows=128, probe_every=250):
        super().__init__(c, lam0=lam0, rows=rows, probe_every=probe_every)
        self.lam0, self.probe_every = lam0, probe_every
        for blk in self.blocks:
            blk.__class__ = UBlock
            blk.tap, blk.rows = None, rows
            blk.register_buffer("lam", torch.tensor(float(lam0)), persistent=False)
        self.history, self.seen, self.batches = [], set(), None

    def before_step(self, idx, step, share):
        """lam = lam0 x the harness's rate factor (2% warm-up, then cosine); share = step / steps gives steps back.
        share 0 (step 0, and the harness's untimed passes at rate 0): lam 0."""
        lam = 0.0
        if share:
            warm = max(1, round(step / share) // 50)
            lam = self.lam0 * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * share))
        for blk in self.blocks:
            blk.lam.fill_(lam)
        if self.probe_every and step % self.probe_every == 0 and step not in self.seen:
            self.seen.add(step)
            self.history.append({"step": step, **self.measure()})

    def probe(self):
        out = {"lam": round(float(self.blocks[0].lam), 4), **self.measure(), "history": self.history}
        self.history = []
        return out

    @torch.no_grad()
    def measure(self):
        dev = self.tokens.weight.device
        if self.batches is None:
            self.batches = [x.to(dev) for x in probe_batches(self.c)]
        text, copy = self.batches
        length = copy.shape[1] // 2

        def run(x, stat):
            out = []
            for blk in self.blocks:
                blk.tap = lambda q, k: out.append(stat(attention(q, k)))
            try:
                h = self.features(x)
            finally:
                for blk in self.blocks:
                    blk.tap = None
            return h, torch.stack(out)

        _, ent = run(text, entropy)
        h, ind = run(copy[:, :-1], lambda a: induction(a, length))
        per = F.cross_entropy(self.head(h).float().flatten(0, 1), copy[:, 1:].flatten(), reduction="none").view(len(copy), -1)
        nested = lambda m: [[round(float(v), 3) for v in row] for row in m]
        return {"copy": round(per[:, length:].mean().item(), 4), "copy_first": round(per[:, : length - 1].mean().item(), 4),
                "entropy": nested(ent), "induction": nested(ind)}


# ---------------------------------------------------------------- verdicts from the run log
RECIPE = {"muon": True, "rope": True, "qknorm": True, "swiglu": True, "engram": True, "lr": 0.008, "seconds": 600}   # B at D's rate


def onset(r):
    """First logged step at which the copy loss is below half the first-copy loss (None: never)."""
    pts = sorted((q for p in r["probes"] for q in p["history"] + [p]), key=lambda q: q["step"])
    return next((q["step"] for q in pts if q["copy"] < 0.5 * q["copy_first"]), None), pts


def report():
    import statistics as st
    sys.path.insert(0, str(base.RESEARCH / "nls"))
    import nls_lab
    rows = nls_lab.records()
    pick = lambda name, **kw: [r for r in rows if r["name"] == name and all(r["config"].get("args", {}).get(k, r["config"].get(k)) == v for k, v in kw.items())]
    g0, g1 = pick("unattended_gate", lam0=0), pick("unattended_gate", lam0=0.25)
    if g0 and g1:
        (on0, pts0), (on1, _) = onset(g0[-1]), onset(g1[-1])
        last = pts0[-1]["induction"]
        top = max(max(row) for row in last)
        heads = [(i, j) for i, row in enumerate(last) for j, v in enumerate(row) if v >= 0.5 * top]
        flat = [q for q in pts0 if 100 <= q["step"] < (on0 or 10**12)] or pts0
        even = {f"L{i}H{j}": round(st.mean(q["entropy"][i][j] for q in flat), 3) for i, j in heads}
        all_even = all(v >= 0.9 for v in even.values())
        earlier = on1 is not None and (on0 is None or on1 <= 0.9 * on0)
        print(f"gate: copy onset lam=0 at {on0}, lam=0.25 at {on1}; copy heads (induction >= half the best {top:.2f}) "
              f"entropy over the flat stretch {even}")
        print("gate: " + ("STOP (heads still even and no earlier copying)" if all_even and not earlier else "GO"))
    sp = {bool(r["config"].get("mech")): r["tokens_per_s"] for r in rows if r["name"] == "unattended_speed"}
    if len(sp) == 2:
        slow = sp[False] / sp[True] - 1   # step time above the recipe's
        print(f"speed: step time {slow:+.1%} vs the recipe at 10M ({'KILL: build is wrong' if slow > 0.05 else 'OK'})")
    for r in pick("unattended_sweep"):
        print(f"sweep: lam0={r['config']['args']['lam0']}: per letter {r['per_letter']:.4f}")
    # B and A are the coordinator's shared text baselines, found by config whatever their run name; one row per seed
    by_seed = lambda rs: list({r["config"].get("seed", 0): r for r in rs}.values())
    plain = lambda r, size, drop: (r["size"] == size and not r["config"].get("mech")
                                   and nls_lab.label({k: v for k, v in r["config"].items() if k not in drop}))
    B = by_seed(r for r in rows if plain(r, "10m-bpe4096", {"seed"}) == nls_lab.label(RECIPE))
    normal = {}
    for r in rows:
        if plain(r, "10m-gpt2", {"seed", "lr"}) == "seconds=600":
            normal.setdefault(r["config"].get("lr"), []).append(r)
    A = min((by_seed(rs) for rs in normal.values()), key=lambda rs: st.mean(r["per_letter"] for r in rs), default=[])   # at its best rate
    D, D0 = by_seed(pick("unattended_full")), pick("unattended_d0")
    d_seed0 = next((r for r in D if r["config"].get("seed", 0) == 0), None)
    if len(B) >= 2 and len(D) >= 2 and D0 and A and d_seed0:
        b, d, a = [r["per_letter"] for r in B], [r["per_letter"] for r in D], st.mean(r["per_letter"] for r in A)
        gain, spread = 1 - st.mean(d) / st.mean(b), max(st.stdev(b), st.stdev(d))
        vs_d0 = 1 - d_seed0["per_letter"] / D0[-1]["per_letter"]
        on_d, on_d0 = onset(d_seed0)[0], onset(D0[-1])[0]
        quicker = on_d is not None and (on_d0 is None or on_d <= 0.75 * on_d0)
        slow = st.mean(r["tokens_per_s"] for r in B) / st.mean(r["tokens_per_s"] for r in D) - 1   # step time above B's
        print(f"full: D {st.mean(d):.4f} vs B {st.mean(b):.4f} ({gain:+.2%}, gap/std {(st.mean(b) - st.mean(d)) / spread:.1f}); "
              f"D vs D0 {vs_d0:+.2%} (steps {d_seed0['steps']} vs {D0[-1]['steps']}); copy onset {on_d} vs {on_d0}; "
              f"A {a:.4f} (lr {A[0]['config'].get('lr')}); step time {slow:+.1%}")
        if abs(d_seed0["steps"] / D0[-1]["steps"] - 1) > 0.01:
            print("full: warning: D seed 0 and D0 differ by more than 1% in steps (timing noise), so 'equal steps' is approximate")
        passed = gain >= 0.01 and st.mean(b) - st.mean(d) > 2 * spread and quicker and st.mean(d) < a and slow <= 0.05
        killed = vs_d0 < 0.005 or st.mean(d) > st.mean(b) or slow > 0.05
        print("full: " + ("PASS" if passed else "KILL" if killed else "neither pass nor kill (no gain worth a bigger size)"))


# ---------------------------------------------------------------- CPU checks
class _MixedSoftmax(torch.autograd.Function):
    """Reference: an explicit t x t softmax whose backward is the mixed rule, written straight from the formula."""
    @staticmethod
    def forward(ctx, S, lam):
        A = S.softmax(-1)
        ctx.save_for_backward(A)
        ctx.lam = lam
        return A

    @staticmethod
    def backward(ctx, C):
        A, = ctx.saved_tensors
        t = A.shape[-1]
        U = torch.ones(t, t, dtype=A.dtype).tril() / torch.arange(1, t + 1, dtype=A.dtype)[:, None]
        return ((1 - ctx.lam) * A * (C - (A * C).sum(-1, keepdim=True))
                + ctx.lam * U * (C - (U * C).sum(-1, keepdim=True))), None


def _reference(q, k, v, lam):
    t = q.shape[2]
    S = (q @ k.mT) * q.shape[-1] ** -0.5
    S = S.masked_fill(~torch.ones(t, t, dtype=torch.bool).tril(), float("-inf"))
    return _MixedSoftmax.apply(S, lam) @ v


def _grads(fn, q, k, v, g):
    q, k, v = (x.detach().clone().requires_grad_() for x in (q, k, v))
    (fn(q, k, v) * g).sum().backward()
    return q.grad, k.grad, v.grad


def _model(lam0=None, seed=0, **kw):
    torch.manual_seed(seed)
    cfg = dict(vocab=4096, context=64, modern=False, rope=True, qknorm=True, swiglu=True, engram=(1,))
    cfg.update(kw)
    if lam0 is None:
        return base.make(base.Model, "1m", device="cpu", **cfg)
    return base.make(Model, "1m", device="cpu", lam0=lam0, rows=24, probe_every=2, **cfg)


def checks():
    results = []

    def say(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")

    torch.manual_seed(0)
    tri = torch.ones(37, 37, dtype=torch.bool).tril()
    # 1. gradients of the built version equal the explicit-matrix reference (float64), and plain autograd at lam=0,
    #    for any block length (37 query rows in one block, in uneven blocks of 16 or 12, or one per row)
    q, k, v, g = (torch.randn(2, 3, 37, 8, dtype=torch.float64) for _ in range(4))
    q, k = q * 2, k * 2   # sharper than uniform, so the two parts of the rule really differ
    plain = _grads(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True), q, k, v, g)
    for lam in (0.0, 0.25, 1.0):
        lt = torch.tensor(lam, dtype=torch.float64)
        ref = _grads(lambda q, k, v: _reference(q, k, v, lam), q, k, v, g)
        built = {r: _grads(lambda q, k, v: credit_attention(q, k, v, lt, r), q, k, v, g) for r in (64, 16, 12, 1)}
        err = max((a - b).abs().max().item() / b.abs().max().item() for bs in built.values() for a, b in zip(bs, ref))
        say(f"dq, dk, dv equal the explicit reference at lam={lam} (blocks of 64, 16, 12, 1 rows)", err < 1e-9, f"max relative error {err:.1e}")
        if lam == 0.0:
            err = max((a - b).abs().max().item() for bs in built.values() for a, b in zip(bs, plain))
            say("lam=0 equals plain attention backprop", err < 1e-12, f"max error {err:.1e}")
        else:
            say(f"lam={lam}: dv stays exact, dq differs", torch.allclose(built[12][2], plain[2], atol=1e-12)
                and not torch.allclose(built[12][0], plain[0], atol=1e-6))
    # real sizes, head width 64, blocks of 128 rows: t=256 (2 blocks), t=512 (4). float64: equals the reference at lam 0 and 0.5 and plain
    # autograd at lam 0; bfloat16 (the GPU's dtype) within 2% of float64
    for t in (256, 512):
        Q4 = [torch.randn(2, 2, t, 64, dtype=torch.float64) * s for s in (3, 3, 1, 1)]
        e64 = 0.0
        for lam in (0.0, 0.5):
            ref = _grads(lambda q, k, v: _reference(q, k, v, lam), *Q4)
            ex = _grads(lambda q, k, v: credit_attention(q, k, v, torch.tensor(lam, dtype=torch.float64)), *Q4)
            e64 = max(e64, max(((a - b).norm() / b.norm()).item() for a, b in zip(ex, ref)))
        p0 = _grads(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True), *Q4)
        e0 = max((a - b).abs().max().item() for a, b in zip(_grads(lambda q, k, v: credit_attention(q, k, v, torch.tensor(0.0, dtype=torch.float64)), *Q4), p0))
        low = _grads(lambda q, k, v: credit_attention(q, k, v, torch.tensor(0.5)), *(z.bfloat16() for z in Q4))
        err = max(((a.double() - b).norm() / b.norm()).item() for a, b in zip(low, ref))
        say(f"t={t}, width 64: float64 equals the reference (lam 0, 0.5) and plain autograd (lam 0); bfloat16 within 2%",
            e64 < 1e-12 and e0 < 1e-12 and err < 0.02 and all(a.dtype == torch.bfloat16 for a in low),
            f"float64 {e64:.1e}, vs plain {e0:.1e}, bfloat16 {err:.1e}")
    # keys and values sharing a direction 10x their spread (trained models have such offsets), uniform part alone
    # (lam = 1), bfloat16 at t=256: the backward's own error (against float64 maths on the same bfloat16-rounded inputs)
    # stays at bfloat16 output rounding (uncentred: about 2.5%), the total near the inputs' own rounding (2.2%)
    Q4 = [torch.randn(2, 2, 256, 64, dtype=torch.float64) for _ in range(4)]
    Q4[1], Q4[2] = Q4[1] + 10 * torch.randn(64, dtype=torch.float64), Q4[2] + 10 * torch.randn(64, dtype=torch.float64)
    low = _grads(lambda q, k, v: credit_attention(q, k, v, torch.tensor(1.0)), *(z.bfloat16() for z in Q4))[:2]
    own = max(((a.double() - b).norm() / b.norm()).item() for a, b in
              zip(low, _grads(lambda q, k, v: _reference(q, k, v, 1.0), *(z.bfloat16().double() for z in Q4))[:2]))
    err = max(((a.double() - b).norm() / b.norm()).item() for a, b in zip(low, _grads(lambda q, k, v: _reference(q, k, v, 1.0), *Q4)[:2]))
    say("bfloat16, keys and values offset by 10 spreads: uniform-part dq, dk own error under 1%, total under 4%", own < 0.01 and err < 0.04,
        f"own {own:.1e}, total {err:.1e}")
    lt = torch.tensor(0.25, dtype=torch.float64)
    off = credit_attention(q, k, v, lt, 16)   # no gradient wanted: the plain fused call
    say("forward with the rule on is bitwise the plain attention", torch.equal(off, credit_attention(q.requires_grad_(), k.requires_grad_(), v, lt, 16)))
    q, k = q.detach(), k.detach()

    # 3. the rule's maths: rows sum to zero (no shift), and each row is a descent direction in score space
    t = 37
    A = (q @ k.mT * 8 ** -0.5).masked_fill(~tri, float("-inf")).softmax(-1)
    C = g @ v.mT
    U = tri.double() / torch.arange(1, t + 1, dtype=torch.float64)[:, None]
    exact = A * (C - (A * C).sum(-1, keepdim=True))
    new = 0.75 * exact + 0.25 * U * (C - (U * C).sum(-1, keepdim=True))
    say("new score gradient: rows sum to zero", new.sum(-1).abs().max().item() < 1e-12)
    say("new score gradient: every row has a non-negative dot with the exact one",
        (new * exact).sum(-1).min().item() >= -1e-12, f"smallest {(new * exact).sum(-1).min().item():.2e}")

    # 4. off equals base: lam0 = 0 gives the base model's loss and every gradient
    x = torch.randint(0, 4096, (4, 64))
    m0, mb = _model(0.0), _model(None)
    say("same parameter names and starting values as the base model",
        all(torch.equal(a, b) for a, b in zip(m0.state_dict().values(), mb.state_dict().values()))
        and list(m0.state_dict()) == list(mb.state_dict()))
    l0, _ = m0.loss(x[:, :-1], x[:, 1:])
    lb, _ = mb.loss(x[:, :-1], x[:, 1:])
    l0.backward(), lb.backward()
    gerr = max((a.grad - b.grad).abs().max().item() for a, b in zip(m0.parameters(), mb.parameters()))
    say("lam0=0: loss and all gradients equal the base model", l0.item() == lb.item() and gerr == 0.0,
        f"loss {l0.item():.6f} vs {lb.item():.6f}, max gradient difference {gerr:.1e}")
    m25 = _model(0.25)
    l25, _ = m25.loss(x[:, :-1], x[:, 1:])
    l25.backward()
    qk = m25.blocks[0].qkv.weight.grad[:256] - mb.blocks[0].qkv.weight.grad[:256]
    say("lam0=0.25: loss identical to base, query/key gradients changed", l25.item() == lb.item() and qk.abs().max().item() > 1e-6)

    # 5. causality: outputs at <= t ignore later pieces; a loss on early positions sends nothing to later ones
    m = _model(0.5)
    y = x.clone()
    y[:, 40:] = torch.randint(0, 4096, (4, 24))
    h1, h2 = m.feats(x), m.feats(y)
    say("causal forward (training mode, rule on): positions < 40 unchanged by later pieces", torch.equal(h1[:, :40], h2[:, :40]))
    keep = []

    def grab(mod, inp, out):
        out.retain_grad()
        keep.append(out)
    hook = m.tokens.register_forward_hook(grab)
    per = m.loss(x[:, :-1], x[:, 1:])[1]
    per[:, :30].sum().backward()
    hook.remove()
    leak = keep[0].grad[:, 30:].abs().max().item()
    say("causal backward: a loss on positions < 30 gives later positions zero gradient", leak == 0.0, f"max {leak:.1e}")
    q2, k2, v2 = (z.clone() for z in (q, k, v))
    k2[:, :, 20:], v2[:, :, 20:] = torch.randn(2, 3, 17, 8, dtype=torch.float64), torch.randn(2, 3, 17, 8, dtype=torch.float64)
    fn = lambda q, k, v: credit_attention(q, k, v, torch.tensor(0.5, dtype=torch.float64), 16)
    d1, d2 = _grads(fn, q, k, v, g)[0][:, :, :20], _grads(fn, q2, k2, v2, g)[0][:, :, :20]
    err = ((d1 - d2).abs().max() / d1.abs().max()).item()
    say("the rule's credit for query i reads keys and values <= i only (float64; the centring adds rounding only)",
        err < 1e-12, f"max relative change {err:.1e}")

    # 6. torch.compile traces the custom backward (aot_eager: autograd tracing without a C++ compiler)
    torch._dynamo.reset()
    mc = _model(0.25)
    me = _model(0.25)
    mc.compiled_features = torch.compile(mc.features, backend="aot_eager")
    lc, _ = mc.loss(x[:, :-1], x[:, 1:])
    le, _ = me.loss(x[:, :-1], x[:, 1:])
    lc.backward(), le.backward()
    cerr = max((a.grad - b.grad).abs().max().item() for a, b in zip(mc.parameters(), me.parameters()))
    for blk in mc.blocks:
        blk.lam.fill_(0.1)   # a new lam must not need a new trace
    mc.loss(x[:, :-1], x[:, 1:])[0].backward()
    say("compiled (aot_eager) loss and gradients equal eager", abs(lc.item() - le.item()) < 1e-5 and cerr < 1e-5, f"max {cerr:.1e}")

    # 7. lam follows the cosine decay; a few training steps lower the loss; probes are logged
    m = _model(0.5)
    lams = []
    steps = 1000   # the harness: warm = steps // 50, factor = min(1, (step + 1) / warm) x cosine
    for step in (0, 9, 19, 500, 999):
        m.before_step(x, step, step / steps)
        lams.append(float(m.blocks[0].lam))
    want = [0.0] + [0.5 * min(1, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / steps)) for s in (9, 19, 500, 999)]
    say("lam = lam0 x the harness's rate factor (warm-up and cosine)", max(abs(a - b) for a, b in zip(lams, want)) < 1e-6,
        f"{[round(v, 4) for v in lams]}")
    m.seen.clear()
    m.history.clear()
    opts = base.optimizers(m, "muon", 2e-3)
    losses = []
    for step in range(8):
        with torch.no_grad():
            m.before_step(x[:, :-1], step, step / 8)
        loss, _ = m.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        losses.append(loss.item())
    say("8 training steps lower the loss", losses[-1] < losses[0] - 0.05, f"{losses[0]:.3f} -> {losses[-1]:.3f}")
    p = m.probe()
    layers, heads = m.c.layers, m.c.heads
    shapes = all(len(p[key]) == layers and all(len(row) == heads for row in p[key]) for key in ("entropy", "induction"))
    say("probe: entropy and induction per layer x head, history every 2 steps", shapes and [q["step"] for q in p["history"]] == [0, 2, 4, 6]
        and math.isfinite(p["copy"]) and p["history"][0]["copy_first"] > 5, f"copy {p['copy']}, first copy {p['copy_first']}")
    even = tri.double()[None, None] / torch.arange(1, 38, dtype=torch.float64)[:, None]
    fresh = _model(0.25).probe()
    say("probe entropy: 1 for even attention, 0 for attention on one piece",
        abs(entropy(even).item() - 1) < 1e-9 and entropy(torch.eye(37, dtype=torch.float64)[None, None]).item() < 1e-9,
        f"untrained model's heads {min(min(r) for r in fresh['entropy']):.3f} to {max(max(r) for r in fresh['entropy']):.3f} "
        "(QK-norm gives scores of spread ~1 at the start, so attention is not fully even even then)")
    say("probe: held-out text comes from val.bin", m.batches[0].shape == (8, 64) and int(m.batches[0].max()) < 4096)

    # 8. memory: what the rule adds to the saved activations of the 10M model at batch 128 x 256, with the CPU's fused
    #    attention kernel, which (like cuDNN on the GPU) saves q, k, v as given; the CPU's math fallback saves scaled
    #    copies instead, which would make the rule's own saved q, k look extra. Under bf16 autocast, as on the GPU:
    #    there RoPE leaves q, k in float32 and the fused call saves bf16 casts of them
    def saved(model):
        total, seen = 0, set()

        def pack(tensor):
            nonlocal total
            key = (tensor.untyped_storage().data_ptr(), tensor.dtype)
            if key not in seen:
                seen.add(key)
                total += tensor.untyped_storage().nbytes()
            return tensor
        z = torch.randint(0, 4096, (4, 257))
        fused, arch.ATTENTION = arch.ATTENTION, [arch.SDPBackend.FLASH_ATTENTION]
        try:
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), torch.autocast("cpu", dtype=torch.bfloat16):
                model.loss(z[:, :-1], z[:, 1:])
        finally:
            arch.ATTENTION = fused
        return total
    cfg = dict(vocab=4096, context=256, rope=True, qknorm=True, swiglu=True, engram=(1,), modern=False)
    torch.manual_seed(0)
    big_b = base.make(base.Model, "10m", device="cpu", **cfg)
    torch.manual_seed(0)
    big_m = base.make(Model, "10m", device="cpu", lam0=0.25, **cfg)
    extra = (saved(big_m) - saved(big_b)) * 32 / 2**30   # 4 -> 128 sequences
    # transient, one layer at a time in the backward: the last query block's C and dS, (128 x 6) x 128 x t, bf16 each
    say("10M at 128 x 256: the rule adds no saved memory (recipe measured 4.83 GB)", extra < 0.01,
        f"{extra:.3f} GB more saved for the backward pass; transient t x t blocks about 0.1 GB compiled, 0.4 GB eager")
    print(f"{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        sys.exit(0 if checks() else 1)
