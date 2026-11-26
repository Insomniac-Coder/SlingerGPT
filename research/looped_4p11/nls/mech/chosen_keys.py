"""I22 Chosen Keys (research/nls/invent/shortlist.md): a learned pointer picks earlier positions; a FIXED hash of
(chosen earlier piece's signature, current local signature) addresses rows of a big table; rows are added to the stream.

One module in front of block 2 (the recipe's Engram stays in front of block 1). Per position i:
  signatures (no gradient)  s1 = x_i, s2 = hash(x_{i-1}, x_i), s3 = hash(x_{i-2}, x_{i-1}, x_i)
  rarity r_j                min(1, -log2(count(s2_j) / total) / 20) from a count-min sketch of EARLIER training batches
  pointer (one 32-wide head) S_ij = alpha * cos(q_i, k_j) + beta * r_j for j <= i - 2, rotary q and k
  candidates                J_i = top-3 of S_i (+ Gumbel noise in training); a_i = softmax(S_iJ, s_null)[:3]
  address                   per candidate two recipes (s2_j, s1_i) and (s3_j, s2_i), two hashes each -> 4 signed rows
  fusion                    h_i += sum_c a_ic * sigmoid(<n(h_i), n(W_g z_ic)> / sqrt(D)) * W_v z_ic
All hashes are (a * key + b) mod (2^31 - 1) with constants below 2^31, so int64 never overflows on any backend.

args: mode = "learned" (D) | "rand" (D-rand: random earlier positions) | "skip" (D-skip: i-2, i-3, i-4) |
      "rule" (D-rule: the three rarest earlier positions, ties to the most recent; no learned pointer);
      rows_log2 = 18 (each of the 4 sub-tables has 2^rows_log2 rows of 16 numbers).
probe(): pointer mass on the subject's name at the value positions of held-out fact prompts (facts.EVAL wordings:
"mass_name") and of one training wording per attribute ("mass_name_train"), logged at every mark and once before the
first step ("..._step0"). The gate's stall test reads mass_name_train; the full test's 60% line reads mass_name.

CPU checks: CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/chosen_keys.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # research/nls, for facts.py
import base  # noqa: E402
from arch import rope  # noqa: E402

P = 2**31 - 1          # Mersenne prime; every hash value is below it
SKETCH = 2**21         # buckets per count-min row (2 rows, int64)
AT = 2                 # the module sits in front of this block
TOK = {4096: "bpe4096", 50304: "gpt2"}   # vocabulary -> piece set, for the fact probe


class ChosenKeys(nn.Module):
    def __init__(self, c, mode="learned", rows_log2=18, dim=16, width=32, m=3, seed=22):
        super().__init__()
        assert mode in ("learned", "rand", "skip", "rule"), mode
        D, self.mode, self.m, self.M, self.pad = c.width, mode, m, 2**rows_log2, c.vocab   # pad: "before the window"
        self.n, self.gn = nn.RMSNorm(D), nn.RMSNorm(D)
        self.q, self.k = nn.Linear(D, width, bias=False), nn.Linear(D, width, bias=False)
        self.qn, self.kn = nn.RMSNorm(width), nn.RMSNorm(width)
        # Gate fix (17 Nov): alpha started at 8 against a rarity term in [0, 1] x 1, so the "built-in preference for
        # rare words" barely acted, and a free beta went negative (-2.9): the pointer settled on recent common pieces
        # (an Engram copy) and put less than chance on names. Now the content term starts at 2 and beta stays positive.
        self.alpha = nn.Parameter(torch.tensor(2.0))
        self.beta_raw = nn.Parameter(torch.tensor(math.log(3.0)))   # beta = 4 * sigmoid(raw), starts at 3, in (0, 4)
        self.null = nn.Parameter(torch.tensor(0.0))   # the "look nothing up" option
        self.table = nn.Embedding(4 * self.M, dim)     # named *table.weight: Adam at 5x, no decay (base.table_params)
        nn.init.normal_(self.table.weight, std=0.02)
        self.v, self.g = nn.Linear(4 * dim, D, bias=False), nn.Linear(4 * dim, D, bias=False)
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer("mult", torch.randint(1, P, (30,), generator=gen))   # fixed hash constants (< 2^31)
        self.register_buffer("offset", torch.arange(4) * self.M, persistent=False)
        self.register_buffer("counts", torch.zeros(2 * SKETCH, dtype=torch.long))  # count-min sketch of s2
        self.register_buffer("total", torch.zeros((), dtype=torch.long))
        freq = 1.0 / 10000 ** (torch.arange(0, width, 2) / width)
        ang = torch.outer(torch.arange(c.context), freq)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        self.register_buffer("u", torch.rand(c.context, m, generator=gen), persistent=False)   # D-rand when scoring
        self.record, self.last, self.pending = False, None, None

    @property
    def beta(self):
        return 4 * torch.sigmoid(self.beta_raw)

    # ---- fixed features (no gradient) ----
    def sigs(self, idx):
        p, c = F.pad(idx, (2, 0), value=self.pad), self.mult
        x2, x1 = p[:, :-2], p[:, 1:-1]
        return idx, (c[0] * x1 + c[1] * idx) % P, (c[2] * x2 + c[3] * x1 + c[4] * idx) % P

    def sketch_rows(self, s2):   # (2, b, t): one bucket per count-min row
        c = self.mult
        return torch.stack([(c[5 + r] * s2 + c[7 + r]) % P % SKETCH + r * SKETCH for r in range(2)])

    def rarity(self, s2):
        n = self.counts[self.sketch_rows(s2)].amin(0)
        return (-torch.log2((n + 1) / (self.total + 1)) / 20).clamp(0, 1)

    def count(self, idx):
        """Add the PREVIOUS batch to the sketch and hold this one back, so no window reads counts it wrote itself."""
        if self.pending is not None:
            self.counts.index_add_(0, self.pending.flatten(), torch.ones_like(self.pending.flatten()))
            self.total += self.pending[0].numel()
        self.pending = self.sketch_rows(self.sigs(idx)[1])

    def address(self, s1, s2, s3, J):
        b, t, m = J.shape
        c = self.mult
        src2, src3 = s2.gather(1, J.flatten(1)).view(b, t, m), s3.gather(1, J.flatten(1)).view(b, t, m)
        k1 = (c[9] * src2 + c[10] * s1[..., None]) % P    # recipe 1: (source pair, current piece)
        k2 = (c[11] * src3 + c[12] * s2[..., None]) % P   # recipe 2: (source triple, current pair)
        keys = torch.stack((k1, k1, k2, k2), -1)          # (b, t, m, 4): two hashes per recipe
        rows = (c[13:17] * keys + c[17:21]) % P % self.M + self.offset
        sign = ((c[21:25] * keys + c[25:29]) % P % 2) * 2 - 1
        return rows, sign

    # ---- the pointer ----
    def choose(self, h, s2, b, t):
        """Candidates J (b, t, m) and their scores (-inf where there is no valid earlier position)."""
        dev, m = s2.device, self.m
        i = torch.arange(t, device=dev)
        ok = i[None, :] <= i[:, None] - 2   # (t, t): j <= i - 2
        if self.mode in ("learned", "rule"):
            if self.mode == "learned":
                cos, sin = self.cos[:t], self.sin[:t]
                q = rope(self.qn(self.q(h)).float(), cos, sin)
                k = rope(self.kn(self.k(h)).float(), cos, sin)
                with torch.autocast("cuda", enabled=False):
                    S = self.alpha * (q @ k.transpose(1, 2)) / q.shape[-1] + self.beta * self.rarity(s2)[:, None, :]
            else:
                S = (self.rarity(s2) + 1e-4 * i / t)[:, None, :].expand(b, t, t)   # rarest; ties go to the most recent
            S = S.masked_fill(~ok, float("-inf"))
            if t < m:
                S = F.pad(S, (0, m - t), value=float("-inf"))
            pick = S - torch.log(-torch.log(torch.rand_like(S))) if self.training and self.mode == "learned" else S
            J = pick.topk(m, -1).indices
            s = S.gather(-1, J) if self.mode == "learned" else torch.zeros(b, t, m, device=dev)
        elif self.mode == "skip":
            J = (i[:, None] - torch.arange(2, 2 + m, device=dev)).expand(b, t, m)
            s = torch.zeros(b, t, m, device=dev)
        else:   # rand: uniform over 0 .. i-2, fresh every training step, one fixed draw for scoring
            u = torch.rand(b, t, m, device=dev) if self.training else self.u[:t].expand(b, t, m)
            J = (u * (i[:, None] - 1).clamp(min=0)).long()
            s = torch.zeros(b, t, m, device=dev)
        valid = (J <= i[:, None] - 2) & (J >= 0)
        return J.where(valid, 0), s.where(valid, float("-inf"))

    def forward(self, x, idx):
        b, t, D = x.shape
        s1, s2, s3 = self.sigs(idx)
        h = self.n(x)
        J, s = self.choose(h, s2, b, t)
        a = torch.cat((s, self.null.float().expand(b, t, 1)), -1).softmax(-1)[..., : self.m]   # (b, t, m)
        rows, sign = self.address(s1, s2, s3, J)
        z = (self.table(rows) * sign[..., None].to(self.table.weight.dtype)).flatten(-2)       # (b, t, m, 4 * dim)
        gate = torch.sigmoid((h[:, :, None] * self.gn(self.g(z))).sum(-1, keepdim=True) / math.sqrt(D))
        out = (a[..., None] * gate * self.v(z)).sum(2)
        if self.record:   # probe only (never inside the compiled training graph)
            self.last = (J, a, gate[..., 0])
        return x + out


class Model(base.Model):
    def __init__(self, c, mode="learned", rows_log2=18, **args):
        super().__init__(c, **args)
        assert not (c.skips or c.hourglass or c.gate), "features() below is the plain block loop"
        self.chosen = ChosenKeys(c, mode, rows_log2)
        self._probe, self._step0 = None, None

    def features(self, idx):   # arch.GPT.features (plain path) with Chosen Keys in front of block AT
        b, t = idx.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            for i, block in enumerate(self.blocks):
                if str(i) in self.engram:
                    x = self.engram[str(i)](x, idx)
                if i == AT:
                    x = self.chosen(x, idx)
                x = block(x, cos, sin)
            return self.norm(x).to(torch.bfloat16)

    def before_step(self, idx, step, share):
        if not self.training:   # held-out text is never counted
            return
        if self._step0 is None:
            self._step0 = self.pointer_stats()
        self.chosen.count(idx)

    # ---- probe: where does the pointer look when the next piece is a fact's value? ----
    def fact_probe(self, people=64, seed=3, train=False):
        """Fact prompts after two other people's training-style documents, so other names and the rare filler words
        are there as distractors and the name is a small share of the earlier pieces. Held-out wordings (facts.EVAL),
        or with train=True the first name-first training wording: that one tells a stalled pointer (the gate's
        question) from one that only fails to carry over to new wordings."""
        import facts
        f, enc = facts.Facts(6000, 1000), facts.tokenizer(TOK[self.c.vocab])   # the people FactSource trains on
        rng, seen = np.random.default_rng(seed), np.flatnonzero(f.level >= 16)
        rows = []
        for i in seen[:people]:
            name, before = f.full(i), ""
            for j in rng.choice(seen, 2):
                said = [f.sentence(j, a, rng, later=k > 0) for k, a in enumerate(rng.permutation(facts.ATTRS)[:2])]
                before += " " + " ".join(said) + f" (Filed under {rng.choice(f.rare)}, {rng.choice(f.rare)}.)\n\n"
            for attr in facts.ATTRS:
                t = facts.TRAIN[attr][0][0].split(" {v}")[0] if train else facts.EVAL[attr]
                pre, prompt = t.split("{n}")[0].rstrip(), t.format(n=name)
                lead = f"{before} {pre}" if pre else before
                a, n, p, full = enc([lead, f"{lead} {name}", f"{before} {prompt}", f"{before} {prompt} {f.value[attr][i]}"])
                if n[: len(a)] == a and full[: len(n)] == n and full[: len(p)] == p and len(full) <= self.c.context + 1:
                    rows.append((full, len(a), len(n), len(p) - 1))
        width = max(len(r[0]) for r in rows) - 1
        x = torch.zeros(len(rows), width, dtype=torch.long)
        want = torch.zeros(len(rows), width, dtype=torch.bool)
        for k, (full, _, _, at) in enumerate(rows):
            x[k, : len(full) - 1] = torch.tensor(full[:-1])
            want[k, at: len(full) - 1] = True   # positions whose next piece belongs to the value
        dev = self.tokens.weight.device
        lo, hi = (torch.tensor([r[j] for r in rows], device=dev) for j in (1, 2))
        return x.to(dev), lo, hi, want.to(dev)

    @torch.no_grad()
    def pointer_stats(self):
        if self.c.vocab not in TOK:
            return {}
        if self._probe is None:
            self._probe = {"": self.fact_probe(), "_train": self.fact_probe(train=True)}
        was, out = self.training, {}
        for tag, (x, lo, hi, want) in self._probe.items():
            self.eval()
            self.chosen.record = True
            self.features(x)
            self.chosen.record = False
            self.train(was)
            J, a, gate = self.chosen.last
            on = ((J >= lo[:, None, None]) & (J < hi[:, None, None])).float()
            pos = torch.arange(x.shape[1], device=x.device)[None]   # name pieces a position may pick: those <= pos - 2
            chance = (torch.minimum(hi[:, None], pos - 1) - lo[:, None]).clamp(min=0) / (pos - 1).clamp(min=1)
            used = a.sum(-1)
            out[f"mass_name{tag}"] = (a * on).sum(-1)[want].sum().item() / used[want].sum().clamp_min(1e-9).item()
            out[f"mass_name{tag}_chance"] = chance.expand_as(want)[want].mean().item()
            if not tag:
                out.update(null_share=1 - used[want].mean().item(), gate=gate[want].mean().item())
        return out

    def probe(self):
        ck = self.chosen
        out = {**self.pointer_stats(), "alpha": ck.alpha.item(), "beta": ck.beta.item(), "null_logit": ck.null.item(),
               "table_rms": ck.table.weight.float().pow(2).mean().sqrt().item(), "counted_M": ck.total.item() / 1e6}
        for k in ("mass_name", "mass_name_train"):
            if self._step0 and k in self._step0:
                out[k + "_step0"] = self._step0[k]
        return {k: round(v, 5) for k, v in out.items()}


# ====================================================================== CPU checks
def _check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    _check.failed = getattr(_check, "failed", 0) + (not ok)


def _tiny(mode="learned", seed=0, context=128, **kw):
    torch.manual_seed(seed)
    return base.make(Model, "1m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,),
                     context=context, mode=mode, **kw)


def _pointer_task(steps=300, t=32, seed=0):
    """Synthetic: a marker then a subject s early in the window, a relation r near the end, and the next piece is
    value[s, r]. Filler comes from 3,000 pieces. The sketch is never filled, so rarity is 0: only the learned
    pointer can find the subject. Returns the pointer mass on the subject position at the relation, before/after."""
    g = torch.Generator().manual_seed(seed)
    value = torch.randint(300, 364, (64, 4), generator=g)

    def batch(n):
        x = torch.randint(1000, 4000, (n, t + 1), generator=g)
        p = torch.randint(3, t // 2, (n,), generator=g)
        s, r = torch.randint(0, 64, (n,), generator=g), torch.randint(0, 4, (n,), generator=g)
        rows = torch.arange(n)
        x[rows, p - 1], x[rows, p], x[:, t - 2], x[:, t - 1] = 10, 100 + s, 200 + r, value[s, r]
        return x, p

    m = _tiny(context=t)
    opts = base.optimizers(m, "muon", 4e-3)
    probe_x, probe_p = batch(256)

    @torch.no_grad()
    def mass():
        m.eval()
        m.chosen.record = True
        m.features(probe_x[:, :-1])
        m.chosen.record = False
        m.train()
        J, a, _ = m.chosen.last
        return ((J[:, t - 2] == probe_p[:, None]).float() * a[:, t - 2]).sum(-1).mean().item() / a[:, t - 2].sum(-1).mean().item()

    before = mass()
    for _ in range(steps):
        x, _ = batch(32)
        loss, _ = m.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
    return before, mass()


if __name__ == "__main__":
    import time
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert not torch.cuda.is_available(), "run the checks with CUDA_VISIBLE_DEVICES=-1"
    torch.set_num_threads(max(1, torch.get_num_threads()))

    # 1. hashing maths
    m = _tiny()
    ck = m.chosen
    _check("hash constants below 2^31 (no int64 overflow: a * key + b < 2^62 + 2^31)", int(ck.mult.max()) < 2**31)
    x = torch.randint(0, 4096, (8, 128))
    s1, s2, s3 = ck.sigs(x)
    J = torch.randint(0, 128, (8, 128, 3))
    rows, sign = ck.address(s1, s2, s3, J)
    in_range = all(((rows[..., u] >= u * ck.M) & (rows[..., u] < (u + 1) * ck.M)).all() for u in range(4))
    _check("rows fall inside their own sub-table", bool(in_range))
    _check("signs are +1/-1 and balanced", bool(((sign == 1) | (sign == -1)).all()) and abs(sign.float().mean().item()) < 0.05,
           f"mean {sign.float().mean().item():+.3f}")
    r2, _ = ck.address(s1, s2, s3, J)
    _check("hashes are deterministic", torch.equal(rows, r2))
    used = torch.unique(rows[..., 0]).numel() / rows[..., 0].numel()
    _check("distinct pairs spread over rows", used > 0.95, f"{used:.3f} distinct")
    same = x.clone()
    same[:, 50:] = x[:, :78]   # the pair at 50,51 equals the pair at 0,1
    _, t2, _ = ck.sigs(same)
    _check("same piece pair -> same signature", torch.equal(t2[:, 51], t2[:, 1]))
    # rarity: a frequent pair is less rare than a pair never counted
    common = torch.full((8, 128), 7)
    ck.count(common)
    ck.count(common)   # the first batch is added now
    r = ck.rarity(torch.stack((ck.sigs(common)[1][0, 5:6], s2[0, 5:6])))
    _check("rarity in [0, 1], frequent pair rarer-scored lower", 0 <= r.min() and r.max() <= 1 and r[0, 0] < r[1, 0],
           f"frequent {r[0, 0].item():.3f} vs unseen {r[1, 0].item():.3f}")

    # 2. candidates: only valid earlier positions, no weight on invalid ones, the controls pick what they say
    for mode in ("learned", "rand", "skip", "rule"):
        m = _tiny(mode)
        for train in (True, False):
            m.train(train)
            h = m.chosen.n(torch.randn(4, 40, 128))
            Jc, sc = m.chosen.choose(h, m.chosen.sigs(torch.randint(0, 4096, (4, 40)))[1], 4, 40)
            i = torch.arange(40)[None, :, None]
            ok = bool(((Jc <= i - 2) | torch.isinf(sc)).all() and (Jc >= 0).all() and torch.isinf(sc[:, :2]).all())
            fin = torch.isfinite(sc[:, 4:]).all()
            _check(f"{mode} ({'train' if train else 'eval'}): candidates j <= i-2, none at i < 2, all three from i = 4", ok and bool(fin))
    m = _tiny("skip")
    Jc, _ = m.chosen.choose(torch.zeros(1, 10, 128), torch.zeros(1, 10, dtype=torch.long), 1, 10)
    _check("skip picks i-2, i-3, i-4", Jc[0, 9].tolist() == [7, 6, 5], str(Jc[0, 9].tolist()))
    m = _tiny("rule")
    m.train()
    toks = torch.full((2, 64), 7)
    toks[:, 20], toks[:, 30], toks[:, 40] = 123, 456, 789   # pieces after a run of 7s form rare pairs (7, x) and (x, 7)
    for _ in range(3):
        m.chosen.count(torch.full((2, 64), 7))
    Jc, _ = m.chosen.choose(None, m.chosen.sigs(toks)[1], 2, 64)
    _check("rule picks the rarest earlier positions (ties to the most recent)", sorted(Jc[0, 63].tolist()) == [31, 40, 41],
           str(Jc[0, 63].tolist()))

    # 3. causality: changing late pieces changes no earlier output (all modes, scoring and training with fixed noise)
    for mode in ("learned", "rand", "skip", "rule"):
        m = _tiny(mode)
        m.train()
        m.before_step(torch.randint(0, 4096, (4, 128)), 0, 0.0)
        m.before_step(torch.randint(0, 4096, (4, 128)), 1, 0.0)   # the sketch now holds counts
        x = torch.randint(0, 4096, (4, 128))
        y = x.clone()
        y[:, 70:] = torch.randint(0, 4096, (4, 58))
        for train in (False, True):
            m.train(train)
            torch.manual_seed(5)
            a = m.features(x).float()
            torch.manual_seed(5)
            b = m.features(y).float()
            _check(f"causal ({mode}, {'train' if train else 'eval'})", torch.allclose(a[:, :70], b[:, :70], atol=1e-5) and
                   not torch.allclose(a[:, 70:], b[:, 70:]), f"max diff before 70: {(a[:, :70] - b[:, :70]).abs().max():.2e}")

    # 4. no self-leak: a batch never reads counts it wrote; scoring never writes
    prev = torch.randint(0, 4096, (4, 128))
    x = torch.randint(0, 4096, (4, 128))
    x[:, 10:12] = torch.tensor([3, 4])
    y = x.clone()
    y[:, 80:] = torch.tensor([3, 4]).repeat(24)   # later copies of the early pair: counted, they would make it common
    outs, leaky = [], []
    for seq in (x, y):   # learned pointer: any change in an earlier rarity moves the scores (beta * r_j)
        m = _tiny()
        m.train()
        m.before_step(prev, 0, 0.0)
        m.before_step(seq, 1, 0.0)
        m.eval()
        outs.append(m.features(seq).float())
        m.chosen.count(seq)   # negative control: count the window itself before reading it
        leaky.append(m.features(seq).float())
    _check("no self-leak: a window's own later pieces never reach its rarity", torch.allclose(outs[0][:, :80], outs[1][:, :80], atol=1e-5)
           and not torch.allclose(leaky[0][:, :80], leaky[1][:, :80], atol=1e-5),
           f"max diff {(outs[0][:, :80] - outs[1][:, :80]).abs().max():.2e}; if counted at once {(leaky[0][:, :80] - leaky[1][:, :80]).abs().max():.2e}")
    m.eval()
    before = m.chosen.counts.clone(), m.chosen.total.clone(), m.chosen.pending.clone()
    m.token_logprobs(x, torch.ones(4, 128, dtype=torch.bool))
    m.before_step(y, 2, 0.0)   # the harness never does this in eval; if it did, nothing may be written
    m.probe()
    _check("scoring writes nothing to the sketch", torch.equal(before[0], m.chosen.counts) and torch.equal(before[1], m.chosen.total)
           and torch.equal(before[2], m.chosen.pending))

    # 5. table zeroed = the base model, exactly
    m = _tiny()
    m.before_step(torch.randint(0, 4096, (4, 128)), 0, 0.0)
    m.before_step(torch.randint(0, 4096, (4, 128)), 1, 0.0)
    with torch.no_grad():
        m.chosen.table.weight.zero_()
    b0 = base.make(base.Model, "1m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=128)
    b0.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("chosen.")})
    x = torch.randint(0, 4096, (4, 128))
    for train in (False, True):
        m.train(train), b0.train(train)
        fa, fb = m.features(x).float(), b0.features(x).float()
        la, lb = m.loss(x[:, :-1], x[:, 1:])[0].item(), b0.loss(x[:, :-1], x[:, 1:])[0].item()
        _check(f"table zeroed = base model ({'train' if train else 'eval'})", torch.equal(fa, fb) and la == lb, f"loss {la:.6f} vs {lb:.6f}")

    # 6. gradients reach the pointer, the table (only the addressed rows), and the fusion
    m = _tiny()
    m.train()
    x = torch.randint(0, 4096, (4, 64))
    m.before_step(x[:, :-1], 0, 0.0)
    m.before_step(x[:, :-1], 1, 0.0)   # rarity is nonzero now, so beta has a gradient
    m.chosen.record = True
    m.loss(x[:, :-1], x[:, 1:])[0].backward()
    m.chosen.record = False
    ck = m.chosen
    got = {n: (p.grad is not None and p.grad.abs().sum().item() > 0) for n, p in ck.named_parameters()}
    _check("gradient reaches alpha, beta, null, q, k, v, g, table", all(got.values()), str({n: v for n, v in got.items() if not v}))
    hit = torch.zeros(4 * ck.M, dtype=torch.bool)
    J, a, _ = ck.last
    s1, s2, s3 = ck.sigs(x[:, :-1])
    hit[ck.address(s1, s2, s3, J)[0].flatten()] = True
    nz = ck.table.weight.grad.abs().sum(1) > 0
    _check("table gradient only on addressed rows", bool((nz <= hit).all()), f"{int(nz.sum())} rows with gradient")
    names = m.table_params()
    _check("table trained as a table (Adam 5x, no decay)", "chosen.table.weight" in names and "engram.1.table.weight" in names)
    opts = base.optimizers(m, "muon", 2e-3)
    tg = [g for o in opts for g in o.param_groups if any(p is ck.table.weight for p in g["params"])][0]
    _check("table group rate 5x, weight decay 0", tg["lr"] == 1e-2 and tg["weight_decay"] == 0.0)

    # 7. a few training steps lower the loss (all modes)
    for mode in ("learned", "rand", "skip", "rule"):
        m = _tiny(mode)
        opts = base.optimizers(m, "muon", 2e-3)
        x = torch.randint(0, 4096, (8, 65))
        losses = []
        for step in range(8):
            m.before_step(x[:, :-1], step, step / 8)
            loss, _ = m.loss(x[:, :-1], x[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            losses.append(loss.item())
        _check(f"training lowers the loss ({mode})", losses[-1] < losses[0] - 0.05, f"{losses[0]:.3f} -> {losses[-1]:.3f}")

    # 8. the pointer learns where to look (synthetic subject-relation task, rarity off)
    t0 = time.time()
    before, after = _pointer_task()
    _check("learned pointer moves onto the subject", after > max(0.3, 3 * before),
           f"mass on subject {before:.3f} -> {after:.3f} ({time.time() - t0:.0f} s)")

    # 9. fact probe (the kill test's pointer mass) runs and is sane
    m = _tiny(context=512)
    m.train()
    m.before_step(torch.randint(0, 4096, (4, 128)), 0, 0.0)
    p = m.probe()
    _check("fact probe: pointer mass on the name logged from step 0 (held-out and training wordings)",
           all(f"mass_name{t}_step0" in p and 0 <= p[f"mass_name{t}"] <= 1 and 0 < p[f"mass_name{t}_chance"] < 0.2
               and m._probe[t][0].shape[0] >= 200 for t in ("", "_train")),
           f"{m._probe[''][0].shape} / {m._probe['_train'][0].shape} probe ids; {p}")

    # 10. torch.compile traces features() as one graph, forward and backward (aot_eager: the CPU here has no C++
    #     compiler for inductor; on the GPU the harness uses inductor/Triton)
    m = _tiny()
    m.before_step(torch.randint(0, 4096, (4, 128)), 0, 0.0)
    m.before_step(torch.randint(0, 4096, (4, 128)), 1, 0.0)
    x = torch.randint(0, 4096, (4, 128))
    try:
        m.eval()
        f = torch.compile(m.features, backend="aot_eager", fullgraph=True)
        same = torch.equal(f(x), m.features(x))
        m.train()
        torch._dynamo.reset()
        f = torch.compile(m.features, backend="aot_eager", fullgraph=True)
        F.cross_entropy(m.head(f(x[:, :-1])).float().flatten(0, 1), x[:, 1:].flatten()).backward()
        _check("features() compiles as one graph (eval equals eager; training backward reaches the pointer)",
               same and m.chosen.alpha.grad is not None and m.chosen.table.weight.grad is not None)
        # the compiled graph must read the sketch as it is now, not as it was when compiled (before_step adds in place)
        m.eval()
        torch._dynamo.reset()
        f = torch.compile(m.features, backend="aot_eager", fullgraph=True)
        old = f(x)
        m.train()
        m.before_step(x, 2, 0.0)
        m.before_step(x, 3, 0.0)
        m.eval()
        new = f(x)
        _check("compiled features() reads the sketch's in-place updates", torch.equal(new, m.features(x)) and not torch.equal(new, old))
    except Exception as e:   # noqa: BLE001
        _check("features() compiles as one graph", False, f"{type(e).__name__}: {str(e)[:300]}")

    # 11. full size (10m-bpe4096, 64 x 512): shapes, table bytes, one step's time on the CPU, extra memory estimate
    torch.manual_seed(0)
    big = base.make(Model, "10m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=512)
    torch.manual_seed(0)
    plain = base.make(base.Model, "10m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=512)
    extra = sum(p.numel() for p in big.parameters()) - sum(p.numel() for p in plain.parameters())
    eng = big.engram["1"].table.weight.numel()
    slots = (eng + extra) // (2 * big.c.engram_hashes * big.c.engram_dim)
    is_prime = lambda n: n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))
    while not is_prime(slots):
        slots += 1
    print(f"INFO table {big.chosen.table.weight.numel():,} numbers ({big.chosen.table.weight.numel() * 4 / 2**20:.0f} MiB fp32); "
          f"all new parameters {extra:,}; recipe Engram table {eng:,}; equal-bytes Engram: engram_slots={slots}")
    big.train()
    x = torch.randint(0, 4096, (64, 513))
    t0 = time.time()
    big.before_step(x[:, :-1], 0, 0.0)
    loss, _ = big.loss(x[:, :-1], x[:, 1:])
    loss.backward()
    _check("full size 64 x 512 forward and backward", math.isfinite(loss.item()), f"{time.time() - t0:.1f} s on the CPU")
    # (b, t, t) fp32 score tensors: S, noise, pick (~3 x 64 MiB) + (b, t, 3, D) fusion tensors (~6 x 75 MiB) + table with
    # gradient and two Adam moments (4 x 64 MiB) + sketch (32 MiB) -> about 1 GB on top of the recipe's ~5 GB
    est = (3 * 64 * 512 * 512 * 4 + 6 * 64 * 512 * 3 * 384 * 2 + 4 * big.chosen.table.weight.numel() * 4 + 2 * SKETCH * 8) / 2**30
    _check("extra GPU memory estimate well inside 10 GB with the recipe (~4.8 GB)", 4.8 + est < 8, f"about +{est:.2f} GB")

    print("ALL PASS" if not getattr(_check, "failed", 0) else f"{_check.failed} FAILED")
