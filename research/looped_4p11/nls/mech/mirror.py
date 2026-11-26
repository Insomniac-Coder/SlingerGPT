"""I11 Mirror Memory (research/nls/invent/shortlist.md, "## I11"): frozen +-1 phrase fingerprints, a memory that is
minus the gradient of one energy (so its pull is symmetric), and an unbinding output head that spells a phrase
from one recalled vector.

    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/mirror.py      CPU checks (PASS/FAIL lines)

Units (from pieces up to t only): a word is a run of letter/digit pieces (a piece with a leading space starts a new
one); a unit is one word, or a run of consecutive capitalised words. A unit is rare if its count in a 20M-piece
sample of the training text (the real text plus the run's mixed-in sources at their shares: pass the run's "mix" in
args too) is below 1e-5 of the words. A unit is known to be finished one piece after its last.
Codes: G in {-1,+1}^(vocab x d), frozen; pi = cyclic shift by one; prefix code u_k = pi(u_{k-1}) * G[x_k], u_0 = 1;
signature a = (u_1 + ... + u_n) / sqrt(n d). Units longer than L pieces are coded on their last L pieces.
Memory: z = W c, M(c) = -W^T f(z) with f = z|z| (cubic), z^5 (sixth) or sign(z) softmax(beta|z|) (lse, beta 4 -> 24
over training). Untied control: M(c) = -W_out^T f(W_in c), same rows.
Read: once per finished rare unit, cue = normalise(a_j + a_{j-1}/2 + a_{j-2}/4) over the window's rare units;
y = M(cue) is held until the next rare unit finishes (y = 0 before the first). A window lists its earliest ctx/4 rare
units; in training the batch reads at most `reads` x batch x ctx of them, earliest positions first (a fixed budget,
no host sync; a later piece can never take a read from an earlier unit), in scoring every listed one. Unread: y = 0.
Before block layers // 2 the state gets P y (P zero at the start).
Unbinding head: logits_t[v] += softplus(w . h_t + b) <y_t, pi(u') * G[v]> / sqrt(d), with u' = the current unit's
prefix code if v would continue it (v is a letter/digit piece without a leading space, or a capitalised word start
while the current unit is capitalised), else all ones. The vocabulary is kept sorted by those three kinds of piece,
so the whole output layer is three products [h, g y_k] @ [E_k; G_k]^T: about d/width more output arithmetic, one
softmax, proper log-probabilities. token_logprobs() and loss() use the same function.
Pair loss (training only): mean ||M(a_X) - (a_Y - a_X)||^2 over at most `pairs` pairs per window of rare units, X
before Y, at most `gap` units apart, not the same unit, whose pair was already seen in an earlier batch (a 2^31-bit
doorkeeper; the probe's 'door fill' is its share of bits set). Text order only. W: Adam at MEM_LR, no decay.
mix {"mirror": 0.2}: this file's Source, the facts with entity-preserving reverse training (the reference arm R).
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import base  # noqa: E402
import facts  # noqa: E402

ROOT = base.RESEARCH.parent
L = 10                      # longest unit coded, in pieces
BUCKETS = 1 << 22           # rare-unit count table
DOOR = 1 << 31              # pair doorkeeper bits (256 MB): about 8k new pairs per 10m step fill 2^23 within 2k steps;
                            # 2^31 ends a 9k-step run about 3.5% full (one-off pairs let through as 'seen')
P31 = 2**31 - 1


def door_seen_and_file(door, key, valid):
    """One-hash Bloom filter bit-packed 63 bits per int64 word (the sign bit is never used, so sums of distinct bits
    are exact). Returns (seen: valid and filed by an earlier call, number newly filed) and files every valid key.
    Duplicates within one call are filed once (sort + first of each run), so no bit is added twice. No host sync."""
    key = torch.where(valid, key, DOOR)                   # invalid keys go to a dump bit, never set or reported
    seen = valid & ((door[key // 63] >> (key % 63)) & 1).bool()
    k = key.flatten().sort().values
    first = k != F.pad(k, (1, 0), value=-1)[:-1]
    w, bit = k // 63, torch.ones_like(k) << (k % 63)
    new = first & (k < DOOR) & ((door[w] & bit) == 0)   # the dump bit is never set
    door.index_put_((w,), bit * new, accumulate=True)
    return seen, new.sum()


def piece_kinds(pieces="bpe4096", vocab=4096):
    """Per piece: leading space, letter/digit (wordy), first letter upper case. From the tokenizer, never trained."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / pieces / "tokenizer.json"))
    space, wordy, upper = (torch.zeros(vocab, dtype=torch.bool) for _ in range(3))
    for i in range(min(vocab, tok.get_vocab_size())):
        s = tok.decode([i])
        core = s[1:] if s.startswith(" ") else s
        space[i], wordy[i], upper[i] = s.startswith(" ") and len(s) > 1, core[:1].isalnum(), core[:1].isupper()
    return space, wordy, upper


def codes(vocab, d, seed=11):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (vocab, d), generator=g) * 2 - 1).to(torch.int8)


def hash_mults(seed=12):
    return torch.randint(1, P31, (L,), generator=torch.Generator().manual_seed(seed))


def segment(idx, space, wordy, upper, mult):
    """Unit features from token ids (b, t). Position t uses pieces <= t, except `end` (t is a unit's last piece),
    which needs piece t + 1 and is only used from position t + 1 on."""
    b, t = idx.shape
    pos = torch.arange(t, device=idx.device).expand(b, t)
    prev = lambda v: F.pad(v, (1, 0), value=False)[:, :-1]
    w, sp, up = wordy[idx], space[idx], upper[idx]
    word_start = w & (sp | ~prev(w))
    ws = torch.cummax(torch.where(word_start, pos, -1), 1).values
    cap = w & up.gather(1, ws.clamp(min=0))                        # in a word that starts with a capital
    cont = w & (~word_start | (up & prev(cap)))                    # continues the unit of the piece before
    us = torch.cummax(torch.where(w & ~cont, pos, -1), 1).values   # where the current unit started
    n = torch.where(w, pos - us + 1, 0)
    end = w & ~F.pad(cont, (0, 1), value=False)[:, 1:]
    end[:, -1] = False                                             # it may go on past the window
    h = torch.zeros_like(idx)
    for k in range(L):
        h = h + torch.where(n > k, (F.pad(idx, (k, 0))[:, :t] + 1) * mult[k], 0)
    return dict(n=n, us=us, cap=cap, end=end, hash=h % P31, word_start=word_start)


def phrase_signatures(G, seqs):
    """Signature of each piece sequence (list of id lists, at most L pieces used), as the text path makes it."""
    d = G.shape[1]
    lens = torch.tensor([min(len(s), L) for s in seqs])
    x = torch.zeros(len(seqs), L, dtype=torch.long)
    for r, s in enumerate(seqs):
        x[r, : lens[r]] = torch.as_tensor(s[:L])
    u, total = torch.ones(len(seqs), d), torch.zeros(len(seqs), d)
    for k in range(L):
        on = (lens > k)[:, None]
        u = torch.where(on, torch.roll(u, 1, -1) * G[x[:, k]].float(), u)
        total += u * on
    return total / torch.sqrt(lens.clamp(min=1)[:, None].float() * d)


_RARE = {}


def rare_table(pieces, kinds, mult, threshold=1e-5, sample=20_000_000, rows=4096, mix=None):
    """True where a bucket's units are rarer than `threshold` of the words in a sample of the training text: the real
    text and the mixed-in sources at their shares (mix, the run's own {"facts": 0.1}). Counted on the real text alone
    (17 Nov in-model diagnosis), the facts' boilerplate came out rare: "Filed", its 60 filler words, "birthplace",
    "Working", the jobs. Those hubs have dozens of partners each and were most of the pairs early in a run (step 60 at
    the 10% mix: 8% true fact pairs). Later both rules are flooded by real-text pairs (about 82% of the pairs at step
    1,500 either way), which is what holds the probe's pair loss near 1, the level of
    M(a) = -a (17 Nov review)."""
    mix = dict(mix or {})
    key = (pieces, threshold, tuple(sorted(mix.items())))
    if key in _RARE:
        return _RARE[key].clone()
    count, words = torch.zeros(BUCKETS, dtype=torch.long), 0

    def tally(idx):
        nonlocal words
        s = segment(idx, *kinds, mult)
        count.add_(torch.bincount(s["hash"][s["end"]] % BUCKETS, minlength=BUCKETS))
        words += int(s["word_start"].sum())
    data = np.memmap(ROOT / "data" / "pieces" / pieces / "train.bin", dtype=np.uint16, mode="r")
    starts = np.linspace(0, len(data) - rows - 1, max(1, round(sample * (1 - sum(mix.values()))) // rows)).astype(np.int64)
    for at in range(0, len(starts), 256):
        tally(torch.from_numpy(data[starts[at:at + 256, None] + np.arange(rows)].astype(np.int64)))
    for name, share in mix.items():
        assert name == "facts", f"rare_table cannot count mix source {name!r}"
        src = facts.FactSource(pieces, rows - 1, seed=12345)   # its own seed: the training source's order is untouched
        for left in range(round(share * sample / rows), 0, -256):
            tally(torch.from_numpy(src.next(min(256, left))))
    _RARE[key] = count < threshold * words
    return _RARE[key].clone()


class Memory(nn.Module):
    """M(c) = -W^T f(W c): minus the gradient of sum E(z_i), so dM/dc is symmetric. tied=False: the untied control."""
    def __init__(self, d, rows, energy="lse", tied=True, beta=(4.0, 24.0)):
        super().__init__()
        assert energy in ("cubic", "sixth", "lse")
        self.energy, self.beta_range = energy, beta
        self.W = nn.Parameter(torch.randn(rows, d) * 0.5 / math.sqrt(d))
        self.W_out = None if tied else nn.Parameter(torch.randn(rows, d) * 0.5 / math.sqrt(d))
        self.register_buffer("beta", torch.tensor(float(beta[0])))

    def set_share(self, share):   # share of training done: beta goes from beta[0] to beta[1]
        self.beta.fill_(self.beta_range[0] + (self.beta_range[1] - self.beta_range[0]) * share)

    def forward(self, c):
        with torch.autocast("cuda", enabled=False):
            z = c.float() @ self.W.t()
            if self.energy == "cubic":
                f = z * z.abs()
            elif self.energy == "sixth":
                f = z.pow(5)
            else:
                f = torch.sign(z) * torch.softmax(self.beta * z.abs(), -1)
            return -(f @ (self.W if self.W_out is None else self.W_out))


class Model(base.Model):
    compile_ok = True   # features(idx, inject) is the plain body plus one added tensor; units and head run eagerly

    def __init__(self, c, on=True, d=256, rows=16384, energy="lse", tied=True, beta=(4.0, 24.0), reads=0.08,
                 pairs=32, gap=4, pair_weight=1.0, blend=(1.0, 0.5, 0.25), threshold=1e-5, pieces="bpe4096", mix=None,
                 **args):
        # blend: cue weights of the last three rare units (not "context": base.make sends that name to arch.Cfg)
        # mix: the run's config "mix" again (the harness does not pass it to the Model), so rarity counts the facts too
        super().__init__(c, **args)
        self.on = on
        if not on:   # exactly the plain model
            return
        assert not (c.hourglass or c.gate or c.skips), "the mirror body is the plain block stack"
        self.d, self.reads, self.pairs, self.gap, self.pair_weight = d, reads, pairs, gap, pair_weight
        self.blend, self.at = blend, c.layers // 2
        space, wordy, upper = piece_kinds(pieces, c.vocab)
        mult = hash_mults()
        for name, v in (("space", space), ("wordy", wordy), ("upper", upper), ("mult", mult)):
            self.register_buffer(name, v, persistent=False)
        self.register_buffer("rare", rare_table(pieces, (space, wordy, upper), mult, threshold, mix=mix))
        G = codes(c.vocab, d)
        self.register_buffer("Groll", torch.stack([torch.roll(G, k, -1) for k in range(L)]), persistent=False)
        kind = torch.where(wordy & ~space, 0, torch.where(wordy & space & upper, 1, 2))   # continues / capital / fresh
        perm = torch.argsort(kind, stable=True)
        self.register_buffer("perm", perm, persistent=False)
        self.register_buffer("inv", torch.argsort(perm), persistent=False)
        self.register_buffer("Gp", G[perm].float(), persistent=False)
        edges = [0] + torch.bincount(kind, minlength=3).cumsum(0).tolist()
        self.kinds = list(zip(edges[:-1], edges[1:]))
        self.register_buffer("door", torch.zeros(DOOR // 63 + 1, dtype=torch.long))   # door_seen_and_file
        self.mem = Memory(d, rows, energy, tied, beta)
        self.inject = nn.Linear(d, c.width, bias=False)
        nn.init.zeros_(self.inject.weight)
        self.gate_w = nn.Parameter(torch.zeros(c.width))
        self.gate_b = nn.Parameter(torch.zeros(()))
        self._cache, self._pairs, self._stats = None, None, {}

    def table_params(self):
        return super().table_params() | {n for n, _ in self.named_parameters() if n.startswith("mem.")}

    MEM_LR = 1e-2   # peak rate of the memory rows: the rate stage 0 passed with (17 Nov diagnosis: 3x that was worse)

    def make_optimizers(self, kind, lr):
        """base.optimizers, except that the memory rows get their own peak rate (MEM_LR) instead of tables' 5 x lr
        (0.04 at the recipe's 0.008)."""
        opts = base.optimizers(self, kind, lr)
        mem = {id(p) for n, p in self.named_parameters() if n.startswith("mem.")}
        adam = opts[-1]
        for g in list(adam.param_groups):
            moved = [p for p in g["params"] if id(p) in mem]
            if not moved:
                continue
            if len(moved) < len(g["params"]):
                g["params"] = [p for p in g["params"] if id(p) not in mem]
                adam.add_param_group({**{k: v for k, v in g.items() if k != "params"}, "params": moved,
                                      "lr": self.MEM_LR, "base_lr": self.MEM_LR})
            else:
                g["lr"] = g["base_lr"] = self.MEM_LR
        return opts

    # ---- units, reads, head ----
    @torch.no_grad()
    def units(self, idx):
        b, t = idx.shape
        s = segment(idx, self.space, self.wordy, self.upper, self.mult)
        n, d = s["n"], self.d
        u = torch.ones(b, t, d, dtype=torch.int8, device=idx.device)
        for k in range(L):
            u = u * torch.where((n > k)[..., None], self.Groll[k][F.pad(idx, (k, 0))[:, :t]], 1)
        rare = s["end"] & self.rare[s["hash"] % BUCKETS]
        R = max(1, t // 4)
        pos = torch.arange(t, device=idx.device)
        top, sel = torch.where(rare, t - pos, 0).topk(R, dim=1)   # the window's earliest R rare units, in order
        ok = top > 0
        rows = torch.arange(b, device=idx.device)[:, None]
        pick = None
        if self.training:   # a fixed number of reads per batch, earliest positions first: a later piece cannot
            budget = min(b * R, max(1, round(self.reads * b * t)))   # take a read away from an earlier unit
            pick = torch.where(ok, (t - sel) * b + (b - 1 - rows), -1).flatten().topk(budget).indices
            ok = ok & torch.zeros(b * R, dtype=torch.bool, device=idx.device).index_fill(0, pick, True).view(b, R)
        C = u.float().cumsum(1)
        start = s["us"].gather(1, sel)
        before = torch.where((start > 0)[..., None], C[rows, (start - 1).clamp(min=0)], 0)
        a = (C[rows, sel] - before) / torch.sqrt(n.gather(1, sel).clamp(min=1).float() * d)[..., None] * ok[..., None]
        w0, w1, w2 = self.blend
        cue = w0 * a + w1 * F.pad(a, (0, 0, 1, 0))[:, :-1] + w2 * F.pad(a, (0, 0, 2, 0))[:, :-2]
        cue = F.normalize(cue, dim=-1) * ok[..., None]
        hold = F.pad(rare.long().cumsum(1), (1, 0))[:, :-1] - 1   # latest rare unit finished before t, in sel order
        hold_ok = (hold >= 0) & (hold < R)
        if self.training:   # the probe runs right after a held-out pass, which must not overwrite these
            self._stats.update(reads=ok.float().sum(1).mean(), overflow=1 - ok.sum() / rare.sum().clamp(min=1))
        return dict(u=u, cap=s["cap"], sel=sel, ok=ok, pick=pick, a=a, cue=cue, hash=s["hash"].gather(1, sel),
                    hold=rows * R + hold.clamp(0, R - 1), hold_ok=hold_ok)

    def prepare(self, idx):
        """-> P y (added before block layers // 2) and the three head inputs (b, t, d)."""
        U = self._cache[1] if self._cache is not None and self._cache[0] is idx else self.units(idx)
        self._cache = None
        cue, pick = U["cue"].flatten(0, 1), U["pick"]
        Y = self.mem(cue) if pick is None else torch.zeros_like(cue).index_put((pick,), self.mem(cue[pick]))   # unread: 0
        y = Y[U["hold"]] * U["hold_ok"][..., None]                           # held until the next one
        ya = y * torch.roll(U["u"], 1, -1).float()                           # y * pi(u_t)
        return self.inject(y), (ya, torch.where(U["cap"][..., None], ya, y), y)

    def features(self, idx, inject=None):
        if not self.on:
            return super().features(idx)
        b, t = idx.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            for i, block in enumerate(self.blocks):
                if str(i) in self.engram:
                    x = self.engram[str(i)](x, idx)
                if i == self.at and inject is not None:
                    x = x + inject.to(x.dtype)
                x = block(x, cos, sin)
            return self.norm(x).to(torch.bfloat16)

    def feats(self, idx, inject=None):
        if self.training and self.compiled_features is not None:
            return self.compiled_features(idx, inject)
        return self.features(idx, inject)

    def logits(self, h, ys):
        """Scores over the vocabulary in the sorted order (self.perm): plain output layer + gated unbinding head."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = h if h.is_cuda else h.float()
            g = F.softplus(h.float() @ self.gate_w + self.gate_b)[..., None] / math.sqrt(self.d)
            if self.training:
                self._stats["gate"] = g.detach().mean() * math.sqrt(self.d)
            E, bias = self.out.weight[self.perm], None if self.out.bias is None else self.out.bias[self.perm]
            return torch.cat([F.linear(torch.cat((h, (g * yk).to(h.dtype)), -1), torch.cat((E[lo:hi], self.Gp[lo:hi]), 1),
                                       None if bias is None else bias[lo:hi]) for (lo, hi), yk in zip(self.kinds, ys)], -1)

    # ---- training ----
    def loss(self, idx, y):
        if not self.on:
            return super().loss(idx, y)
        inject, ys = self.prepare(idx)
        lg = self.logits(self.feats(idx, inject), ys)
        per = F.cross_entropy(lg.float().flatten(0, 1), self.inv[y].flatten(), reduction="none").view_as(y)
        return per.mean(), per

    @torch.no_grad()
    def before_step(self, idx, step, share):
        if not self.on:
            return
        self.mem.set_share(share)
        U = self.units(idx)
        self._cache = (idx, U)
        R, ok, hs = U["sel"].shape[1], U["ok"], U["hash"]
        i = torch.arange(R, device=idx.device)
        X, Yi, valid = [], [], []
        for g in range(1, self.gap + 1):   # pairs gap-major: nearest partners first
            j = (i + g).clamp(max=R - 1)
            # a unit paired with itself (a repeated surname) has target 0 and would only shrink M(a_X)
            X.append(i.expand_as(ok)), Yi.append(j.expand_as(ok)), valid.append(ok & ok[:, j] & (i + g < R) & (hs != hs[:, j]))
        X, Yi, valid = torch.cat(X, 1), torch.cat(Yi, 1), torch.cat(valid, 1)
        key = (hs.gather(1, X) * 1_000_003 + hs.gather(1, Yi)) % DOOR
        seen, filed = door_seen_and_file(self.door, key, valid)   # seen together in an earlier batch; then filed
        self._stats["door fill"] = self._stats.get("door fill", 0.0) + filed / DOOR   # share of bits set
        keep = seen & (seen.cumsum(1) <= self.pairs)
        rows = torch.arange(len(ok), device=idx.device)[:, None].expand_as(keep)
        self._pairs = (U["a"][rows[keep], X[keep]], U["a"][rows[keep], Yi[keep]])

    def aux_loss(self, idx, y, per):
        if not self.on or self._pairs is None or not self.training:
            return 0.0
        ax, ay = self._pairs
        self._pairs = None
        if len(ax) == 0:
            return 0.0
        pair = (self.mem(F.normalize(ax, dim=-1)) - (ay - ax)).square().sum(-1).mean()
        self._stats.update(pairs=torch.tensor(float(len(ax))), pair_loss=pair.detach())
        return self.pair_weight * pair

    def probe(self):
        if not self.on:
            return {}
        out = {k: round(float(v), 4) for k, v in self._stats.items()}
        out["beta"] = round(float(self.mem.beta), 2)
        out["W rms"] = round(float(self.mem.W.detach().float().square().mean().sqrt()), 4)
        return out

    # ---- scoring ----
    @torch.no_grad()
    def token_logprobs(self, idx, mask):
        if not self.on:
            return super().token_logprobs(idx, mask)
        inject, ys = self.prepare(idx)
        h, ys = self.features(idx, inject)[mask], [v[mask] for v in ys]
        out = [F.log_softmax(self.logits(h[at:at + 4096], [v[at:at + 4096] for v in ys]).float(), -1)[:, self.inv]
               for at in range(0, len(h), 4096)]
        return torch.cat(out) if out else h.new_zeros(0, self.c.vocab, dtype=torch.float32)


# ---------------------------------------------------------------- the reference arm R: reverse training on the facts
def reverse_words(sentence, keep):
    """Entity-preserving reversal (Golovneva et al., arXiv 2403.13799): word order reversed, the names kept whole."""
    marks = {}
    for k, e in enumerate(sorted(keep, key=len, reverse=True)):
        if e in sentence:
            marks[f"\x00{k}\x00"] = e
            sentence = sentence.replace(e, f"\x00{k}\x00")
    out = " ".join(reversed(sentence.rstrip(".").split(" "))) + "."
    for m, e in marks.items():
        out = out.replace(m, e)
    return out


class Source(facts.FactSource):
    """The made-up facts, every document both as written and entity-preserving reversed (reverse training on the
    facts only; the real text stays forward). Mix at 0.2 for the forward sightings of {"facts": 0.1}. Reversed
    copies are not counted as sightings. Scoring is the facts testbed's."""
    def _deal(self):
        f, texts, owners = self.f, [], []
        for i, attrs in f.documents(self.rng):
            parts = [f.sentence(i, a, self.rng, later=j > 0) for j, a in enumerate(attrs)]
            note = f" (Filed under {self.rng.choice(f.rare)}, {self.rng.choice(f.rare)}.)"
            keep = [f.full(i), f.names[i][1]] + [str(f.value[a][i]) for a in attrs]
            texts += [" " + " ".join(parts) + note + "\n\n", " " + " ".join(reverse_words(p, keep) for p in parts) + note + "\n\n"]
            owners += [(i, [facts.ATTRS.index(a) for a in attrs]), (i, [])]
        order = self.rng.permutation(len(texts))
        ids = self.encode([texts[k] for k in order])
        self.docs = [(owners[k][0], owners[k][1], np.asarray(t, dtype=np.int64), len(t) - 1) for k, t in zip(order, ids)]
        self.cursor, self.passes = 0, self.passes + 1


# ---------------------------------------------------------------- CPU checks
if __name__ == "__main__":
    import time
    from tokenizers import Tokenizer
    import warnings
    warnings.filterwarnings("ignore", "CUDA is not available")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    failed = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
        if not ok:
            failed.append(name)

    tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    enc = lambda s: tok.encode(s).ids
    recipe = dict(vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=256)
    t0 = time.time()
    torch.manual_seed(0)
    m = base.make(Model, "1m", device="cpu", **recipe, d=128, rows=2048)
    data = np.memmap(ROOT / "data" / "pieces" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    sv = segment(torch.from_numpy(data[:1 << 20].astype(np.int64)).view(256, -1), m.space, m.wordy, m.upper, m.mult)
    share = m.rare[sv["hash"][sv["end"]] % BUCKETS].float().mean()
    print(f"built the 1m mirror model in {time.time() - t0:.1f} s (rare table from 20M training pieces); {share:.3f} of "
          f"held-out units are rare; vocabulary kinds (continue, capital, fresh) {[hi - lo for lo, hi in m.kinds]}")

    import inspect   # 0. every argument reaches the Model: base.make sends names of arch.Cfg fields to the config
    clash = set(inspect.signature(Model.__init__).parameters) & set(base.arch.Cfg.__dataclass_fields__)
    check("no Model argument shares a name with arch.Cfg", not clash
          and base.make(Model, "1m", device="cpu", **recipe, d=64, rows=256, blend=[1, 0, 0]).blend == [1, 0, 0], f"{clash}")

    # 1. units on a fact sentence
    text = " Galka Morlin wrote The Silent River. Morlin's birthplace was Kaloton in 1823. (Filed under kalomi, rasedo.)"
    ids = torch.tensor([enc(text)])
    s = segment(ids, m.space, m.wordy, m.upper, m.mult)
    found, rare_found = [], []
    for e in torch.nonzero(s["end"][0]).flatten().tolist():
        unit = tok.decode(ids[0, s["us"][0, e]: e + 1].tolist()).strip()
        found.append(unit)
        if m.rare[s["hash"][0, e] % BUCKETS]:
            rare_found.append(unit)
    want = ["Galka Morlin", "wrote", "The Silent River", "Morlin", "birthplace", "was", "Kaloton", "in", "1823", "Filed", "under", "kalomi", "rasedo"]
    check("unit rule", found == want, f"{found}")
    check("rare rule", {"Galka Morlin", "The Silent River", "Kaloton", "kalomi", "rasedo"} <= set(rare_found)
          and not {"wrote", "was", "in", "under"} & set(rare_found), f"rare: {rare_found}")
    # counted on the training mix, the facts' boilerplate is common and their names, titles and towns stay rare
    ft = facts.Facts(6000, 1000)
    sur, job = ft.names[0][1], str(ft.value["job"][0])
    doc = torch.tensor([enc(f" {ft.full(0)} wrote {ft.value['book'][0]}. {sur}'s birthplace was {ft.value['town'][0]}. "
                            f"Working as a {job} was how {sur} earned a living. (Filed under {ft.rare[0]}, {ft.rare[1]}.)")])
    mixed = rare_table("bpe4096", (m.space, m.wordy, m.upper), m.mult, mix={"facts": 0.1})
    sd = segment(doc, m.space, m.wordy, m.upper, m.mult)
    rare_mixed = {tok.decode(doc[0, sd["us"][0, e]: e + 1].tolist()).strip()
                  for e in torch.nonzero(sd["end"][0]).flatten().tolist() if mixed[sd["hash"][0, e] % BUCKETS]}
    check("rare rule on the training mix", {ft.full(0), str(ft.value["book"][0]), sur, str(ft.value["town"][0])} <= rare_mixed
          and not {"Filed", "birthplace", "Working", job, ft.rare[0], ft.rare[1]} & rare_mixed, f"rare: {sorted(rare_mixed)}")

    # 2. in-text signatures equal phrase_signatures, and the read is held from one piece after the unit
    U = m.units(ids)
    G = codes(4096, m.d)
    sig = phrase_signatures(G, [enc(" Galka Morlin"), enc(" The Silent River")])
    check("in-text signature = phrase signature", torch.allclose(U["a"][0, :2], sig, atol=1e-5))
    first_end = len(enc(" Galka Morlin")) - 1
    hold_ok = U["hold_ok"][0]
    check("read starts one piece after the unit", not hold_ok[: first_end + 1].any() and bool(hold_ok[first_end + 1]))

    # 3. causality: changing piece t0 changes nothing before t0 (units, reads, logits), for many t0 and pieces
    src = facts.FactSource("bpe4096", 256, seed=0, shown=300, unseen=50)
    x = torch.cat((torch.from_numpy(src.next(2)[:, :256]), torch.from_numpy(data[:512].astype(np.int64)).view(2, 256)))
    m.eval()
    with torch.no_grad():
        m.mem.W.normal_(0, 0.2)
        m.inject.weight.normal_(0, 0.02)
        m.gate_b.fill_(1.0)
        full = m.token_logprobs(x, torch.ones_like(x, dtype=torch.bool)).view(4, 256, -1)
        rng = np.random.default_rng(0)
        cont_piece, cap_piece = enc("ing")[0], enc(" Paris")[0]
        worst = 0.0
        for t_change in rng.integers(1, 256, 24).tolist() + [255]:
            for new in (cont_piece, cap_piece, int(rng.integers(0, 4096))):
                x2 = x.clone()
                x2[:, t_change] = new
                lp = m.token_logprobs(x2, torch.ones_like(x, dtype=torch.bool)).view(4, 256, -1)
                worst = max(worst, (lp[:, :t_change] - full[:, :t_change]).abs().max().item())
        check("causality (logits before a changed piece are unchanged)", worst < 1e-5, f"largest change {worst:.2e}")
        # the same through loss() in training mode, where the batch's read budget binds
        m.train()
        m._stats = {}
        _, per = m.loss(x[:, :-1], x[:, 1:])
        unread, worst = float(m._stats["overflow"]), 0.0
        for t_change in rng.integers(1, 255, 12).tolist():
            for new in (cont_piece, cap_piece):
                x2 = x.clone()
                x2[:, t_change] = new
                _, per2 = m.loss(x2[:, :-1], x2[:, 1:])
                worst = max(worst, (per[:, :t_change - 1] - per2[:, :t_change - 1]).abs().max().item())
        check("causality through loss(), read budget binding", worst < 1e-5 and unread > 0, f"largest change {worst:.2e}, unread {unread:.2f}")
        compiled = torch.compile(m.features, backend="aot_eager", fullgraph=True)
        inject, _ = m.prepare(x[:, :-1])
        check("features(idx, inject) traces as one graph", torch.allclose(compiled(x[:, :-1], inject).float(), m.features(x[:, :-1], inject).float()))

        # 4. proper log-probabilities, and loss() agrees with token_logprobs()
        m.eval()
        lp = m.token_logprobs(x[:, :-1], torch.ones(4, 255, dtype=torch.bool))
        _, per = m.loss(x[:, :-1], x[:, 1:])
        got = -lp.gather(1, x[:, 1:].reshape(-1, 1)).view(4, 255)
        check("log-probabilities sum to one", torch.allclose(lp.exp().sum(-1), torch.ones(len(lp)), atol=1e-4))
        check("loss() = -token_logprobs() at the targets", torch.allclose(per, got, atol=1e-4), f"{(per - got).abs().max():.2e}")

        # 5. a held-out pass does not write anything: before_step leaves the scores alone (no self-leak)
        m.train()
        m.before_step(x, 0, 0.0)   # same beta as before
        m._cache = None
        m.eval()
        check("before_step does not change any score", torch.allclose(m.token_logprobs(x[:, :-1], torch.ones(4, 255, dtype=torch.bool)), lp, atol=1e-6))

    # 6. off = base; an empty memory = base
    torch.manual_seed(0)
    plain = base.make(base.Model, "1m", device="cpu", **recipe).eval()
    torch.manual_seed(0)
    off = base.make(Model, "1m", device="cpu", **recipe, on=False).eval()
    torch.manual_seed(0)
    empty = base.make(Model, "1m", device="cpu", **recipe, d=128, rows=2048).eval()
    with torch.no_grad():
        empty.mem.W.zero_()
        mask = torch.ones(4, 255, dtype=torch.bool)
        ref = plain.token_logprobs(x[:, :-1], mask)
        check("on=False reproduces the base model", torch.equal(off.token_logprobs(x[:, :-1], mask), ref)
              and plain.loss(x[:, :-1], x[:, 1:])[0].item() == off.loss(x[:, :-1], x[:, 1:])[0].item())
        e_lp = empty.token_logprobs(x[:, :-1], mask)
        check("an empty memory reproduces the base model", torch.allclose(e_lp, ref, atol=1e-5), f"{(e_lp - ref).abs().max():.2e}")

    # 7. one pair stored by hand: both directions, all three energies; the head spells a 3-piece name
    X, Yp = enc(" Galka Morlin"), enc(" The Silent River")
    for energy in ("cubic", "sixth", "lse"):
        mem = Memory(256, 64, energy)
        with torch.no_grad():
            mem.beta.fill_(24.0)
            G = codes(4096, 256)
            ax, ay = phrase_signatures(G, [X, Yp])
            mem.W.zero_()
            mem.W[0] = ax - ay
            fwd, rev = mem(ax), mem(ay)
        okf = F.cosine_similarity(fwd, ay - ax, dim=0) > 0.99
        okr = F.cosine_similarity(rev, ax - ay, dim=0) > 0.99
        check(f"hand-stored pair recalls both ways ({energy})", bool(okf and okr),
              f"cos forward {F.cosine_similarity(fwd, ay - ax, dim=0):.3f}, reverse {F.cosine_similarity(rev, ax - ay, dim=0):.3f}")
    with torch.no_grad():
        mm = base.make(Model, "1m", device="cpu", **recipe, d=256, rows=64).eval()
        mm.mem.W.zero_()
        mm.mem.beta.fill_(24.0)
        name = enc(" Galka Morlin")[:3]   # ' G', 'alk', 'a': a capital start, then two continuing pieces
        book = enc(" The Silent River")
        ax, ay = phrase_signatures(codes(4096, 256), [book, name])
        mm.mem.W[0] = ax - ay
        prompt = enc(" The author who wrote The Silent River is")
        seq = torch.tensor([prompt + name])
        inject, ys = mm.prepare(seq)
        h = torch.zeros(1, seq.shape[1], mm.c.width)
        bonus = (mm.logits(h, ys) - mm.logits(h, [torch.zeros_like(v) for v in ys]))[..., mm.inv][0]
        spelled = bonus[len(prompt) - 1: len(prompt) - 1 + len(name)].argmax(-1).tolist()
        check("the unbinding head spells a 3-piece name from one recalled vector", spelled == name,
              f"{[tok.decode([v]) for v in spelled]} for {[tok.decode([v]) for v in name]}")

    # 8. a few training steps lower the loss; the pair loss starts on a pair's second sighting
    torch.manual_seed(0)
    m = base.make(Model, "1m", device="cpu", **recipe, d=128, rows=2048)
    opts = base.optimizers(m, "muon", 2e-3)
    batch = torch.from_numpy(src.next(8)[:, :129])
    losses, pair_counts = [], []
    for step in range(8):
        m.before_step(batch[:, :-1], step, step / 8)
        loss, per = m.loss(batch[:, :-1], batch[:, 1:])
        aux = m.aux_loss(batch[:, :-1], batch[:, 1:], per)
        (loss + aux).backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        losses.append(loss.item())
        pair_counts.append(float(m._stats.get("pairs", 0)) if aux != 0.0 else 0)
    check("training steps lower the loss", losses[-1] < losses[0] - 0.1, f"{losses[0]:.3f} -> {losses[-1]:.3f}")
    check("pair loss: none at first sighting, some after", pair_counts[0] == 0 and pair_counts[1] > 0, f"pairs per step {pair_counts[:3]}")
    rep = torch.tensor([enc(" Galka Morlin wrote The Silent River. Morlin was born in Kaloton. Morlin wrote it.")])
    m.reads = 1.0   # every unit of this one short window is read
    for step in (8, 9):   # the second sighting passes the doorkeeper
        m.before_step(rep, step, 1.0)
        m._cache = None
    m.reads = 0.08
    ax, ay = m._pairs
    check("no pair of a unit with itself (Morlin ... Morlin)", len(ax) >= 6 and bool(((ax - ay).abs().amax(-1) > 1e-6).all()), f"{len(ax)} pairs")
    with torch.no_grad():   # the probe keeps the training numbers through a held-out pass
        m.loss(batch[:, :-1], batch[:, 1:])
        before = {k: float(v) for k, v in m._stats.items()}
        m.eval()
        m.loss(batch[:, :-1].flip(0)[:2], batch[:, 1:].flip(0)[:2])
        m.train()
    check("a held-out pass leaves the probe's training numbers alone", {k: float(v) for k, v in m._stats.items()} == before)
    print("probe:", m.probe())

    # 8b. the doorkeeper: earlier keys only, duplicates filed once, neighbouring bits and the dump untouched
    door = torch.zeros(DOOR // 63 + 1, dtype=torch.long)
    keys = torch.tensor([[5, 5, 6, 62, 63, 125, 126, DOOR - 1, 7]])
    valid = torch.tensor([[True] * 8 + [False]])
    s1, n1 = door_seen_and_file(door, keys, valid)
    s2, _ = door_seen_and_file(door, keys, valid)
    s3, _ = door_seen_and_file(door, torch.tensor([[4, 7, 61, 64, 124, 127, DOOR - 2]]), torch.ones(1, 7, dtype=torch.bool))
    check("doorkeeper", not s1.any() and int(n1) == 7 and s2[0, :8].all() and not s2[0, 8] and not s3.any()
          and bool((door >= 0).all()), f"filed {int(n1)}, second sighting {s2.tolist()}, neighbours {s3.tolist()}")

    # 9. the reverse-training source
    rs = Source("bpe4096", 256, seed=0, shown=300, unseen=50)
    check("reverse source windows", rs.next(4).shape == (4, 257) and rs.next(4).max() < 4096)
    check("entity-preserving reversal", reverse_words("Galka Morlin wrote The Silent River.", ["Galka Morlin", "The Silent River"])
          == "The Silent River wrote Galka Morlin.")

    # 10. reads per window on real text and facts at 10M size (cap = reads x ctx)
    with torch.no_grad():
        m10 = base.make(Model, "10m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=512,
                        mix={"facts": 0.1})   # the plan's rare rule (cached from the check above)
        big = facts.FactSource("bpe4096", 512, seed=0)
        real = torch.from_numpy(data[: 64 * 512].astype(np.int64)).view(64, 512)
        for label, w in (("real text", real), ("facts", torch.from_numpy(big.next(64)[:, :512]))):
            m10._stats = {}
            m10.units(w)
            print(f"   {label} alone: {float(m10._stats['reads']):.1f} reads per 512-piece window, unread {float(m10._stats['overflow']):.3f}")
        mixed = torch.cat((real[:58], torch.from_numpy(big.next(6)[:, :512])))   # the 10% facts mix
        m10._stats = {}
        m10.units(mixed)
        check("read budget covers a 10%-facts batch", float(m10._stats["overflow"]) < 0.02, f"unread {float(m10._stats['overflow']):.3f}")
        rng = np.random.default_rng(1)
        train = np.memmap(ROOT / "data" / "pieces" / "bpe4096" / "train.bin", dtype=np.uint16, mode="r")
        for step in range(4):   # doorkeeper load: a 1200 s 10m run is about 9,000 steps
            at = rng.integers(0, len(train) - 600, 58)
            w = torch.cat((torch.from_numpy(train[at[:, None] + np.arange(512)].astype(np.int64)), torch.from_numpy(big.next(6)[:, :512])))
            m10.before_step(w, step, 0.0)
            m10._cache = None
        fill = float(m10._stats["door fill"]) / 4 * 9000
        check("doorkeeper stays mostly empty over a full 10m run", fill < 0.1, f"projected share of bits set after 9,000 steps {fill:.3f}")
        print(f"   10m mirror: {sum(p.numel() for p in m10.parameters()) / 1e6:.2f}M parameters, memory {m10.mem.W.numel() / 1e6:.2f}M")
    print("ALL PASS" if not failed else f"FAILED: {failed}")
