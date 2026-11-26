"""Stage 0 of the Any-Side Ledger (I13), CPU only: build both notebooks by plain counting over the training mix.

    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/ledger_gate.py              the full gate (~300M pieces)
    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/ledger_gate.py --tokens 2e6 --rows 20    a quick try

No model: every line is admitted (the worst-case load; in training only missed words are written). The training
mix is the memory protocol's: random 512-piece windows of data/pieces/bpe4096/train.bin with 10% of the windows
replaced by made-up-fact documents (facts.FactSource), batches of 64, about as many pieces as a 1,200-second run
reads (~300M). Two tables are built from the same write events: the ledger (word-set and spelling addresses,
filed from every side) and the ordinary counted table (the last 3 and last 6 pieces in order, forward only).

Gates (shortlist.md, I13 kill test, stage 0):
 (a) the ledger ends under half full and more than 70% of the lines from facts stated once are still there;
 (b) new-wording prompts (facts.py's held-out wordings) and reverse prompts: the share whose address finds a line
     whose top piece is the right first piece. Word-set address at least 50% (new wordings) and 40% (reverse),
     and at least 20 points above the best ordinary address (last 3, last 6, or 6 backing off to 3);
 (c) real held-out text (val.bin, positions whose 16 pieces up to and including the target, about 54 letters,
     never occur in train.bin): the share of important-word starts where the word-set line is right and the
     ordinary table is wrong or silent, at least 1%.
Results go to research/nls/mech/ledger_gate_result.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import facts  # noqa: E402
import ledger as led  # noqa: E402

ROOT = HERE.parents[2]
DATA = ROOT / "data" / "pieces" / "bpe4096"


class TrackedFacts(facts.FactSource):
    """facts.FactSource (the same documents, the same random stream) that also says, for every piece of a window,
    whose document it is in and which fact's answer it spells (a piece of the value or of the name in that
    statement: the attribute's index; -1 otherwise, e.g. the 'Filed under' note)."""
    def _deal(self):
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(DATA / "tokenizer.json"))
        docs = self.f.documents(self.rng)
        texts, owners, spans = [], [], []
        for i, attrs in docs:
            parts = [self.f.sentence(i, a, self.rng, later=j > 0) for j, a in enumerate(attrs)]
            note = f" (Filed under {self.rng.choice(self.f.rare)}, {self.rng.choice(self.f.rare)}.)"
            texts.append(" " + " ".join(parts) + note + "\n\n")
            owners.append((i, [facts.ATTRS.index(a) for a in attrs]))
            sp, at_ = [], 1
            for j, (a, part) in enumerate(zip(attrs, parts)):
                name = self.f.names[i][1] if j > 0 else self.f.full(i)
                for word in (str(self.f.value[a][i]), name):
                    k = part.find(word)
                    if k >= 0:
                        sp.append((at_ + k, at_ + k + len(word), facts.ATTRS.index(a)))
                at_ += len(part) + 1
            spans.append(sp)
        self.docs = []
        for (i, attrs), e, sp in zip(owners, tk.encode_batch(texts), spans):
            ids = np.asarray(e.ids, dtype=np.int64)
            ans = np.full(len(ids), -1, dtype=np.int64)
            for j, (a, b) in enumerate(e.offsets):
                for s0, s1, attr in sp:
                    if a < s1 and b > s0:
                        ans[j] = attr
            self.docs.append((i, attrs, ids, ans))
        self.cursor, self.passes = 0, self.passes + 1

    def tracked(self, count):
        out = np.zeros((count, self.ctx + 1), dtype=np.int64)
        who = np.full((count, self.ctx + 1), -1, dtype=np.int64)
        ans = np.full((count, self.ctx + 1), -1, dtype=np.int64)
        for r in range(count):
            row, wrow, arow, fill = [], [], [], 0
            while fill < self.ctx + 1:
                if self.cursor == len(self.docs):
                    self._deal()
                i, attrs, t, an = self.docs[self.cursor]
                self.cursor += 1
                row.append(t)
                wrow.append(np.full(len(t), i))
                arow.append(an)
                if fill + len(t) <= self.ctx + 1:
                    self.seen[i, attrs] += 1
                fill += len(t)
            out[r], who[r], ans[r] = (np.concatenate(a)[: self.ctx + 1] for a in (row, wrow, arow))
        return out, who, ans


def tops(table, key, ok):
    """Both copies added: (lines' total count, top piece) per position."""
    p, c = led.table_read(table, key, ok)
    n, _, top, _ = led.summarize(p, c)
    return n, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=300e6, help="pieces of training mix to count")
    ap.add_argument("--rows", type=int, default=26, help="log2 rows per notebook copy")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--share", type=float, default=0.1, help="share of windows that are fact documents")
    ap.add_argument("--val", type=float, default=3e6, help="held-out pieces to check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "ledger_gate_result.json"))
    a = ap.parse_args()
    torch.manual_seed(0)
    t_start = time.time()
    words = led.Words("bpe4096")
    rows = 1 << a.rows
    tab_l = torch.zeros(2, rows, dtype=torch.long)   # the ledger
    tab_n = torch.zeros(2, rows, dtype=torch.long)   # the ordinary counted table
    train = np.fromfile(DATA / "train.bin", dtype=np.uint16)
    src = TrackedFacts("bpe4096", a.ctx, seed=a.seed)
    win_rng, mix_rng = np.random.default_rng(2024 + a.seed), np.random.default_rng(1000 + a.seed)
    level = torch.from_numpy(np.asarray(src.f.level, dtype=np.int64))
    steps = int(a.tokens // (a.batch * a.ctx))
    once = []   # lines from statements of facts stated once (level 1): (fold, key, piece)
    stats = dict(events_l=0, dropped_l=0, events_n=0, dropped_n=0, fact_windows=0)
    print(f"counting {steps} steps of {a.batch} x {a.ctx + 1} pieces ({steps * a.batch * a.ctx / 1e6:.0f}M), "
          f"2 x 2^{a.rows} rows per table", flush=True)
    for step in range(steps):
        at_ = win_rng.integers(0, len(train) - a.ctx - 1, a.batch)
        win = train[at_[:, None] + np.arange(a.ctx + 1)].astype(np.int64)
        who = np.full(win.shape, -1, dtype=np.int64)
        ans = np.full(win.shape, -1, dtype=np.int64)
        pick = np.flatnonzero(mix_rng.random(a.batch) < a.share)
        if len(pick):
            win[pick], who[pick], ans[pick] = src.tracked(len(pick))
            stats["fact_windows"] += len(pick)
        win = torch.from_numpy(win)
        d = words.parse(win)
        every = torch.ones_like(win, dtype=torch.bool)
        f, k, p, tgt, _ = words.events(d, every, "set", "any")
        n, dr = led.table_write(tab_l, f, k, p)
        stats["events_l"] += int(n)
        stats["dropped_l"] += int(dr)
        fn, kn, pn, *_ = words.events(d, every, "ngram", "forward")
        n, dr = led.table_write(tab_n, fn, kn, pn)
        stats["events_n"] += int(n)
        stats["dropped_n"] += int(dr)
        if len(pick):   # answer lines of facts stated once: the target spells the value or the name
            w_, a_ = torch.from_numpy(who).view(-1)[tgt], torch.from_numpy(ans).view(-1)[tgt]
            mine = (w_ >= 0) & (a_ >= 0) & (level[w_.clamp(min=0)] == 1)
            once.append(torch.stack((f[mine], k[mine], p[mine], w_[mine] * 4 + a_[mine]), 1))
        if (step + 1) % max(1, steps // 20) == 0:
            el = time.time() - t_start
            print(f"  step {step + 1}/{steps}: {el / 60:.1f} min, ledger {led.filled(tab_l):.3f} full, "
                  f"ordinary {led.filled(tab_n):.3f} full, ledger events dropped {stats['dropped_l'] / max(1, stats['events_l'] + stats['dropped_l']):.3f}",
                  flush=True)
    res = {"settings": vars(a), "steps": steps, "pieces counted": steps * a.batch * (a.ctx + 1), **stats,
           "fact passes": src.passes, "count minutes": round((time.time() - t_start) / 60, 1)}
    res["ledger filled"] = round(led.filled(tab_l), 4)
    res["ordinary filled"] = round(led.filled(tab_n), 4)
    lv = np.asarray(src.f.level)
    for x in facts.LEVELS:
        res[f"exposures level {x}"] = round(float(src.seen[lv == x].mean()), 2)

    # (a) lines from facts stated once: still there at the end?
    once = torch.unique(torch.cat(once), dim=0) if once else torch.zeros(0, 4, dtype=torch.long)
    if len(once):
        f, k, p, fact = once.unbind(1)
        row, tag = led.address(k, rows)
        t, p1, c1, p2, c2 = led.unpack(tab_l[f, row])
        alive = (t == tag) & (((p1 == p) & (c1 > 0)) | ((p2 == p) & (c2 > 0)))
        facts_, inv = torch.unique(fact, return_inverse=True)
        any_alive = torch.zeros(len(facts_), dtype=torch.long).index_add_(0, inv, alive.long()) > 0
        res["answer lines from facts stated once"] = len(once)
        res["share of those lines still there"] = round(float(alive.float().mean()), 4)
        res["facts stated once"] = len(facts_)
        res["share of those facts with an answer line still there"] = round(float(any_alive.float().mean()), 4)
    gate_a = res["ledger filled"] < 0.5 and res.get("share of those facts with an answer line still there", 0) > 0.7

    # (b) new-wording and reverse prompts
    items = src.items()
    enc = src.encode
    prompts = enc([" " + it[3] for it in items])
    fulls = enc([" " + it[3] + " " + it[4] for it in items])
    right = torch.tensor([fu[len(pr)] for pr, fu in zip(prompts, fulls)])
    surname = torch.tensor([enc([" " + src.f.names[it[1]][1]])[0][0] for it in items])   # the surname's first piece
    width = max(map(len, prompts))
    x = torch.zeros(len(items), width, dtype=torch.long)
    for r, pr in enumerate(prompts):
        x[r, : len(pr)] = torch.tensor(pr)
    last = torch.tensor([len(pr) - 1 for pr in prompts])[:, None]
    hits = {}
    for at0 in range(0, len(items), 4096):
        d = words.parse(x[at0: at0 + 4096])
        lst = last[at0: at0 + 4096]
        g = lambda v: v.gather(1, lst)
        want = right[at0: at0 + 4096, None]
        nl, tl = tops(tab_l, g(d.k0), g(d.ok0))
        p_, c_ = led.table_read(tab_l, g(d.k0), g(d.ok0))
        in_slot = ((p_ == want[..., None]) & (c_ > 0)).any(-1)
        n3, t3 = tops(tab_n, g(d.g3), g(d.ok3))
        n6, t6 = tops(tab_n, g(d.g6), g(d.ok6))
        back = torch.where(n6 > 0, t6, t3)
        for name, v in (("word set", (nl > 0) & (tl == want)), ("last 3", (n3 > 0) & (t3 == want)),
                        ("last 6", (n6 > 0) & (t6 == want)), ("6 then 3", ((n6 > 0) | (n3 > 0)) & (back == want)),
                        ("word set has a line", nl > 0), ("word set: right piece in a slot", in_slot),
                        ("word set: top is the surname", (nl > 0) & (tl == surname[at0: at0 + 4096, None]))):
            hits.setdefault(name, []).append(v[:, 0])
    hits = {k: torch.cat(v).float().numpy() for k, v in hits.items()}
    kind = np.array([it[0] for it in items])
    attr = np.array([it[2] for it in items])
    il = np.array([src.f.level[it[1]] for it in items])
    grp = np.array([src.f.group[it[1]] for it in items])
    fwd, rev, never = (kind == "forward") & (il > 0), kind == "reverse", (kind == "forward") & (il == 0)
    fam, fam_rev = (kind == "familiar") & (il > 0), kind == "familiar_reverse"   # facts.py's second view (information)
    share = lambda name, sel: round(float(hits[name][sel].mean()), 4) if sel.any() else None
    b = {}
    for name in ("word set", "last 3", "last 6", "6 then 3"):
        b[f"new wording, {name}"] = share(name, fwd)
        b[f"reverse, {name}"] = share(name, rev)
        b[f"familiar wording (information), {name}"] = share(name, fam)
        b[f"familiar reverse (information), {name}"] = share(name, fam_rev)
    for x_ in facts.LEVELS:
        b[f"new wording level {x_}: word set / best ordinary"] = [share("word set", fwd & (il == x_)),
                                                                  max(share(n, fwd & (il == x_)) for n in ("last 3", "last 6", "6 then 3"))]
        b[f"reverse level {x_}: word set"] = share("word set", rev & (il == x_))
    for at_name in facts.ATTRS:
        b[f"new wording {at_name}: word set"] = share("word set", fwd & (attr == at_name))
    for g_ in range(3):
        b[f"reverse group {g_} ({['name-first only', 'value-first only', 'both'][g_]}): word set"] = share("word set", rev & (grp == g_))
    b["new wording, word set has a line"] = share("word set has a line", fwd)
    b["new wording, word set: right piece in a slot"] = share("word set: right piece in a slot", fwd)
    b["reverse, word set has a line"] = share("word set has a line", rev)
    b["reverse, word set: right piece in a slot"] = share("word set: right piece in a slot", rev)
    b["reverse, word set: top piece is the surname's first piece"] = share("word set: top is the surname", rev)
    b["never-seen people: word set finds a line"] = share("word set has a line", never)
    b["never-seen people: word set's top piece is the asked value"] = share("word set", never)
    res["facts"] = b
    best_fwd = max(b[f"new wording, {n}"] for n in ("last 3", "last 6", "6 then 3"))
    best_rev = max(b[f"reverse, {n}"] for n in ("last 3", "last 6", "6 then 3"))
    gate_b = (b["new wording, word set"] >= 0.5 and b["reverse, word set"] >= 0.4
              and b["new wording, word set"] >= best_fwd + 0.2 and b["reverse, word set"] >= best_rev + 0.2)

    # (c) real held-out text with no 16-piece overlap with training
    t0 = time.time()
    R16 = np.random.default_rng(5).integers(0, 2**63, (16, 4096), dtype=np.int64).astype(np.uint64)

    def grams(arr):   # hash of arr[i : i + 16] for every i
        h = np.zeros(len(arr) - 15, dtype=np.uint64)
        for j in range(16):
            h += R16[j][arr[j: len(arr) - 15 + j]]
        return h

    seen16 = np.unique(grams(train))
    val = np.fromfile(DATA / "val.bin", dtype=np.uint16)[: int(a.val)]
    hv = grams(val)
    overlap = np.zeros(len(val), dtype=bool)   # overlap[g]: the 16 pieces ending at g occur in train.bin
    pos = np.searchsorted(seen16, hv).clip(max=len(seen16) - 1)
    overlap[15:] = seen16[pos] == hv
    del seen16
    L = a.ctx + 1
    nwin = len(val) // L
    tot = dict(starts=0, overlapping=0, ledger_line=0, ledger_right=0, ordinary_right=0, ledger_only=0, ordinary_line=0)
    for w0 in range(0, nwin, 64):
        idx = np.arange(w0, min(nwin, w0 + 64))
        win = torch.from_numpy(val[idx[:, None] * L + np.arange(L)].astype(np.int64))
        ov = torch.from_numpy(overlap[idx[:, None] * L + np.arange(L)])
        d = words.parse(win)
        inQ, *_ = words.spans(d)
        start = inQ & (d.ar == d.rs) & (d.ar >= 16)   # an important word begins here (and 16 pieces before it)
        nl, tl = tops(tab_l, d.k0, d.ok0)
        n3, t3 = tops(tab_n, d.g3, d.ok3)
        n6, t6 = tops(tab_n, d.g6, d.ok6)
        sh = lambda v: led.sh(v)   # the read before the word's first piece
        nl, tl, n3, t3, n6, t6 = map(sh, (nl, tl, n3, t3, n6, t6))
        back = torch.where(n6 > 0, t6, t3)
        ok_l = (nl > 0) & (tl == win)
        ok_n = ((n6 > 0) | (n3 > 0)) & (back == win)
        tot["overlapping"] += int((start & ov).sum())
        s = start & ~ov
        tot["starts"] += int(s.sum())
        tot["ledger_line"] += int((s & (nl > 0)).sum())
        tot["ledger_right"] += int((s & ok_l).sum())
        tot["ordinary_line"] += int((s & ((n6 > 0) | (n3 > 0))).sum())
        tot["ordinary_right"] += int((s & ok_n).sum())
        tot["ledger_only"] += int((s & ok_l & ~ok_n).sum())
    c = {"important-word starts checked": tot["starts"], "left out (16-piece overlap with training)": tot["overlapping"]}
    for k_ in ("ledger_line", "ledger_right", "ordinary_line", "ordinary_right", "ledger_only"):
        c[{"ledger_line": "word set has a line", "ledger_right": "word set right", "ordinary_line": "ordinary has a line",
           "ordinary_right": "ordinary right", "ledger_only": "word set right and ordinary wrong or silent"}[k_]] = round(tot[k_] / max(1, tot["starts"]), 4)
    c["minutes"] = round((time.time() - t0) / 60, 1)
    res["real text"] = c
    gate_c = c["word set right and ordinary wrong or silent"] >= 0.01

    res["gate (a) size and survival"] = gate_a
    res["gate (b) new wordings and reverse"] = gate_b
    res["gate (c) real text"] = gate_c
    res["stage 0 passed"] = gate_a and gate_b and gate_c
    res["total minutes"] = round((time.time() - t_start) / 60, 1)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
