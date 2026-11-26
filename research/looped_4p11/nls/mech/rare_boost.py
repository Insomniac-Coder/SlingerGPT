"""Second-Sighting Tally (module rare_boost; the "add those two too" design, problem 1: rare things get little blame).

The model and both optimisers are the recipe's, untouched (base.optimizers: Muon for block matrices, AdamW for the
rest, tables at 5x; no make_optimizers here). Only the TRAINING loss is reweighted:
    L = sum_p w_p l_p / sum_p w_p,   w_p = 1 + k s b_p      (no gradient through w; l_p = base.Model.loss's per-position loss)
Links (the Gate 0 fix of 2026-11-17: whole words, both sides, re-reads are not new sightings). Units are words or runs of
capitalised words (mirror.segment); anchors are units rarer than `rarity` of the words in a 20M-piece sample of the
training text (mirror.rare_table). A target piece belongs to its word v, the whole unit (found by reading ahead to the
unit's last piece), and every piece of v gets v's weight. v has up to two anchors: the latest rare unit ending at most W
pieces before v starts, and the first rare unit ending at most W pieces after v ends. Each gives the link (u, v); both
sides share one key. v's passage is the 32 pieces centred on its last piece (words whose passage does not fit in the
window are skipped: no bonus, no write); a passage seen before is a re-read of the same text, not a new sighting.
Tables (buffers, never trained, never saved, nothing per weight):
    n_unit[u]    sightings of each rare unit in new passages, 2^22 int32 (the rare table's buckets)
    n_link[u,v]  count-min, 2 rows of 2^link_log2 one-byte counters saturating at 255 (+1 dump byte, never read)
    n_piece[y]   running target-piece counts; "common" pieces are its `top` largest; a common word has only common pieces
    door         passages seen: 2^31 bits, 2 hashes (mirror.door_seen_and_file)
Read (before this batch writes), per side: n = n_unit[u]; c = min over the 2 rows, minus 1 in a re-read (sightings in
    other passages); f = n_piece[v's rarest piece] / sum (never below v's own share); chance = n 2W f.
    b = max over the sides of c^-power where c >= 1, c >= theta chance and v is a word that is not common; else 0.
    s = min(1, cap * positions / (k sum b)): the boost adds at most `cap` of the batch's positions.
Write (in the same call, after the read, so no batch reads its own counts): n_unit += 1 per rare unit ending in a new
    passage; n_link += 1 per side, once per occurrence of a non-common word in a new passage that the model got `wrong`
    (exp(-sum of the word's piece losses) < 0.5), and once in all when both sides have the same unit (review fix); n_piece += the batch's target counts; door += the batch's passages.
    Training mode only: the held-out loss is the plain mean and writes nothing.
Later pieces: a weight reads pieces after its target (the rest of its word, the anchor after it, its passage), but no
    model input does: features() is unchanged and causal, and w only scales the training loss (CPU check 3b).

args:  on (True; False = exactly the base model), mode ("tally"; "shuffle" = the control: the same weights on random
       positions of the batch, the same writes), k 4, window 16, theta 8, power 0.5, rarity 1e-6 (the design's 1e-5
       with the one Gate 0 retune), link_log2 28, top 128, cap 0.25, wrong 0.5
probe: flagged (share of positions with b > 0), weight (mean w), scale (mean s), averaged since the last mark;
       link_fill (share of link bytes set, from every 64th), units_M, counted_M (rare-unit sightings, pieces counted)

    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/rare_boost.py                    CPU checks (PASS/FAIL lines)
    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/rare_boost.py gate0 [N] [JSON]   GATE 0, counting only: N pieces
        (default 300M, the load of a 1200 s run: about 3 passes over the real text) of training text, facts mixed at
        0.1, ctx 512, every link written (the "model got it wrong" filter off: the worst case for table load); JSON =
        Tally overrides, e.g. '{"theta": 4}', '{"rarity": 1e-5}'. Appends to logs/rare_boost_gate0.jsonl.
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
sys.path.insert(0, str(HERE.parent))
import base  # noqa: E402
import facts  # noqa: E402
from mirror import BUCKETS, DOOR, P31, ROOT, door_seen_and_file, hash_mults, piece_kinds, rare_table, segment  # noqa: E402
from mirror import L as UNIT  # noqa: E402   (pieces of a unit its hash covers)

GRAM = 32   # pieces in a passage


def saturating_add(table, keys, ok):
    """table[key] += (times key appears where ok), saturating at 255 (uint8). The table's last slot is a dump that
    takes every write not wanted; it is never read. Duplicates are summed by sort + run lengths. No host sync."""
    dump = len(table) - 1
    k = torch.where(ok, keys, dump).sort().values
    first = k != F.pad(k, (1, 0), value=-1)[:-1]
    run = first.cumsum(0) - 1
    size = torch.zeros_like(k).index_add_(0, run, torch.ones_like(k))
    new = (table[k].long() + size[run]).clamp(max=255).to(table.dtype)
    table.index_put_((torch.where(first, k, dump),), new)


class Tally(nn.Module):
    def __init__(self, vocab=4096, k=4.0, window=16, theta=8.0, power=0.5, rarity=1e-6, link_log2=28, top=128,
                 cap=0.25, wrong=0.5, seed=31):
        super().__init__()
        self.k, self.W, self.theta, self.power, self.top, self.cap = k, window, theta, power, top, cap
        self.wrong, self.S = -math.log(wrong), 1 << link_log2
        kinds, mult = piece_kinds("bpe4096", vocab), hash_mults()
        g = torch.Generator().manual_seed(seed)
        bufs = dict(space=kinds[0], wordy=kinds[1], upper=kinds[2], mult=mult, rare=rare_table("bpe4096", kinds, mult, rarity),
                    n_unit=torch.zeros(BUCKETS, dtype=torch.int32), n_link=torch.zeros(2 * self.S + 1, dtype=torch.uint8),
                    n_piece=torch.zeros(vocab, dtype=torch.long), door=torch.zeros(DOOR // 63 + 1, dtype=torch.long),
                    hc=torch.randint(1, P31, (2, 3), generator=g), hg=torch.randint(1, P31, (2, GRAM), generator=g))
        for name, v in bufs.items():
            self.register_buffer(name, v, persistent=False)

    def link_slots(self, u, v):
        """(2, ...): one slot per count-min row. u, v, constants < 2^31: each product stays below 2^62."""
        h = self.hc
        return torch.stack([((h[r, 0] * u) % P31 + (h[r, 1] * v) % P31 + h[r, 2]) % P31 % self.S + r * self.S for r in range(2)])

    def links(self, idx, y):
        """Per position q of the window w = idx + y's last piece (q >= 1 are the targets): q's word, its links, its
        passage. Reads the tables, writes nothing."""
        w = torch.cat((idx, y[:, -1:]), 1)
        b, T = w.shape
        s = segment(w, self.space, self.wordy, self.upper, self.mult)
        pos = torch.arange(T, device=w.device).expand(b, T)
        first_from = lambda m: torch.flip(torch.cummin(torch.flip(torch.where(m, pos, T), [1]), 1).values, [1])   # first q' >= q in m
        K = min(GRAM, T)
        whole = lambda q: (q >= K // 2 - 1) & (q <= T - 1 - K // 2) | (T <= GRAM)   # the passage centred on q fits the window
        ends = s["end"] & self.rare[s["hash"] % BUCKETS]                  # last pieces of rare units
        e = first_from(s["end"])                                          # last piece of q's word (T: past the window)
        ok = (s["n"] > 0) & (e < T) & whole(e)
        e, start = e.clamp(max=T - 1), s["us"].clamp(min=0)
        before = F.pad(torch.cummax(torch.where(ends, pos, -1), 1).values, (1, 0), value=-1)[:, :-1].gather(1, start)
        after = F.pad(first_from(ends), (0, 1), value=T)[:, 1:].gather(1, e)
        has = torch.stack(((before >= 0) & (start - before <= self.W), (after < T) & (after - e <= self.W))) & ok
        at = torch.stack((before, after)).clamp(0, T - 1)
        common = self.common()
        low, plain = self.n_piece[w], common[w]   # over the pieces the unit's hash covers: rarest count; all common
        for j in range(1, UNIT):
            back, on = F.pad(w, (j, 0))[:, :T], s["n"] > j
            low = torch.where(on, torch.minimum(low, self.n_piece[back]), low)
            plain = plain & (~on | common[back])
        grams = ((w.unfold(1, K, 1)[None] + 1) * self.hg[:, None, None, :K]).sum(-1) % P31   # (2, b, T - K + 1), < 2^49
        seen = ((self.door[grams // 63] >> (grams % 63)) & 1).bool().all(0)
        gram = lambda q: (q - (K // 2 - 1)).clamp(0, T - K)                # the passage centred on q
        u = torch.stack([s["hash"].gather(1, a) for a in at])
        return dict(pos=pos, ok=ok, e=e, start=start, at=at, has=has, unit=u % BUCKETS, slots=self.link_slots(u, s["hash"].gather(1, e)),
                    low=low.gather(1, e), plain=plain.gather(1, e), again=seen.gather(1, gram(e)),
                    ends=ends & whole(pos) & ~seen.gather(1, gram(pos)), unit_at=s["hash"] % BUCKETS, grams=grams)

    def common(self):
        return torch.zeros_like(self.n_piece, dtype=torch.bool).index_fill_(0, self.n_piece.topk(self.top).indices, True)

    def side_bonus(self, L):
        """(2, b, T): each side's bonus at every window position (position 0 is no target)."""
        n = self.n_unit[L["unit"]]
        cm = self.n_link[L["slots"]]
        c = torch.minimum(cm[0], cm[1]).int() - L["again"].int()   # sightings in other passages (saturated: a lower bound)
        f = L["low"] / self.n_piece.sum().clamp(min=1)
        ok = L["has"] & ~L["plain"] & (c >= 1) & (c >= self.theta * 2 * self.W * n * f)
        return torch.where(ok, c.clamp(min=1).float() ** -self.power, 0.0)

    def bonus(self, L):
        return self.side_bonus(L).amax(0)[:, 1:]

    def write(self, L, y, per):
        """per: the targets' losses (b, t)."""
        self.n_unit.index_put_((L["unit_at"].flatten(),), L["ends"].flatten().int(), accumulate=True)
        sums = F.pad(F.pad(per.double(), (1, 0)).cumsum(1), (1, 0))   # sums[:, q] = loss of the targets before q
        wrong = sums.gather(1, L["e"] + 1) - sums.gather(1, L["start"]) > self.wrong   # the whole word's loss
        put = L["has"] & L["ok"] & (L["e"] == L["pos"]) & ~L["plain"] & ~L["again"] & wrong   # once per word, at its end
        same = L["has"][0] & (L["slots"][:, 0] == L["slots"][:, 1]).all(0)   # one unit on both sides: one sighting, one write
        put = put & torch.stack((torch.ones_like(same), ~same))
        saturating_add(self.n_link, L["slots"].flatten(), put.expand(2, *put.shape).flatten())
        self.n_piece.index_add_(0, y.flatten(), torch.ones_like(y.flatten()))   # not bincount: that syncs on the GPU
        for key in L["grams"]:
            door_seen_and_file(self.door, key, torch.ones_like(key, dtype=torch.bool))


class Model(base.Model):
    def __init__(self, c, on=True, mode="tally", k=4.0, window=16, theta=8.0, power=0.5, rarity=1e-6, link_log2=28,
                 top=128, cap=0.25, wrong=0.5, **args):
        super().__init__(c, **args)
        assert mode in ("tally", "shuffle"), mode
        self.on, self.mode, self._acc = on, mode, None
        if on:
            assert c.vocab == 4096, "units come from the bpe4096 pieces"
            self.tally = Tally(c.vocab, k, window, theta, power, rarity, link_log2, top, cap, wrong)

    @torch.no_grad()
    def weights(self, idx, y, per):
        """This training batch's w (b, t), then its writes."""
        t = self.tally
        L = t.links(idx, y)
        b = t.bonus(L)
        s = (t.cap * b.numel() / (t.k * b.sum()).clamp(min=1e-9)).clamp(max=1.0)
        w = 1 + t.k * s * b
        if self.mode == "shuffle":
            w = w.flatten()[torch.randperm(w.numel(), device=w.device)].view_as(w)
        t.write(L, y, per)
        row = torch.stack(((b > 0).float().mean(), w.mean(), s))
        self._acc = (row, 1) if self._acc is None else (self._acc[0] + row, self._acc[1] + 1)
        return w

    def loss(self, idx, y):
        mean, per = super().loss(idx, y)
        if not (self.on and self.training):
            return mean, per
        w = self.weights(idx, y, per.detach())
        return (w * per).sum() / w.sum(), per

    def probe(self):
        if not self.on:
            return {}
        t, out = self.tally, {}
        if self._acc is not None:
            out = {k: round(float(v) / self._acc[1], 5) for k, v in zip(("flagged", "weight", "scale"), self._acc[0])}
            self._acc = None
        sample = t.n_link[:-1:64]
        out.update(link_fill=round(float(torch.count_nonzero(sample)) / sample.numel(), 5),
                   units_M=round(float(t.n_unit.sum()) / 1e6, 3), counted_M=round(float(t.n_piece.sum()) / 1e6, 3))
        return out


# ---------------------------------------------------------------- GATE 0: counting only, no model
class LabelledFacts(facts.FactSource):
    """The facts windows with a label per piece (0 other, 1 value, 2 name, 3 the "(Filed under ...)" note) and, for
    value pieces, which sighting of that fact this is (counted as the documents are dealt into windows)."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.times = np.zeros((len(self.f.names), 4), dtype=np.int64)

    def _deal(self):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
        f, texts, marks, owners = self.f, [], [], []
        for i, attrs in f.documents(self.rng):   # the texts FactSource._deal makes, with character spans
            text, spans = "", []
            for j, a in enumerate(attrs):
                part, name, v = f.sentence(i, a, self.rng, later=j > 0), f.names[i][1] if j else f.full(i), str(f.value[a][i])
                at = len(text) + 1
                spans += [(at + part.index(name), len(name), 2, -1), (at + part.index(v), len(v), 1, facts.ATTRS.index(a))]
                text += " " + part
            note = f" (Filed under {self.rng.choice(f.rare)}, {self.rng.choice(f.rare)}.)"
            spans.append((len(text), len(note), 3, -1))
            texts.append(text + note + "\n\n")
            marks.append(spans)
            owners.append(i)
        self.docs = []
        for i, spans, e in zip(owners, marks, tok.encode_batch(texts)):
            last = np.array([b - 1 for _, b in e.offsets])   # a piece belongs to the span holding its last letter
            kind, attr = np.zeros(len(last), np.int64), np.full(len(last), -1)
            for s, n, kd, a in spans:
                inside = (last >= s) & (last < s + n)
                kind[inside], attr[inside] = kd, a
            self.docs.append((i, np.asarray(e.ids, np.int64), kind, attr))
        self.cursor, self.passes = 0, self.passes + 1

    def next(self, count):
        """-> windows, piece labels, sighting number of value pieces (else 0), the person's wording group."""
        out = np.zeros((4, count, self.ctx + 1), dtype=np.int64)
        for r in range(count):
            parts, fill = [], 0
            while fill < self.ctx + 1:
                if self.cursor == len(self.docs):
                    self._deal()
                i, ids, kind, attr = self.docs[self.cursor]
                self.cursor += 1
                parts.append((ids, kind, np.where(attr >= 0, self.times[i, attr.clip(0)] + 1, 0), np.full(len(ids), self.f.group[i])))
                self.times[i, np.unique(attr[attr >= 0])] += 1
                fill += len(ids)
            for q in range(4):
                out[q, r] = np.concatenate([p[q] for p in parts])[: self.ctx + 1]
        return [torch.from_numpy(o) for o in out]


def gate0(pieces=300_000_000, ctx=512, batch=64, share=0.1, seed=0, last=10_000_000, **over):
    torch.manual_seed(seed)
    t0 = time.time()
    tally = Tally(**over)
    src = LabelledFacts("bpe4096", ctx, seed=seed)
    data = np.memmap(ROOT / "data" / "pieces" / "bpe4096" / "train.bin", dtype=np.uint16, mode="r")
    c10 = base.arch.Cfg(**{**base.arch.CONFIGS["10m"], "vocab": 4096, "engram": (1,)})
    engram = base.arch.Engram(c10, seed=1)   # the recipe's Engram addresses (premise check)
    rng = np.random.default_rng(seed)
    steps = pieces // (batch * ctx)
    piece_hits, slot_hits = torch.zeros(4096, dtype=torch.long), torch.zeros(8 * c10.engram_slots, dtype=torch.long)
    real = torch.zeros(3)                    # last `last` pieces: real-text positions, flagged, in a re-read passage
    by_sight = torch.zeros(4, 2)             # value pieces by sighting 1, 2-4, 5-30, 31+: count, flagged
    by_kind = torch.zeros(4)                 # flags in fact windows: other, value, name, filler link
    by_group = torch.zeros(3, 3)             # value pieces at sighting 2+, by wording group: count, flagged, top-128
    print(f"tables built in {time.time() - t0:.0f} s; streaming {steps} batches of {batch} x {ctx}", flush=True)
    for step in range(steps):
        at = rng.integers(0, len(data) - ctx - 1, batch)
        w = torch.from_numpy(data[at[:, None] + np.arange(ctx + 1)].astype(np.int64))
        kind, sight, group = torch.zeros_like(w), torch.zeros_like(w), torch.zeros_like(w)
        rows = np.flatnonzero(rng.random(batch) < share)
        if len(rows):
            w[rows], kind[rows], sight[rows], group[rows] = src.next(len(rows))
        x, y = w[:, :-1], w[:, 1:]
        L = tally.links(x, y)
        common = tally.common()[y]
        side = tally.side_bonus(L)
        flag = side.amax(0)[:, 1:] > 0
        tally.write(L, y, torch.full(y.shape, 9.0))
        piece_hits += torch.bincount(y.flatten(), minlength=4096)
        slot_hits += torch.bincount(engram.rows(x).flatten(), minlength=len(slot_hits))
        fact = torch.zeros(batch, dtype=torch.bool)
        fact[rows] = True
        fact = fact[:, None].expand_as(y)
        if (steps - step) * batch * ctx <= last:
            real += torch.stack(((~fact).sum(), (flag & ~fact).sum(), (L["again"][:, 1:] & L["ok"][:, 1:] & ~fact).sum()))
        tk, ts = kind[:, 1:], sight[:, 1:]
        filler = ((side > 0) & (torch.stack([kind.gather(1, a) for a in L["at"]]) == 3)).any(0)[:, 1:]   # a filler anchor counted
        cat = torch.where(filler | (tk == 3), 3, tk)
        by_kind += torch.bincount(cat[flag & fact], minlength=4)[:4]
        val = (tk == 1) & fact
        band = torch.bucketize(ts.contiguous(), torch.tensor([1, 4, 30]))   # sighting 1 | 2-4 | 5-30 | 31+
        for g in range(4):
            sel = val & (band == g)
            by_sight[g] += torch.stack((sel.sum(), (sel & flag).sum()))
        for g in range(3):
            sel = val & (ts >= 2) & (group[:, 1:] == g)
            by_group[g] += torch.stack((sel.sum(), (sel & flag).sum(), (sel & common).sum()))
        if (step + 1) % 500 == 0:
            print(f"  {step + 1}/{steps} batches, {time.time() - t0:.0f} s", flush=True)
    g = torch.Generator().manual_seed(seed + 7)   # never-written keys: random units and words
    u, vv = torch.randint(0, P31, (1 << 20,), generator=g), torch.randint(0, P31, (1 << 20,), generator=g)
    cm = tally.n_link[tally.link_slots(u, vv)]
    false_seen = float((torch.minimum(cm[0], cm[1]) >= 1).float().mean())
    rate = lambda hits: float(hits[hits < steps].sum() / hits.sum())   # share of look-ups on rows hit < once per batch
    later = by_sight[1:].sum(0)
    door = tally.door[:-1:64].contiguous().numpy()
    r = {"pieces": steps * batch * ctx, "over": over, "seconds": round(time.time() - t0),
         "a_real_flagged": round(float(real[1] / real[0]), 5),
         "b_value_later_flagged": round(float(later[1] / later[0].clamp(min=1)), 4),
         "b_value_or_name_share_of_flags": round(float(by_kind[1:3].sum() / by_kind.sum().clamp(min=1)), 4),
         "b_filler_share_of_flags": round(float(by_kind[3] / by_kind.sum().clamp(min=1)), 4),
         "c_false_seen": round(false_seen, 5),
         "value_flagged_by_sighting": {k: round(float(v[1] / v[0].clamp(min=1)), 4) for k, v in zip(("1", "2-4", "5-30", "31+"), by_sight)},
         "fact_flags_other_value_name_filler": by_kind.long().tolist(),
         "value_later_by_group": {k: {"flagged": round(float(v[1] / v[0].clamp(min=1)), 4), "top128": round(float(v[2] / v[0].clamp(min=1)), 4)}
                                  for k, v in zip(("name-first", "value-first", "both"), by_group)},
         "real_in_reread_passages": round(float(real[2] / real[0]), 4),
         "premise_piece_rows_rare": round(rate(piece_hits), 5), "premise_engram_slots_rare": round(rate(slot_hits), 5),
         "link_fill": round(float(torch.count_nonzero(tally.n_link[:-1])) / (2 * tally.S), 4),
         "door_fill": round(float(np.unpackbits(door.view(np.uint8)).sum()) / (63 * len(door)), 4)}
    r["pass"] = {"a": 0.003 <= r["a_real_flagged"] <= 0.06,
                 "b": r["b_value_later_flagged"] >= 0.5 and r["b_value_or_name_share_of_flags"] >= 0.5 and r["b_filler_share_of_flags"] <= 0.2,
                 "c": r["c_false_seen"] <= 0.01}
    r["verdict"] = "PASS" if all(r["pass"].values()) else "FAIL"
    log = HERE.parent / "logs" / "rare_boost_gate0.jsonl"
    log.parent.mkdir(exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({**r, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    for key, v in r.items():
        print(f"{key}: {v}")
    return r


# ---------------------------------------------------------------- CPU checks
def _reference(tally, batches, pers, start):
    """The equations with dicts, sets and Python loops, written from the spec (slow; toy sizes only)."""
    k, W, theta, power, cap = tally.k, tally.W, tally.theta, tally.power, tally.cap
    N, C, G, Fp, out = {}, {}, set(), start.clone(), []
    for (x, y), per in zip(batches, pers):
        w = torch.cat((x, y[:, -1:]), 1)
        s = segment(w, tally.space, tally.wordy, tally.upper, tally.mult)
        T, K = w.shape[1], min(GRAM, w.shape[1])
        ws, h, n_, end, us = w.tolist(), s["hash"].tolist(), s["n"].tolist(), s["end"].tolist(), s["us"].tolist()
        rare = [[end[r][q] and bool(tally.rare[h[r][q] % BUCKETS]) for q in range(T)] for r in range(len(ws))]
        common, total = set(Fp.topk(tally.top).indices.tolist()), max(int(Fp.sum()), 1)
        gram = lambda r, q: tuple(ws[r][min(max(q - K // 2 + 1, 0), T - K):][:K])
        whole = lambda q: T <= GRAM or K // 2 - 1 <= q <= T - 1 - K // 2
        b, writes = torch.zeros(x.shape, dtype=torch.float64), []
        for r in range(len(ws)):
            for q in range(1, T):
                if n_[r][q] == 0 or not any(end[r][q:]):
                    continue
                e, s0 = next(i for i in range(q, T) if end[r][i]), us[r][q]
                last = ws[r][max(s0, e - UNIT + 1): e + 1]
                if all(p in common for p in last) or not whole(e):
                    continue
                again = gram(r, e) in G
                anchors = [a for a in range(max(s0 - W, 0), s0) if rare[r][a]][-1:] + [a for a in range(e + 1, min(e + W + 1, T)) if rare[r][a]][:1]
                for a in anchors:
                    u, c = h[r][a], C.get((h[r][a], h[r][e]), 0) - again
                    if c >= 1 and c >= theta * 2 * W * N.get(u % BUCKETS, 0) * min(int(Fp[p]) for p in last) / total:
                        b[r, q - 1] = max(b[r, q - 1], c ** -power)
                if q == e and not again and sum(float(per[r, i - 1]) for i in range(max(s0, 1), e + 1)) > -math.log(0.5):
                    writes += list(dict.fromkeys((h[r][a], h[r][e]) for a in anchors))   # one write per distinct link
        s_ = min(1.0, cap * b.numel() / max(k * float(b.sum()), 1e-9))
        out.append(1 + k * s_ * b)
        for r in range(len(ws)):
            for q in range(T):
                if rare[r][q] and whole(q) and gram(r, q) not in G:
                    N[h[r][q] % BUCKETS] = N.get(h[r][q] % BUCKETS, 0) + 1
        for key in writes:
            C[key] = C.get(key, 0) + 1
        Fp += torch.bincount(y.flatten(), minlength=len(Fp))
        G |= {gram(r, q) for r in range(len(ws)) for q in range(T)}
    return out


if __name__ == "__main__":
    import copy
    import inspect
    import warnings
    warnings.filterwarnings("ignore", "CUDA is not available")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=-1"
    if sys.argv[1:2] == ["gate0"]:
        gate0(int(float(sys.argv[2])) if len(sys.argv) > 2 else 300_000_000, **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}))
        sys.exit(0)
    failed = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
        if not ok:
            failed.append(name)

    recipe = dict(vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=128)
    enc = facts.tokenizer("bpe4096")
    val = np.memmap(ROOT / "data" / "pieces" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    val_counts = torch.bincount(torch.from_numpy(val[: 1 << 21].astype(np.int64)), minlength=4096)   # realistic f, top-128

    def make(seed=0, cls=None, **kw):
        torch.manual_seed(seed)
        return base.make(cls or Model, "1m", device="cpu", **recipe, **kw)

    def step(m, opts, x, y):
        loss, per = m.loss(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        return loss, per

    t0 = time.time()
    clash = set(inspect.signature(Model.__init__).parameters) & set(base.arch.Cfg.__dataclass_fields__)
    check("no Model argument shares a name with arch.Cfg", not clash, f"{clash}")
    src = facts.FactSource("bpe4096", 128, seed=0, shown=300, unseen=50)
    few = facts.FactSource("bpe4096", 128, seed=0, shown=12, unseen=2)   # few people: their facts recur in new passages
    fw = torch.from_numpy(src.next(8))
    x, y = fw[:, :-1], fw[:, 1:]

    # 1. on=False and a fresh tally: base.optimizers' updates exactly / up to rounding; nothing new is saved
    mb, mo, mt = make(cls=base.Model), make(on=False), make(link_log2=20)
    check("same saved state as the base model (the tally saves nothing)",
          list(mb.state_dict()) == list(mo.state_dict()) == list(mt.state_dict())
          and all(torch.equal(a, b) for a, b in zip(mb.state_dict().values(), mt.state_dict().values())))
    ob, oo = base.optimizers(mb, "muon", 2e-3), base.optimizers(mo, "muon", 2e-3)
    same = all(step(mb, ob, x, y)[0].item() == step(mo, oo, x, y)[0].item() for _ in range(3))
    check("on=False: 3 steps of base.optimizers give bitwise the base model's weights", same
          and all(torch.equal(a, b) for a, b in zip(mb.parameters(), mo.parameters())))
    mb = make(cls=base.Model)
    lb, _ = mb.loss(x, y)
    lt, _ = mt.loss(x, y)   # first batch: empty tables, every w = 1
    lb.backward(), lt.backward()
    gerr = max((a.grad - b.grad).abs().max().item() for a, b in zip(mb.parameters(), mt.parameters()))
    check("on, empty tables: loss and gradients equal the base model's", abs(lb.item() - lt.item()) < 1e-6 and gerr < 1e-6,
          f"loss {lb.item():.6f} vs {lt.item():.6f}, gradient {gerr:.1e}")
    del mb, mo, mt, ob, oo

    # 2. the design's toy case: one fact in five new passages; weight 1, then 1 + k, then fading as c^-1/2
    lead = [" It was the end of a long day, and it was time for all of us to go back home now. We had to walk for an hour.",
            " We had a very good time at the park on the first day of the year, and then we left. It was very cold out there.",
            " There was not much to do in the house that week, so we went out to see a few friends. They were all very glad.",
            " She said that she would like to come with us, but she had to work all day and night. So we went on our own.",
            " He told me that he had been there many times before, and that he would go there again. I did not know why he said it."]
    fact_text = " Some people say Galka Morlin was born in Kaloton."   # " Kaloton" is " K", "al", "ot", "on"
    trail = [" Then we all went back to the house, and we had a good long talk about it.",   # the passage (16 pieces after
             " After that we did not see him again for a very long time, and we were sad.",   # the word) fits the window
             " This is what they told us when we came to the town for the first time last year.",   # and differs each time
             " We were not sure if it was true, but we did not want to ask them about it then.",
             " That was all we could find out, so we went home and had something to eat."]
    sent = [torch.tensor([enc([a + fact_text + z])[0]]) for a, z in zip(lead, trail)]
    at_k = [len(enc([a + " Some people say Galka Morlin was born in"])[0]) - 1 for a in lead]   # target index of " K"
    lead_n = [len(enc([a])[0]) for a in lead]
    m = make(link_log2=20, cap=1e9)
    m.tally.n_piece += val_counts
    big = lambda t: torch.full(t.shape, 9.0)   # the model gave every target well under 0.5
    ws = [m.weights(s[:, :-1], s[:, 1:], big(s[:, 1:]))[0] for s in sent]
    want = [1.0] + [1 + 4 / math.sqrt(c) for c in (1, 2, 3, 4)]
    kal = [w_[k: k + 4] for w_, k in zip(ws, at_k)]   # every piece of the word, top-128 ones ("al", "on") too
    check("whole word: all 4 pieces of ' Kaloton' weigh 1 at the first sighting, then 5, 3.83, 3.31, 3.0",
          all(abs(float(v) - t) < 1e-5 for k_, t in zip(kal, want) for v in k_), f"{[[round(float(v), 3) for v in k_] for k_ in kal]}")
    plain = [w_[[k - 3, k - 1, k + 4]] for w_, k in zip(ws, at_k)]   # " was", " in", ".": a word of top-128 pieces, and not a word
    check("a word made only of top-128 pieces, or not a word, gets weight 1, also after repeats", all(bool((p == 1).all()) for p in plain))
    far = [w_[15: n - 12] for w_, n in zip(ws, lead_n)]   # targets well over 16 pieces before the name's end: no rare unit near
    check("targets with no rare unit within 16 pieces of their word get weight 1", all(bool((f_ == 1).all()) and len(f_) > 0 for f_ in far))
    late = m.weights(sent[-1][:, :-1], sent[-1][:, 1:], big(sent[-1][:, 1:]))[0][at_k[-1]: at_k[-1] + 4]   # re-read after 4 other passages
    m = make(link_log2=20, cap=1e9)
    m.tally.n_piece += val_counts
    once = [m.weights(s[:, :-1], s[:, 1:], big(s[:, 1:]))[0][k: k + 4] for s, k in ((sent[0], at_k[0]), (sent[0], at_k[0]), (sent[1], at_k[1]))]
    check("a re-read is no new sighting: the passage again weighs 1, a new one 5; a re-read after 4 other passages 3",
          bool((once[1] == 1).all()) and all(abs(float(v) - t) < 1e-5 for vs, t in ((once[2], 5.0), (late, 3.0)) for v in vs),
          f"again {once[1].tolist()}, new {[round(float(v), 3) for v in once[2]]}, late re-read {[round(float(v), 3) for v in late]}")
    m = make(link_log2=20)   # the cap: bonus mass above 25% of positions is scaled down to 25%
    m.tally.n_piece += val_counts
    m.weights(sent[0][:, :-1], sent[0][:, 1:], big(sent[0][:, 1:]))
    w2 = m.weights(sent[1][:, :-1], sent[1][:, 1:], big(sent[1][:, 1:]))
    check("cap: the boost adds exactly 25% of the positions when it would add more", abs(float((w2 - 1).sum()) - 0.25 * w2.numel()) < 1e-4,
          f"added {float((w2 - 1).sum()):.3f} of {w2.numel()} positions")
    m = make(link_log2=20)
    m.tally.n_piece += val_counts
    m.weights(sent[0][:, :-1], sent[0][:, 1:], torch.zeros(sent[0][:, 1:].shape))   # the model got every target right: nothing written
    check("links the model got right are not written", bool((m.weights(sent[1][:, :-1], sent[1][:, 1:], big(sent[1][:, 1:])) == 1).all()))

    # 3. against the equations written out by hand: 4 batches with re-reads, recurring people, random right/wrong, the cap binding
    m = make(link_log2=24)
    m.tally.n_piece += val_counts
    text = torch.from_numpy(val[: 4 * 129].astype(np.int64)).view(4, 129)
    fb = [torch.from_numpy(few.next(6)) for _ in range(3)]
    batches = [torch.cat((fb[s], text[s: s + 2])) if s < 3 else torch.cat((fb[0][:4], fb[2][:4])) for s in range(4)]   # the last: re-reads
    batches = [(b[:, :-1], b[:, 1:]) for b in batches]
    g = torch.Generator().manual_seed(3)
    pers = [torch.rand(bx.shape, generator=g) * 2 for bx, _ in batches]
    start = m.tally.n_piece.clone()
    got = [m.weights(bx, by, p) for (bx, by), p in zip(batches, pers)]
    ref = _reference(m.tally, batches, pers, start)
    err = max((a.double() - b).abs().max().item() for a, b in zip(got, ref))
    check("weights equal the hand-written equations over 4 batches", err < 1e-5 and float((ref[-2] > 1).float().mean()) > 0.02,
          f"max difference {err:.1e}; boosted share per batch {[round(float((r > 1).float().mean()), 3) for r in ref]}")
    # 3b. the chance rule switches a bonus off; weights read later pieces only up to a bounded horizon; the model none
    t, (bx, by) = m.tally, batches[1]
    L = t.links(bx, by)
    side = t.side_bonus(L)
    j, r, q = torch.nonzero(side > 0)[0].tolist()
    u = L["unit"][j, r, q]
    keep, c = t.n_unit[u].clone(), int(t.n_link[L["slots"][:, j, r, q]].min()) - int(L["again"][r, q])
    need = math.ceil(c / (t.theta * 2 * t.W * float(L["low"][r, q] / t.n_piece.sum()))) + 1   # c < theta x chance
    t.n_unit[u] = need
    off_chance = float(t.side_bonus(L)[j, r, q]) == 0
    t.n_unit[u] = keep
    gen, late, T = torch.Generator().manual_seed(4), 0.0, bx.shape[1] + 1
    full = torch.cat((bx, by[:, -1:]), 1)
    K = min(GRAM, T)
    horizon = torch.maximum(L["e"] + t.W + 1, (L["e"] - (K // 2 - 1)).clamp(0, T - K) + K - 1)   # the last piece a weight reads
    mm = make()
    causal = 0.0
    for p0 in torch.randint(2, T, (12,), generator=gen).tolist():
        x2 = full.clone()
        x2[:, p0] = torch.randint(0, 4096, (len(x2),), generator=gen)
        L2 = t.links(x2[:, :-1], x2[:, 1:])
        late = max(late, ((t.side_bonus(L) - t.side_bonus(L2)).abs().amax(0) * (horizon < p0)).max().item())
        with torch.no_grad():
            causal = max(causal, (mm.features(full[:, :-1]) - mm.features(x2[:, :-1]))[:, :p0].abs().max().item())
    check("the chance rule switches a bonus off; no weight reads past its horizon; no model input reads a later piece",
          off_chance and late == 0 and causal == 0, f"n {need} for c {c}; changes before a changed piece: weights {late}, features {causal}")

    # 4. shuffle: the same weights on other positions, the same writes
    a, b = make(link_log2=20), make(link_log2=20, mode="shuffle")
    for mm in (a, b):
        mm.tally.n_piece += val_counts
    for bx, by in batches[:2]:
        wa, wb = a.weights(bx, by, big(bx)), b.weights(bx, by, big(bx))
    check("shuffle: same weights, other positions, same tables", torch.equal(wa.flatten().sort().values, wb.flatten().sort().values)
          and not torch.equal(wa, wb) and all(torch.equal(getattr(a.tally, n), getattr(b.tally, n)) for n in ("n_link", "n_unit", "door")))
    del a, b

    # 5. scoring writes nothing and is the plain mean
    m = make(link_log2=20)
    m.weights(*batches[0], big(batches[0][0]))
    keep = [t.clone() for t in (m.tally.n_unit, m.tally.n_link, m.tally.n_piece, m.tally.door)]
    m.eval()
    with torch.no_grad():
        le, per = m.loss(*batches[1])
        m.token_logprobs(batches[1][0], torch.ones_like(batches[1][0], dtype=torch.bool))
    m.train()
    check("held-out loss is the plain mean and writes nothing", le.item() == per.mean().item()
          and all(torch.equal(k0, k1) for k0, k1 in zip(keep, (m.tally.n_unit, m.tally.n_link, m.tally.n_piece, m.tally.door))))
    twin = copy.deepcopy(m)
    lt, per = m.loss(*batches[1])
    pt = base.Model.loss(twin, *batches[1])[1]
    wt = twin.weights(*batches[1], pt.detach())
    check("loss() trains on sum(w l) / sum(w)", abs(lt.item() - ((wt * pt).sum() / wt.sum()).item()) < 1e-6 and float(wt.max()) > 1)
    del twin

    # 6. saturating one-byte counts: no wrap-around, duplicates summed, the dump never spills
    tb = torch.zeros(17, dtype=torch.uint8)
    tb[3] = 250
    saturating_add(tb, torch.tensor([1] * 300 + [3] * 10 + [5, 5, 7]), torch.tensor([True] * 312 + [False]))
    check("saturating counts", tb[:16].tolist() == [0, 255, 0, 255, 0, 2] + [0] * 10, f"{tb.tolist()}")

    # 7. training steps on new passages: the loss falls, no NaN, the bonus switches on at second sightings
    m = make(link_log2=20)
    opts = base.optimizers(m, "muon", 2e-3)
    plain = []
    for i in range(8):
        fx = torch.from_numpy(few.next(8))
        loss, per = step(m, opts, fx[:, :-1], fx[:, 1:])
        plain.append(per.mean().item())
        assert math.isfinite(loss.item())
        if i == 1:
            p1 = m.probe()
    p = m.probe()
    check("8 steps lower the loss, finite, bonus on from the second batch", plain[-1] < plain[0] - 0.1 and p1["flagged"] > 0
          and all(math.isfinite(v) for v in p.values()), f"{plain[0]:.3f} -> {plain[-1]:.3f}; probe {p}")
    del m, opts

    # 8. full size: memory and time of the tally at 64 x 512 (the 10m memory protocol), on the CPU
    torch.manual_seed(0)
    big10 = base.make(Model, "10m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=512)
    tb = sum(b.numel() * b.element_size() for b in big10.tally.buffers())
    check("tally memory about 0.79 GB (512 MB link counts, 260 MB passages, 16 MB unit counts, 4 MB rare table)", 0.75 < tb / 2**30 < 0.85, f"{tb / 2**30:.3f} GB")
    data = np.memmap(ROOT / "data" / "pieces" / "bpe4096" / "train.bin", dtype=np.uint16, mode="r")
    w = torch.from_numpy(data[: 64 * 513].astype(np.int64)).view(64, 513)
    big10.weights(w[:, :-1], w[:, 1:], torch.full((64, 512), 9.0))
    t1 = time.time()
    big10.weights(w[:, :-1], w[:, 1:], torch.full((64, 512), 9.0))
    tt = time.time() - t1
    t1 = time.time()
    lb, _ = base.Model.loss(big10, w[:, :-1], w[:, 1:])
    lb.backward()
    tm = time.time() - t1
    check("tally time small next to the model's forward and backward (CPU)", tt < 0.05 * tm, f"tally {tt * 1e3:.0f} ms, model {tm:.1f} s ({tt / tm:.2%})")
    print(f"INFO {time.time() - t0:.0f} s in all; {sum(p.numel() for p in big10.parameters()) / 1e6:.2f}M parameters at 10m (unchanged)")
    print("ALL PASS" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)
