"""I13 Any-Side Ledger (merges I13 Gist Ledger, I10 Echo Links, I19 Write-Once Links, I21 Witness Ledger).

A counted notebook beside the model (research/nls/invent/shortlist.md, section I13). Not trained by gradients:
lines are written by counting in before_step(), under no_grad, only for important words whose first piece the
model gave under 0.5. A line's address is an unordered pair of important whole words, so wording order, small
words, capitals and how a word was cut into pieces do not change it. Every sighting is filed from the other two
sides too, so a fact is reachable from either end. Read once, in front of the last block, behind a learned trust
gate, with an explicit 'nothing on file' vector.

Args (config "args"):
  rows_log2=26   rows per notebook copy (2 copies, 8 bytes a row: 2 x 2^26 rows = 1 GiB)
  addr="set"     "set": the word-set address (k0) and the spelling address (kc).
                 "ngram": the ordinary address, the last 3 and last 6 pieces in order (arm N, n-gram hints)
  sides="any"    "any": also file each sighting from the other two sides. "forward": forward filing only (arm L0)
  chunk=32       mean length in pieces of the text chunks that decide which copy a text writes and reads
  report=True    at the last progress mark, log an on/off report (facts, flips, trust gate on answers, real-text
                 positions with a line, repetition in sampled text) in the run's probes

Deviation from the spec, for a reason: the spec's 'fold = document hash mod 2' needs a document id, but the
harness gives only random crops of the text with no document marks. Here a copy is chosen per content-defined
chunk: a position's fold is a bit of the hash of the 3 pieces at the last 'anchor' (a 3-piece hash that is 0 mod
`chunk`) at or before it. The same text gives the same folds in every crop, so a chunk never reads a line it
wrote, from any crop. Positions before the first anchor of a window neither read (no hint, no miss signal) nor
write during training. Evaluation reads both copies and adds them.

CPU checks: CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/ledger.py
Harness: use {"mech": "ledger_i13"} (ledger_i13.py loads this file by path; the name "ledger" finds the older
research/ledger.py first). Stage 0 counting gate: ledger_gate.py.
"""
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import base  # noqa: E402

ROOT = HERE.parents[2]
MASK = (1 << 52) - 1   # hashes are 52-bit, so sums of a few hundred of them never overflow int64
OFF = 64               # byte offsets inside an item that get their own random numbers (longer items share the last)

# A closed list of function words (the checker's fix: not 'the 2,000 commonest words', which drops 'born').
FUNCTION = set("""
a an the this that these those such
i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its itself
we us our ours ourselves they them their theirs themselves one ones oneself
who whom whose which what whatever whoever whomever whichever whatsoever
anyone anything anybody everyone everything everybody someone something somebody nobody nothing none noone
am is are was were be been being have has had having do does did doing done
will would shall should can could may might must ought need dare
not no nor never neither either cannot
and or but if then else so yet because although though while whilst whereas unless until till since as than
whether lest nor
of in on at by for with about against between into through during before after above below to from up down
out off over under again further once upon onto within without among amongst toward towards across along
around behind beside besides beyond near via per like unlike despite throughout inside outside beneath past
amid unto underneath thru
here there when where why how all any both each every few more most other another some such only own same
too very just also even still ever often always sometimes perhaps maybe really quite rather almost already
much many several less least lot lots enough else instead otherwise anyway however therefore thus hence
indeed moreover furthermore meanwhile nevertheless nonetheless
now then soon later yes yeah oh ah ok okay well please let lets
s t d ll re ve m o y don didn doesn isn wasn aren weren hasn haven hadn couldn wouldn shouldn won mustn needn
ain shan im ive id youre youve youll youd hes shes its weve were theyre theyve theyll dont didnt doesnt isnt
wasnt arent werent cant couldnt wouldnt shouldnt wont hasnt havent hadnt thats theres whats lets
thee thou thy thine ye unto hath doth shalt wilt art
""".split())
NEGATION = {"not", "no", "never", "nor", "cannot", "t", "dont", "didnt", "doesnt", "isnt", "wasnt", "cant", "wont"}


def byte_decoder():
    """GPT-2's byte-level alphabet, reversed: one printable character per byte."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def sh(a, k=1, fill=0):
    """a shifted right by k along time: position t sees a[t - k] (fill at the front)."""
    k = min(k, a.shape[1])
    if k == 0:
        return a
    return torch.cat((a.new_full((a.shape[0], k), fill), a[:, :a.shape[1] - k]), 1)


def shl(a, fill=0):
    """position t sees a[t + 1] (fill at the end). Only used where the whole window is known (writes) or the
    result is used only for positions strictly before the current word (see parse)."""
    return torch.cat((a[:, 1:], a.new_full((a.shape[0], 1), fill)), 1)


def at(a, pos):
    return a.gather(1, pos.clamp(0, a.shape[1] - 1))


# ---------------------------------------------------------------------------------------------- the notebook
def address(key, rows):
    bits = rows.bit_length() - 1
    tag = (key >> bits) & 0xFFFF
    return key & (rows - 1), torch.where(tag == 0, torch.ones_like(tag), tag)


def unpack(w):   # one row = 16-bit tag | piece 12 | count 8 | piece 12 | count 8
    return (w >> 40) & 0xFFFF, (w >> 28) & 0xFFF, (w >> 20) & 0xFF, (w >> 8) & 0xFFF, w & 0xFF


def pack(tag, p1, c1, p2, c2):
    return (tag << 40) | (p1 << 28) | (c1 << 20) | (p2 << 8) | c2


def table_read(table, key, ok, fold=None):
    """(pieces, counts), (..., S): S = 2 slots of one copy (fold given: training reads the other copy) or 4 slots
    of both copies (fold None: evaluation). Counts are 0 where the tag does not match or the address is invalid."""
    row, tag = address(key, table.shape[1])
    rows = [table[fold.clamp(0, 1), row]] if fold is not None else [table[0][row], table[1][row]]
    ps, cs = [], []
    for w in rows:
        t, p1, c1, p2, c2 = unpack(w)
        hit = ok & (t == tag)
        ps += [p1, p2]
        cs += [torch.where(hit, c1, 0), torch.where(hit, c2, 0)]
    return torch.stack(ps, -1), torch.stack(cs, -1)


ROUNDS = 3   # distinct (address, piece) writes applied per row per step; one sighting files the same pair forward and back


def table_write(table, fold, key, piece):
    """Apply write events (fold, key, piece) in one step. Duplicates are merged with torch.unique and applied as
    if one after another. Distinct (address, piece) writes to one row are applied one after another, most
    frequent first, up to ROUNDS per row per step; the rest are dropped and counted. (One winner per row, the
    spec's simplification, dropped 17% of all writes: a sighting files {q1, q2} -> c forward and {q1, q2} -> the
    item before them from the other side, so the two always meet in one row in one step.)
    Rule per write: tag matches and the piece has a slot: count += 1. Tag matches, no slot: take an empty slot,
    otherwise lower the weaker slot by 1. Row empty: claim it. Row owned by another address: lower its weaker
    non-zero slot by 1, and claim the row with count 1 if it is then empty. Counts stop at 255.
    Returns (events applied, events dropped) as tensors."""
    if key.numel() == 0:
        z = torch.zeros((), dtype=torch.long, device=table.device)
        return z, z
    rows = table.shape[1]
    row, tag = address(key, rows)
    combo = ((fold * rows + row) << 28) | (tag << 12) | piece
    u, n = torch.unique(combo, return_counts=True)
    r = u >> 28
    order = torch.argsort(r * (1 << 20) + ((1 << 20) - 1 - n.clamp(max=(1 << 20) - 1)), stable=True)
    u, n, r = u[order], n[order], r[order]
    first = torch.ones_like(r, dtype=torch.bool)
    first[1:] = r[1:] != r[:-1]
    at_ = torch.arange(len(r), device=r.device)
    rank = at_ - torch.where(first, at_, 0).cummax(0).values      # place within its row's group
    for k in range(ROUNDS):
        i = torch.nonzero(rank == k).squeeze(1)   # one sync per round
        _apply(table.view(-1), u[i], n[i], r[i])
    return torch.where(rank < ROUNDS, n, 0).sum(), torch.where(rank >= ROUNDS, n, 0).sum()


def _apply(flat, u, n, r):
    """One write per row (rows r distinct): n merged events of (tag, piece) packed in u."""
    tag, p = (u >> 12) & 0xFFFF, u & 0xFFF
    t, p1, c1, p2, c2 = unpack(flat[r])
    tot = c1 + c2
    empty = tot == 0
    same = (t == tag) & ~empty
    other = ~same & ~empty
    m1 = same & (c1 > 0) & (p1 == p)
    m2 = same & ~m1 & (c2 > 0) & (p2 == p)
    nomatch = same & ~m1 & ~m2
    e1 = nomatch & (c1 == 0)
    e2 = nomatch & ~e1 & (c2 == 0)
    full = nomatch & ~e1 & ~e2
    weak2 = c2 <= c1                                 # the weaker slot (ties: slot 2)
    cw = torch.where(weak2, c2, c1)
    take = n > cw                                    # same tag, both slots used: lowered to 0, then taken
    newc = torch.where(take, n - cw, cw - n)
    nt, np1, nc1, np2, nc2 = t.clone(), p1.clone(), c1.clone(), p2.clone(), c2.clone()
    nc1 = torch.where(m1, c1 + n, nc1)
    nc2 = torch.where(m2, c2 + n, nc2)
    np1, nc1 = torch.where(e1, p, np1), torch.where(e1, n, nc1)
    np2, nc2 = torch.where(e2, p, np2), torch.where(e2, n, nc2)
    f2, f1 = full & weak2, full & ~weak2
    np2, nc2 = torch.where(f2 & take, p, np2), torch.where(f2, newc, nc2)
    np1, nc1 = torch.where(f1 & take, p, np1), torch.where(f1, newc, nc1)
    # another address owns the row: deplete weaker non-zero slot first; claim when it empties
    claim = other & (n >= tot)
    dep = other & ~claim
    w2 = (c2 > 0) & ((c1 == 0) | (c2 <= c1))
    cwk, cst = torch.where(w2, c2, c1), torch.where(w2, c1, c2)
    d1 = torch.minimum(n, cwk)
    cwk, cst = cwk - d1, cst - (n - d1)
    nc2 = torch.where(dep & w2, cwk, torch.where(dep & ~w2, cst, nc2))
    nc1 = torch.where(dep & w2, cst, torch.where(dep & ~w2, cwk, nc1))
    fresh = empty | claim
    nt = torch.where(fresh, tag, nt)
    np1, nc1 = torch.where(fresh, p, np1), torch.where(empty, n, torch.where(claim, n - tot + 1, nc1))
    np2, nc2 = torch.where(fresh, 0, np2), torch.where(fresh, 0, nc2)
    flat[r] = pack(nt, np1, nc1.clamp(max=255), np2, nc2.clamp(max=255))


def summarize(p, c, emb=None):
    """Per position: n (total count), purity (top piece's count / n), the top piece, and, with the piece table
    emb, v = sum over slots of count * emb[piece] / (n + 1)."""
    c = c.long()
    n = c.sum(-1)
    same = (c.unsqueeze(-2) * (p.unsqueeze(-1) == p.unsqueeze(-2))).sum(-1)
    top = same.max(-1)
    purity = top.values.float() / n.clamp(min=1)
    top_piece = p.gather(-1, top.indices.unsqueeze(-1)).squeeze(-1)
    v = None
    if emb is not None:
        w = c.float() / (n + 1).unsqueeze(-1)
        v = sum(w[..., s, None] * emb[p[..., s]] for s in range(p.shape[-1]))
    return n, purity, top_piece, v


def filled(table):
    """Share of rows holding a line, counted in slices (no big temporaries on the card)."""
    used = 0
    for part in table.view(-1).split(1 << 22):
        used += int(((((part >> 20) & 0xFF) + (part & 0xFF)) > 0).sum())
    return used / table.numel()


# ---------------------------------------------------------------------------------------------- whole words
class Words(nn.Module):
    """Static facts about the 4,096 pieces, and the addresses of every position (all from pieces up to t)."""
    def __init__(self, tok="bpe4096", chunk=32, seed=1234):
        super().__init__()
        vocab = json.loads((ROOT / "data" / "pieces" / tok / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
        dec = byte_decoder()
        V = len(vocab)
        pieces = [b""] * V
        for s, i in vocab.items():
            pieces[i] = bytes(dec[ch] for ch in s)
        g = np.random.default_rng(seed)
        R = g.integers(0, 1 << 52, (256, OFF + 64), dtype=np.int64)
        isw, lsp, cap, negp = (np.zeros(V, bool) for _ in range(4))
        bls, blf = np.zeros(V, np.int64), np.zeros(V, np.int64)
        Zs, Zf = np.zeros((V, OFF), np.int64), np.zeros((V, OFF), np.int64)
        offs = np.arange(OFF)[:, None]

        def zob(b):   # sum of R[byte, offset + j] for each starting offset
            a = np.frombuffer(b, np.uint8)
            return (R[a[None, :], np.minimum(offs + np.arange(len(a)), R.shape[1] - 1)].sum(1)) & MASK

        for i, b in enumerate(pieces):
            lead = b[:1] == b" "
            core = b[1:] if lead else b
            try:
                text = core.decode("utf-8")
            except UnicodeDecodeError:
                text = ""
            negp[i] = text in ("'t", "’t", "n't")
            if not text or not all(ch.isalnum() for ch in text):
                continue
            isw[i], lsp[i], cap[i] = True, lead, text[0].isupper()
            low = core.lower()   # ASCII only, byte level
            full = b" " + low if lead else low
            bls[i], blf[i] = len(low), len(full)
            Zs[i], Zf[i] = zob(low), zob(full)
        word_hash = lambda w: int(sum(int(R[c, j]) for j, c in enumerate(w.encode())) & MASK)
        t = lambda a: torch.from_numpy(np.asarray(a))
        for name, a in dict(isw=isw, lsp=lsp, cap=cap, negp=negp, bls=bls, blf=blf, Zs=Zs, Zf=Zf).items():
            self.register_buffer(name, t(a), persistent=False)
        self.register_buffer("func_h", torch.tensor(sorted({word_hash(w) for w in FUNCTION})), persistent=False)
        self.register_buffer("neg_h", torch.tensor(sorted({word_hash(w) for w in NEGATION})), persistent=False)
        self.register_buffer("mixt", t(g.integers(0, 1 << 52, (2, 4, 8192), dtype=np.int64)), persistent=False)
        self.register_buffer("ng", t(g.integers(0, 1 << 52, (6, V), dtype=np.int64)), persistent=False)
        self.register_buffer("anc", t(g.integers(0, 1 << 52, (3, V), dtype=np.int64)), persistent=False)
        self.negc = int(g.integers(1, 1 << 52))
        self.chunk, self.vocab, self.word_hash = chunk, V, word_hash

    def mix(self, h, which=0):
        """Tabulation hash of a 52-bit item hash (non-linear, so the sum of two is a fair set address)."""
        T = self.mixt[which]
        return T[0][h & 8191] ^ T[1][(h >> 13) & 8191] ^ T[2][(h >> 26) & 8191] ^ T[3][(h >> 39) & 8191]

    def parse(self, win):
        """Everything about a window (b, L) of pieces. All read-side results at t use pieces <= t only."""
        B, L = win.shape
        ar = torch.arange(L, device=win.device).expand(B, L)
        none = torch.full_like(win, -1)
        isw, ls, cap = self.isw[win], self.lsp[win], self.cap[win]
        start = isw & (ls | ~sh(isw, fill=False))                      # a word begins here
        ws = torch.where(start, ar, none).cummax(1).values              # its first piece
        bl = torch.where(isw, self.bls[win], 0)
        cex = bl.cumsum(1) - bl
        z = torch.where(isw, self.Zs[win, (cex - at(cex, ws)).clamp(0, OFF - 1)], 0)
        dex = z.cumsum(1) - z
        wh = (dex + z - at(dex, ws)) & MASK                              # the word so far (lower case, any cut)
        func = isw & torch.isin(wh, self.func_h)
        imp = isw & ~func                                                # an important word so far
        # a word ends at e when piece e+1 does not continue it: only read for e < the current word's start
        wend = isw & ~shl(isw & ~start, False)
        imp_end = wend & ~func
        negm = (wend & torch.isin(wh, self.neg_h)) | self.negp[win]
        # a run of capitalised important words is one item ("Kalo Ravedor"): a capitalised word right after one
        J = start & ls & cap & sh(imp_end & at(cap, ws), fill=False)
        RS = start & ~J
        rs = torch.where(RS, ar, none).cummax(1).values                 # the item's first piece
        blr = torch.where(J, self.blf[win], bl)
        crex = blr.cumsum(1) - blr
        offr = (crex - at(crex, rs)).clamp(0, OFF - 1)
        zr = torch.where(isw, torch.where(J, self.Zf[win, offr], self.Zs[win, offr]), 0)
        drex = zr.cumsum(1) - zr
        rh = (drex + zr - at(drex, rs)) & MASK                           # the item so far
        lie = sh(torch.where(imp_end, ar, none).cummax(1).values, fill=-1)   # last important word end before t
        nc = negm.long().cumsum(1)

        def LIE(pos):
            return torch.where(pos >= 0, at(lie, pos), -1)

        def item(pos):   # the item ending (so far) at pos, with the negation mark
            r = at(rs, pos)
            before = LIE(r)
            k = torch.where(r >= 1, at(nc, r - 1), 0) - torch.where(before >= 0, at(nc, before), 0)
            h = at(rh, pos)
            return torch.where(k > 0, h ^ self.negc, h)

        # k0: the two most recent important items as of t (the word being spelled counts)
        A = torch.where(imp, ar, LIE(torch.where(isw, ws, ar)))
        Bq = torch.where(A >= 0, LIE(at(rs, A)), -1)
        ok0 = (A >= 0) & (Bq >= 0)
        k0 = (self.mix(item(A)) + self.mix(item(Bq))) & MASK
        # kc: the two important items before the current item, XOR the current item's bytes so far
        p1 = torch.where(isw, LIE(rs), -1)
        p2 = torch.where(p1 >= 0, LIE(at(rs, p1)), -1)
        okc = isw & (p1 >= 0) & (p2 >= 0)
        kc = ((self.mix(item(p1)) + self.mix(item(p2))) & MASK) ^ self.mix(rh, 1)
        # which copy: a bit of the hash at the last chunk anchor at or before t
        h3 = (self.anc[0][win] + sh(self.anc[1][win]) + sh(self.anc[2][win], 2)) & MASK
        anchor = (ar >= 2) & ((h3 >> 20) % self.chunk == 0)
        la = torch.where(anchor, ar, none).cummax(1).values
        fold = torch.where(la >= 0, at(h3 & 1, la), -1)
        # ordinary addresses: the last 3 and last 6 pieces, in order
        g3 = (self.ng[0][win] + sh(self.ng[1][win]) + sh(self.ng[2][win], 2)) & MASK
        g6 = (g3 + sh(self.ng[3][win], 3) + sh(self.ng[4][win], 4) + sh(self.ng[5][win], 5)) & MASK
        return SimpleNamespace(win=win, ar=ar, isw=isw, start=start, wend=wend, imp_end=imp_end, J=J, RS=RS, rs=rs,
                               rh=rh, fold=fold, k0=k0, ok0=ok0, kc=kc, okc=okc, g3=g3, ok3=ar >= 2, g6=g6,
                               ok6=ar >= 5, LIE=LIE, item=item)

    @staticmethod
    def keys(d, addr):
        return ((d.k0, d.ok0), (d.kc, d.okc)) if addr == "set" else ((d.g3, d.ok3), (d.g6, d.ok6))

    @staticmethod
    def spans(d):
        """Important items of a window whose pieces are all known: (inQ: the piece belongs to one, E: the item's
        last piece, IE: an item ends here, nxt)."""
        ar, L = d.ar, d.win.shape[1]
        big = torch.full_like(ar, L)

        def nxt(mask):   # first position >= t where mask holds (L if none)
            return torch.where(mask, ar, big).flip(1).cummin(1).values.flip(1)

        nimp = at(d.imp_end, shl(nxt(d.wend), L))                         # the next word ends important
        IE = d.imp_end & ~(shl(d.J, False) & nimp)                        # an item ends here
        E = nxt(IE)
        inQ = d.isw & (E < L) & (at(d.rs, E) == d.rs)                    # this piece belongs to an important item
        return inQ, E, IE, nxt

    def events(self, d, fail, addr="set", sides="any"):
        """Write events of a training window whose pieces are all known: (fold, key, piece, target position,
        origin position), positions flattened as row * L + t. fail[b, t]: the model gave the piece at t + 1 less
        than 0.5 (all True = every line admitted)."""
        win, ar, rs = d.win, d.ar, d.rs
        B, L = win.shape
        inQ, E, IE, nxt = self.spans(d)
        failc = (rs >= 1) & at(fail, rs - 1)                              # the model missed the item's first piece
        out = []   # (mask over target positions, key, fold, origin = the position whose chunk decides the copy)
        prev_fold = sh(d.fold, fill=-1)
        first, later = inQ & (ar == rs) & failc, inQ & (ar > rs) & failc
        (ka, oka), (kb, okb) = self.keys(d, addr)
        if addr == "set":   # first piece under k0 before it; later pieces under kc
            out += [(first & sh(oka, fill=False), sh(ka), prev_fold, ar - 1),
                    (later & sh(okb, fill=False), sh(kb), prev_fold, ar - 1)]
        else:               # every piece under both ordinary addresses before it
            out += [((first | later) & sh(ok, fill=False), sh(k), prev_fold, ar - 1) for k, ok in ((ka, oka), (kb, okb))]
        if sides == "any":  # this item Q as q1 of the next item c1, and as q2 of the item after that, c2
            nie = shl(nxt(IE), L)                                         # first item end after t
            e1 = torch.where(E < L, at(nie, E), L)
            e2 = torch.where(e1 < L, at(nie, e1), L)
            prev = d.LIE(rs)
            pre = torch.where(ar > rs, self.mix(sh(d.rh), 1), 0)         # Q's bytes before this piece
            m_e1, m_e2 = self.mix(d.item(e1)), self.mix(d.item(e2))
            f1, f2 = at(d.fold, e1), at(d.fold, e2)
            key2 = ((self.mix(d.item(prev)) + m_e1) & MASK) ^ pre       # first piece of q1 under {q2, c}
            key1 = ((m_e1 + m_e2) & MASK) ^ pre                          # first piece of q2 under {q1, c}
            out += [(inQ & (e1 < L) & at(failc, e1) & (prev >= 0), key2, f1, e1),
                    (inQ & (e2 < L) & at(failc, e2), key1, f2, e2)]
        row = torch.arange(B, device=win.device)[:, None] * L
        cat = lambda pick: torch.cat([pick(o)[o[0] & (o[2] >= 0)] for o in out])
        return cat(lambda o: o[2]), cat(lambda o: o[1]), cat(lambda o: win), cat(lambda o: ar + row), cat(lambda o: o[3] + row)


# ---------------------------------------------------------------------------------------------- the model
class Model(base.Model):
    compile_ok = True   # the notebook is read eagerly in loss(); the compiled features() gets the result as input

    def __init__(self, c, rows_log2=26, addr="set", sides="any", chunk=32, report=True, tok="bpe4096"):
        super().__init__(c)
        assert c.vocab <= 4096, "pieces are stored in 12 bits: the ledger is for the 4,096-piece setups"
        assert not (c.hourglass or c.gate or c.skips or c.untied), "plain stack, tied piece table only"
        assert addr in ("set", "ngram") and sides in ("any", "forward")
        self.args = dict(rows_log2=rows_log2, addr=addr, sides=sides, chunk=chunk, report=report, tok=tok)
        self.addr, self.sides, self.report, self.tok = addr, sides, report, tok
        self.words = Words(tok, chunk)
        self.register_buffer("ledger", torch.zeros(2, 1 << rows_log2, dtype=torch.long))
        w = c.width   # the trust gate; zero at the start, so the model starts as the plain model
        self.ledger_u, self.ledger_a = nn.Parameter(torch.zeros(w)), nn.Parameter(torch.zeros(4))
        self.ledger_b, self.ledger_g = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))
        self.ledger_none = nn.Parameter(torch.zeros(w))
        self.use = True            # False: read an empty notebook (the on/off report's 'off')
        self._stash = self._last = None
        self._step, self._total, self._gate = 0, 0, None
        self._written = self._dropped = self._steps = 0
        self.report_args = {}      # final_report() arguments (the CPU checks make it small)

    @torch.no_grad()
    def read(self, idx, train=None, d=None):
        """(v, features, miss) for every position. Training reads the other copy only (unknown fold: nothing);
        evaluation reads both copies and adds them. d: a parse of idx plus later pieces (causal, so the same)."""
        train = self.training if train is None else train
        d = self.words.parse(idx) if d is None else d
        t = idx.shape[1]
        fold = d.fold[:, :t]
        emb = self.tokens.weight.detach().float()
        ns, ps, vs = [], [], []
        for k, ok in Words.keys(d, self.addr):
            k, ok = k[:, :t], ok[:, :t]
            if train:
                p, c = table_read(self.ledger, k, ok & (fold >= 0), 1 - fold)
            else:
                p, c = table_read(self.ledger, k, ok)
            n, purity, _, v = summarize(p, c, emb)
            ns.append(n)
            ps.append(purity)
            vs.append(v)
        f = torch.stack((ns[0].float().log1p(), ns[1].float().log1p(), ps[0], ps[1]), -1)
        miss = (ns[0] == 0) & (ns[1] == 0)
        if train:
            miss &= fold >= 0
        return vs[0] + vs[1], f, miss.float()

    def features(self, idx, side=None, record=False):
        """arch.GPT.features (plain stack), plus the ledger's hint in front of the last block."""
        if side is None:
            side = self.read(idx)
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
                    v, f, miss = side
                    if not self.use:   # ledger off = an empty notebook: no hint, 'nothing on file' everywhere, as trained
                        v, f, miss = torch.zeros_like(v), torch.zeros_like(f), torch.ones_like(miss)
                    s = torch.sigmoid(F.rms_norm(x.float(), (x.shape[-1],)) @ self.ledger_u + f @ self.ledger_a + self.ledger_b)
                    if record:
                        self._gate = s.detach().float()
                    x = x + self.ledger_g * s.unsqueeze(-1) * v + miss.unsqueeze(-1) * self.ledger_none
                x = block(x, cos, sin)
            return self.norm(x).to(torch.bfloat16)

    def feats(self, idx, side=None):
        if self.training and self.compiled_features is not None:
            return self.compiled_features(idx, side)
        return self.features(idx, side)

    def loss(self, idx, y):
        # training: one parse of the window and its last target serves the read now and the writes later
        d = self.words.parse(torch.cat((idx, y[:, -1:]), 1)) if self.training else None
        side = self.read(idx, d=d)
        h = self.feats(idx, side)
        per = F.cross_entropy(self.head(h).float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        if self.training:   # written in the next before_step, after this step's optimiser step
            self._stash = (d, per.detach() > math.log(2))
            self._last = idx
        return per.mean(), per

    @torch.no_grad()
    def before_step(self, idx, step, share):
        if share > 0:
            self._total = round(step / share)
        self._step = step
        if self._stash is None:
            return
        d, missed = self._stash
        self._stash = None
        fail = torch.cat((missed, missed.new_zeros(missed.shape[0], 1)), 1)
        f, k, p, *_ = self.words.events(d, fail, self.addr, self.sides)
        n, dropped = table_write(self.ledger, f, k, p)
        self._written, self._dropped, self._steps = self._written + n, self._dropped + dropped, self._steps + 1

    @torch.no_grad()
    def probe(self):
        written = float(self._written)
        out = {"ledger filled": round(filled(self.ledger), 4),
               "writes per step": round(written / max(1, self._steps)),
               "dropped share": round(float(self._dropped) / max(1.0, written + float(self._dropped)), 4),
               "gain g": round(float(self.ledger_g), 4), "nothing-on-file norm": round(float(self.ledger_none.norm()), 4)}
        if self._last is not None:   # the trust gate on the last training batch
            side = self.read(self._last, train=True)
            self.features(self._last, side, record=True)
            hit = (side[1][..., 0] > 0) | (side[1][..., 1] > 0)
            out["share with a line"] = round(float(hit.float().mean()), 4)
            out["gate where a line"] = round(float(self._gate[hit].mean()) if hit.any() else 0.0, 4)
            out["gate where none"] = round(float(self._gate[~hit].mean()) if (~hit).any() else 0.0, 4)
        if self.report and self._total and self._step + 1 >= self._total:
            out["report"] = self.final_report(**self.report_args)
        return out

    # ------------------------------------------------------------------------------------------ on/off report
    @torch.no_grad()
    def final_report(self, per_cell=150, windows=32, samples=200, prompt=32, new=96, limit=None):
        """The kill test's extra numbers, ledger on and off, from the trained model: made-up facts (accuracy by
        sightings, right-to-wrong flips, confident answers, the trust gate on answer pieces), real held-out text
        (share of positions with a line and their loss), and repeated 4-grams in sampled continuations."""
        import facts
        was, dev = self.training, self.ledger.device
        self.eval()
        t0 = time.time()
        fs = facts.FactSource.__new__(facts.FactSource)
        fs.f, fs.encode = facts.Facts(6000, 1000), facts.tokenizer(self.tok)
        items = fs.items(per_cell=per_cell)
        if limit:   # CPU checks: an even spread of the items
            items = items[:: max(1, len(items) // limit)]
        res = {}
        for on in (True, False):
            self.use = on
            res[on] = self._score(fs, items, dev)
        self.use = True
        lv = np.array([fs.f.level[i] for _, i, *_ in items])
        kind = np.array([k for k, *_ in items])
        out = {}
        for on, tag in ((True, "on"), (False, "off")):
            hit, share = res[on][0], res[on][1]
            for name, sel in (("forward 1-4", (kind == "forward") & (lv >= 1) & (lv <= 4)),
                              ("forward 16+", (kind == "forward") & (lv >= 16)),
                              ("reverse 1-4", (kind == "reverse") & (lv <= 4)), ("reverse 16+", (kind == "reverse") & (lv >= 16)),
                              ("familiar 1-4", (kind == "familiar") & (lv >= 1) & (lv <= 4)),
                              ("familiar reverse 1-4", (kind == "familiar_reverse") & (lv <= 4))):
                out[f"{name} {tag}"] = round(float(hit[sel].mean()), 4) if sel.any() else None
            out[f"confident (>0.5) never-seen {tag}"] = round(float((share[lv == 0] > 0.5).mean()), 4)
            out[f"confident (>0.5) wrong seen {tag}"] = round(float(((share > 0.5) & (hit == 0))[lv > 0].mean()), 4)
        on, off = res[True][0], res[False][0]
        out["right off -> wrong on (share of right off)"] = round(float(((off == 1) & (on == 0)).sum() / max(1, (off == 1).sum())), 4)
        out["wrong off -> right on (share of wrong off)"] = round(float(((off == 0) & (on == 1)).sum() / max(1, (off == 0).sum())), 4)
        g, gl = res[True][2], res[True][3]
        out["gate on answer pieces"] = round(float(np.mean(g)), 4) if len(g) else None
        out["gate on answer pieces with a line"] = round(float(np.mean(gl)), 4) if len(gl) else None
        # the sigmoid starts at 0.5, so the kill line's 'trust gate' is the hint's real multiplier g x sigmoid
        gain = float(self.ledger_g)
        out["gain x gate on answer pieces"] = round(gain * float(np.mean(g)), 4) if len(g) else None
        out["gain x gate on answer pieces with a line"] = round(gain * float(np.mean(gl)), 4) if len(gl) else None
        # real held-out text
        val = np.memmap(ROOT / "data" / "pieces" / self.tok / "val.bin", dtype=np.uint16, mode="r")
        ctx = min(self.c.context, 512)
        at_ = np.random.default_rng(7).integers(0, len(val) - ctx - 1, windows)
        w = torch.from_numpy(val[at_[:, None] + np.arange(ctx + 1)].astype(np.int64)).to(dev)
        x, y = w[:, :-1], w[:, 1:]
        side = self.read(x)
        hit = (side[1][..., 0] > 0) | (side[1][..., 1] > 0)
        for on, tag in ((True, "on"), (False, "off")):
            self.use = on
            per = torch.cat([F.cross_entropy(self.head(self.features(x[i:i + 8], tuple(s[i:i + 8] for s in side))).float().flatten(0, 1),
                                             y[i:i + 8].flatten(), reduction="none") for i in range(0, windows, 8)]).view_as(y)
            out[f"text loss {tag}"] = round(float(per.mean()), 4)
            out[f"text loss where a line {tag}"] = round(float(per[hit].mean()), 4) if hit.any() else None
        out["text share with a line"] = round(float(hit.float().mean()), 4)
        # repetition in free generation
        at_ = np.random.default_rng(11).integers(0, len(val) - prompt, samples)
        start = torch.from_numpy(val[at_[:, None] + np.arange(prompt)].astype(np.int64)).to(dev)
        for on, tag in ((True, "on"), (False, "off")):
            self.use = on
            gen = torch.Generator(device=dev).manual_seed(0)
            seq = start
            for _ in range(new):
                logits = self.head(self.features(seq[:, -ctx:])[:, -1]).float()
                seq = torch.cat((seq, torch.multinomial(F.softmax(logits, -1), 1, generator=gen)), 1)
            cont = seq[:, prompt:].cpu().numpy()
            rep = [1 - len({tuple(r[i:i + 4]) for i in range(len(r) - 3)}) / (len(r) - 3) for r in cont]
            out[f"repeated 4-grams {tag}"] = round(float(np.mean(rep)), 4)
        self.use = True
        out["report seconds"] = round(time.time() - t0, 1)
        self.train(was)
        return out

    def _score(self, fs, items, dev, batch=512):
        """facts.FactSource.evaluate's scoring, per item: (hit, top share, gate on answer pieces, gate there with a line)."""
        seqs, spans, right = [], [], []
        for _, _, _, prompt, _, cands in items:
            p = fs.encode([" " + prompt])[0]
            for j, cs in enumerate(fs.encode([" " + prompt + " " + c for c in cands])):
                seqs.append(cs)
                spans.append(len(p))
                right.append(j == 0)
        scores = np.zeros(len(seqs))
        gates, gates_line = [], []
        order = np.argsort([len(s) for s in seqs])
        for a in range(0, len(order), batch):
            pick = order[a:a + batch]
            width = max(len(seqs[k]) for k in pick)
            x = torch.zeros(len(pick), width, dtype=torch.long)
            want = torch.zeros(len(pick), width, dtype=torch.bool)
            for r, k in enumerate(pick):
                x[r, :len(seqs[k])] = torch.tensor(seqs[k])
                want[r, spans[k] - 1:len(seqs[k]) - 1] = True
            x, want = x.to(dev), want.to(dev)
            inp, wm = x[:, :-1], want[:, :-1]
            side = self.read(inp)
            h = self.features(inp, side, record=self.use)
            lp = F.log_softmax(self.head(h[wm]).float(), -1)
            got = lp.gather(1, x[:, 1:][wm][:, None]).squeeze(1)
            sums = torch.zeros(len(pick), device=dev).index_add_(0, wm.nonzero()[:, 0], got)
            scores[pick] = sums.float().cpu().numpy()
            if self.use:
                ans = wm & torch.tensor([right[k] for k in pick], device=dev)[:, None]
                line = ans & ((side[1][..., 0] > 0) | (side[1][..., 1] > 0))
                gates += self._gate[ans].tolist()
                gates_line += self._gate[line].tolist()
        hit, share, k = [], [], 0
        for *_, cands in items:
            s = scores[k:k + len(cands)]
            k += len(cands)
            hit.append(float(np.argmax(s) == 0))
            share.append(float(np.exp(s.max() - np.logaddexp.reduce(s))))
        return np.array(hit), np.array(share), gates, gates_line


# ---------------------------------------------------------------------------------------------- CPU checks
def _reference_write(state, fold, key, piece, rows):
    """The write rule one event at a time, in plain Python (for checking table_write)."""
    bits = rows.bit_length() - 1
    r = fold * rows + (key & (rows - 1))
    tag = (key >> bits) & 0xFFFF or 1
    t, p1, c1, p2, c2 = state.get(r, (0, 0, 0, 0, 0))
    if c1 + c2 == 0:
        t, p1, c1, p2, c2 = tag, piece, 1, 0, 0
    elif t == tag:
        if c1 > 0 and p1 == piece:
            c1 = min(255, c1 + 1)
        elif c2 > 0 and p2 == piece:
            c2 = min(255, c2 + 1)
        elif c1 == 0:
            p1, c1 = piece, 1
        elif c2 == 0:
            p2, c2 = piece, 1
        elif c2 <= c1:
            c2 -= 1
        else:
            c1 -= 1
    else:
        if c2 > 0 and (c1 == 0 or c2 <= c1):
            c2 -= 1
        else:
            c1 -= 1
        if c1 + c2 == 0:
            t, p1, c1, p2, c2 = tag, piece, 1, 0, 0
    state[r] = (t, p1, c1, p2, c2)


def _checks():
    import tokenizers
    torch.manual_seed(0)
    ok = True

    def report(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + extra if extra else ''}")

    tok = tokenizers.Tokenizer.from_file(str(ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    enc = lambda s: tok.encode(s).ids
    vocab = tok.get_vocab()
    words = Words()
    T = lambda ids: torch.tensor([ids])

    # 1. whole-word identity: cut, case and order do not change the address; negation does
    a = enc(" Ravedor")
    b = [vocab["ĠR"]] + [vocab[ch] for ch in "avedor"]
    da, db = words.parse(T(a)), words.parse(T(b))
    report("a word cut two ways has one identity", a != b and int(da.rh[0, -1]) == int(db.rh[0, -1]), f"{len(a)} vs {len(b)} pieces")
    d1, d2 = words.parse(T(enc(" born Sanetton"))), words.parse(T(enc(" Born sanetton")))
    report("capital letters do not change an item", int(d1.k0[0, -1]) == int(d2.k0[0, -1]))
    d1, d2 = words.parse(T(enc(" the baker of Sanetton"))), words.parse(T(enc(" Sanetton, a baker")))
    report("word order and small words do not change k0", bool(d1.ok0[0, -1]) and int(d1.k0[0, -1]) == int(d2.k0[0, -1]))
    d1, d2 = words.parse(T(enc(" Kalo was born"))), words.parse(T(enc(" Kalo was not born")))
    report("negation marks the item", int(d1.k0[0, -1]) != int(d2.k0[0, -1]))
    d1 = words.parse(T(enc(" Kalo Ravedor wrote")))
    d2 = words.parse(T(enc(" Ravedor wrote")))
    report("a capitalised run is one item", int(d1.k0[0, -1]) != int(d2.k0[0, -1]) and not bool(words.parse(T(enc(" Kalo Ravedor"))).ok0[0, -1]))

    # 2. the spec's check: one fact from 'A rel B', read from every side, and the spelling of a multi-piece word
    rows = 1 << 16
    table = torch.zeros(2, rows, dtype=torch.long)
    fact = enc(" Kalo Ravedor wrote The Silent Lantern.")
    d = words.parse(T(fact))
    d.fold = torch.zeros_like(d.fold)   # one copy, so the read below is plain
    f, k, p, *_ = words.events(d, torch.ones(1, len(fact), dtype=torch.bool))
    table_write(table, f, k, p)

    def top(prompt):
        dd = words.parse(T(prompt))
        pp, cc = table_read(table, dd.k0[:, -1:], dd.ok0[:, -1:])
        n, _, tp, _ = summarize(pp, cc)
        return int(tp[0, 0]) if int(n[0, 0]) else None

    first = lambda s: enc(s)[0]
    report("read keyed on {A, rel} gives B's first piece", top(enc(" Ravedor? Yes: Kalo Ravedor wrote")) == first(" Silent"))
    report("read keyed on {B, rel} gives A's first piece", top(enc(" So who wrote The Silent Lantern")) == first(" Kalo"))
    report("read keyed on {A, B} gives rel's first piece", top(enc(" Silent Lantern? Kalo Ravedor")) == first(" wrote"))
    pr = enc(" who wrote The Silent Lantern? Kal")
    dd = words.parse(T(pr))
    pp, cc = table_read(table, dd.kc[:, -1:], dd.okc[:, -1:])
    n, _, tp, _ = summarize(pp, cc)
    want = enc(" Kalo Ravedor")
    report("the spelling address continues a multi-piece name", int(n[0, 0]) > 0 and int(tp[0, 0]) == want[2], f"{tok.decode(pr)!r} -> {tok.decode([int(tp[0, 0])])!r}")

    # 3. the write rule: merged writes equal plain one-at-a-time writes (most frequent first within a row, at most
    #    ROUNDS distinct writes per row per step); the rest dropped and counted
    from collections import Counter
    g = torch.Generator().manual_seed(1)
    rows = 64
    table = torch.zeros(2, rows, dtype=torch.long)
    state = {}
    good, saw_drop, saw_multi = True, False, False
    for step in range(300):
        m = int(torch.randint(1, 40, (1,), generator=g))
        rset = torch.randint(0, 2 * rows, (m,), generator=g)      # rows may repeat: several writes meet in a row
        fold, row = rset // rows, rset % rows
        tag = torch.randint(1, 4, (m,), generator=g)              # few tags and pieces: many collisions
        piece = torch.randint(0, 5, (m,), generator=g)
        reps = torch.randint(1, 6, (m,), generator=g)
        key = (tag << 6) | row
        fold, key, piece = (a.repeat_interleave(reps) for a in (fold, key, piece))
        perm = torch.randperm(len(key), generator=g)
        n, dropped = table_write(table, fold[perm], key[perm], piece[perm])
        groups = {}
        for (fo, ke, pi), c in Counter(zip(fold.tolist(), key.tolist(), piece.tolist())).items():
            groups.setdefault(fo * rows + (ke & (rows - 1)), []).append((-c, ke >> 6, pi, fo, ke))
        want_drop = 0
        for writes in groups.values():
            writes.sort()
            saw_multi |= len(writes) > 1
            for negc, _, pi, fo, ke in writes[:ROUNDS]:
                for _ in range(-negc):
                    _reference_write(state, fo, ke, pi, rows)
            want_drop += sum(-w[0] for w in writes[ROUNDS:])
        saw_drop |= want_drop > 0
        norm = lambda v: (v[0] if v[2] + v[4] else 0, v[1] if v[2] else 0, v[2], v[3] if v[4] else 0, v[4])
        got = [norm(unpack(w)) for w in table.view(-1).tolist()]
        want_ = [norm(state.get(i, (0,) * 5)) for i in range(2 * rows)]
        good &= int(dropped) == want_drop and int(n) == len(key) - want_drop and got == want_
    report("merged writes equal writes one at a time (300 random steps, several writes per row)", good and saw_multi and saw_drop)
    table = torch.zeros(2, 8, dtype=torch.long)   # 3x (A, 1), then B and C erode A's row; D is beyond ROUNDS
    n, dropped = table_write(table, torch.zeros(6, dtype=torch.long), torch.tensor([8, 8, 8, 16, 24, 32]), torch.tensor([1, 1, 1, 2, 3, 4]))
    t_, p1, c1, *_ = unpack(table[0, 0])
    report("several writes per row are applied in turn, the rest dropped and counted",
           int(n) == 5 and int(dropped) == 1 and int(t_) == 1 and int(p1) == 1 and int(c1) == 1)

    # 4. causality: nothing at t depends on pieces after t (addresses, folds, reads, the whole model)
    val = np.memmap(ROOT / "data" / "pieces" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    win = torch.from_numpy(val[np.arange(16)[:, None] * 9973 + np.arange(257)].astype(np.int64))
    m = base.make(Model, "1m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=256, rows_log2=16)
    m.train()
    for _ in range(3):   # fill the notebook from other text, every line admitted
        other = torch.from_numpy(val[np.random.default_rng(_).integers(0, len(val) - 300, 32)[:, None] + np.arange(257)].astype(np.int64))
        dd = m.words.parse(other)
        f, k, p, *_ = m.words.events(dd, torch.ones_like(other, dtype=torch.bool))
        table_write(m.ledger, f, k, p)
    with torch.no_grad():   # a live gate: it depends on the state and on the count features
        m.ledger_g.fill_(1.0)
        m.ledger_none.normal_()
        m.ledger_u.normal_()
        m.ledger_a.normal_()
        m.ledger_b.fill_(0.3)
    good, fields = True, ("k0", "ok0", "kc", "okc", "fold", "g3", "g6", "rs", "rh")
    for cut in (5, 40, 128, 200, 250):
        w2 = win.clone()
        w2[:, cut + 1:] = torch.randint(0, 4096, (16, 256 - cut))
        d1, d2 = m.words.parse(win), m.words.parse(w2)
        for fld in fields:
            good &= torch.equal(getattr(d1, fld)[:, :cut + 1], getattr(d2, fld)[:, :cut + 1])
        for train in (True, False):
            s1, s2 = m.read(win, train), m.read(w2, train)
            good &= all(torch.equal(a[:, :cut + 1], b[:, :cut + 1]) for a, b in zip(s1, s2))
        m.eval()
        h1, h2 = m.features(win[:, :-1]), m.features(w2[:, :-1])
        m.train()
        good &= torch.allclose(h1[:, :cut + 1].float(), h2[:, :cut + 1].float(), atol=1e-5)
        _, q1 = m.loss(win[:, :-1], win[:, 1:])   # training path: shared parse incl. the last target, other-copy read
        _, q2 = m.loss(w2[:, :-1], w2[:, 1:])
        good &= torch.allclose(q1[:, :cut], q2[:, :cut], atol=1e-5)   # per[j] scores piece j + 1 <= cut
    m._stash = None
    report("causality: changing later pieces changes nothing earlier (eval features, training loss)", good)
    same = all(torch.equal(a, b) for train in (True, False)
               for a, b in zip(m.read(win[:, :-1], train), m.read(win[:, :-1], train, d=m.words.parse(win))))
    report("the training read from the window's shared parse equals a read of the window alone", same)

    # 5. no self-leak: a chunk never reads a line it wrote (training reads), and scoring never writes
    good, seen_elsewhere = _self_leak_check(m, win)
    report("no self-leak: no chunk's training read finds a line that chunk wrote", good,
           f"(lines from other chunks were found {seen_elsewhere} times, so the check can see hits)")
    before = m.ledger.clone()
    m.eval()
    m.loss(win[:, :-1], win[:, 1:])
    m.before_step(win[:, :-1], 1, 0.5)
    m.train()
    report("scoring writes nothing (held-out text never enters the notebook)", torch.equal(before, m.ledger))
    good, cross = _cross_crop_check(m)
    report("no self-leak across crops: a later crop of the same text never reads its own chunk's lines", good,
           f"(lines from other chunks of the same text were read {cross} times: the known cost of per-chunk copies)")
    m.eval()
    x, y = win[:, :-1], win[:, 1:]
    _, per = m.loss(x, y)
    lp = m.token_logprobs(x, torch.ones_like(x, dtype=torch.bool))
    nll = -lp.gather(1, y.reshape(-1, 1)).squeeze(1)
    report("scoring: eval loss equals -token_logprobs, and they are proper log-probabilities",
           torch.allclose(nll, per.flatten(), atol=1e-4) and torch.allclose(lp.exp().sum(-1), torch.ones(len(lp)), atol=1e-3))
    m.use = False   # 'off' must be the model reading an empty notebook (what it was trained to see with no line)
    h_off = m.features(x)
    m.use = True
    full = m.ledger.clone()
    m.ledger.zero_()
    h_empty = m.features(x)
    m.ledger.copy_(full)
    report("ledger off = an empty notebook (no hint, 'nothing on file' everywhere)", torch.equal(h_off, h_empty)
           and not torch.equal(h_off, m.features(x)))
    m.train()
    loss_, _ = m.loss(x, y)
    loss_.backward()
    nog = [n for n, q in m.named_parameters() if q.grad is None or not torch.isfinite(q.grad).all()]
    m.zero_grad(set_to_none=True)
    m._stash = None
    report("every parameter gets a finite gradient", not nog, ", ".join(nog))

    # 6. off equals base: with the trust gate's gain and the miss vector at zero, the plain model's numbers
    cfg = dict(vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,), context=256)
    torch.manual_seed(3)
    plain = base.make(base.Model, "1m", device="cpu", **cfg)
    torch.manual_seed(3)
    led = base.make(Model, "1m", device="cpu", rows_log2=16, **cfg)
    same_params = all(torch.equal(p, dict(led.named_parameters())[n]) for n, p in plain.named_parameters())
    led.ledger.copy_(m.ledger)   # a full notebook, so the hint is not zero
    plain.eval(), led.eval()
    x = win[:, :-1]
    h0, h1 = plain.features(x), led.features(x)
    led.train(), plain.train()
    l0, _ = plain.loss(x, win[:, 1:])
    l1, _ = led.loss(x, win[:, 1:])
    report("off equals base (gain 0, miss vector 0): same start, same features, same loss",
           same_params and torch.equal(h0, h1) and torch.equal(l0, l1), f"loss {l0.item():.5f} vs {l1.item():.5f}")

    # 7. training: a few steps lower the loss, lines get written, the probe and the on/off report run
    torch.manual_seed(0)
    m = base.make(Model, "1m", device="cpu", rows_log2=16, **cfg)
    opts = base.optimizers(m, "muon", 2e-3)
    train = np.memmap(ROOT / "data" / "pieces" / "bpe4096" / "train.bin", dtype=np.uint16, mode="r")
    rng = np.random.default_rng(0)
    fixed = torch.from_numpy(train[rng.integers(0, len(train) - 300, 16)[:, None] + np.arange(129)].astype(np.int64))
    losses = []
    steps = 30
    for step in range(steps):
        m.before_step(fixed[:, :-1], step, step / steps)
        loss, _ = m.loss(fixed[:, :-1], fixed[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        losses.append(loss.item())
    m.report_args = dict(per_cell=2, windows=8, samples=8, prompt=16, new=12, limit=400)
    t0 = time.time()
    pr = m.probe()   # the last progress mark: the probe also runs the on/off report
    rep = pr.pop("report", {})
    report("training lowers the loss and writes lines", losses[-1] < losses[0] - 0.2 and pr["writes per step"] > 0 and pr["ledger filled"] > 0,
           f"loss {losses[0]:.3f} -> {losses[-1]:.3f}; probe {json.dumps(pr)}")
    report("the trust gate learns (gain and miss vector moved off zero)", float(m.ledger_g.abs()) > 0 and float(m.ledger_none.norm()) > 0)
    report("the probe runs the on/off report at the last mark", "forward 1-4 on" in rep and "repeated 4-grams off" in rep, f"{time.time() - t0:.0f} s: {json.dumps(rep)[:400]}")

    # 8. the compiled path: dynamo traces features(idx, side) and gives the eager numbers
    try:
        comp = torch.compile(m.features, backend="aot_eager", fullgraph=True)
        side = m.read(fixed[:4, :-1])
        same = torch.allclose(comp(fixed[:4, :-1], side).float(), m.features(fixed[:4, :-1], side).float(), atol=1e-5)
        report("torch.compile (aot_eager, fullgraph) traces features(idx, side) and matches", same)
    except Exception as e:   # noqa: BLE001
        report("torch.compile (aot_eager, fullgraph) traces features(idx, side) and matches", False, repr(e)[:300])

    # 9. N and L0 variants run; memory arithmetic for the 10M model
    for addr, sides in (("ngram", "forward"), ("set", "forward")):
        v = base.make(Model, "1m", device="cpu", rows_log2=12, addr=addr, sides=sides, **cfg)
        v.before_step(fixed[:, :-1], 0, 0.0)
        loss, _ = v.loss(fixed[:, :-1], fixed[:, 1:])
        v.before_step(fixed[:, :-1], 1, 0.5)
        report(f"variant addr={addr} sides={sides} runs and writes", math.isfinite(loss.item()) and int(v._written) > 0)
    b_, t_, w_ = 64, 512, 384   # the plan: 10M at ctx 512, 64 windows, rows_log2=27
    side_gb = (b_ * t_ * (w_ + 5) * 4 + b_ * t_ * 4 * w_ * 4) / 2**30
    print(f"note: 10M at 64 x 512: notebook {2 * 8 * 2**27 / 2**30:.2f} GiB at rows_log2=27; read temporaries about {side_gb:.2f} GiB")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


def _self_leak_check(m, win):
    """For each chunk of a few windows: write only the lines whose origin lies in that chunk (every line admitted)
    into an empty notebook, then read the windows in training mode. No position of that chunk may find a line.
    Returns (passed, number of hits found at other positions)."""
    d = m.words.parse(win)
    B, L = win.shape
    f, k, p, _, origin = m.words.events(d, torch.ones_like(win, dtype=torch.bool))
    h3 = (m.words.anc[0][win] + sh(m.words.anc[1][win]) + sh(m.words.anc[2][win], 2)) & MASK
    anchor = (d.ar >= 2) & ((h3 >> 20) % m.words.chunk == 0)
    la = torch.where(anchor, d.ar, torch.full_like(d.ar, -1)).cummax(1).values   # the chunk = its anchor
    cid = torch.where(la >= 0, la + torch.arange(B)[:, None] * L, -1).view(-1)
    good, elsewhere = True, 0
    for chunk in cid.unique().tolist():
        if chunk < 0 or chunk // L >= 4:
            continue
        own = torch.zeros(2, 1 << 16, dtype=torch.long)
        sel = cid[origin] == chunk
        table_write(own, f[sel], k[sel], p[sel])
        for key, ok in Words.keys(d, "set"):
            _, c = table_read(own, key, ok & (d.fold >= 0), 1 - d.fold)
            hit = (c.sum(-1) > 0).view(-1)
            good &= not bool((hit & (cid == chunk)).any())
            elsewhere += int(hit.sum())
    return good, elsewhere


def _cross_crop_check(m, start=123456, shift=300):
    """Crop A of a text is written (every line admitted), an overlapping crop B of the same text is read in
    training mode. Chunks are content-defined, so for each chunk of A written alone, B's positions in that same
    chunk must find nothing. Returns (passed, hits from the text's other chunks)."""
    train = np.memmap(ROOT / "data" / "pieces" / "bpe4096" / "train.bin", dtype=np.uint16, mode="r")
    S = torch.from_numpy(train[start:start + shift + 513].astype(np.int64))[None]
    A, B = S[:, :513], S[:, shift:shift + 513]
    dA, dB, dS = m.words.parse(A), m.words.parse(B), m.words.parse(S)
    f, k, p, _, origin = m.words.events(dA, torch.ones_like(A, dtype=torch.bool))
    h3 = (m.words.anc[0][S] + sh(m.words.anc[1][S]) + sh(m.words.anc[2][S], 2)) & MASK
    anchor = (dS.ar >= 2) & ((h3 >> 20) % m.words.chunk == 0)
    la = torch.where(anchor, dS.ar, torch.full_like(dS.ar, -1)).cummax(1).values[0]   # a position's chunk, absolute
    of, readers = la[origin], la[shift + torch.arange(513)]
    good, cross = True, 0
    for ch in of.unique().tolist():
        own = torch.zeros(2, 1 << 16, dtype=torch.long)
        sel = of == ch
        table_write(own, f[sel], k[sel], p[sel])
        for key, ok in Words.keys(dB, "set"):
            _, c = table_read(own, key, ok & (dB.fold >= 0), 1 - dB.fold)
            hit = (c.sum(-1) > 0)[0]
            good &= not bool((hit & (readers == ch)).any())
            cross += int((hit & (readers != ch)).sum())
    return good, cross


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", message="CUDA is not available")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(0 if _checks() else 1)
