"""The 50M tests, version 3 (28 Nov, owner: "good and robust ... a model that is good in practical sense"; "I don't
want to shoot arrows in the dark again"). Run on a saved model, no training. evals.py and evals2.py stay as they are.

What is different from evals2.py (its shortcuts are listed in analysis/wf3_summary.md):
  - Every sentence comes from the TEST pool of research/nls/pools.py. pools.check() runs first and refuses to score
    when a test wording comes too close to a training sentence.
  - No answer sets. A fact is right only if the model's own first answer is exactly the value, every piece of it
    (tf(): each piece of the value is the model's top piece at its place). Guessing scores about 0 (a job: 2.5).
  - A prompt is laid out the way the model's own training text lays out a fact (pools.lay; the fact documents of
    before 28 Nov started with a space, the new fact text does not).
  1-2. facts: 8 wordings per kind (2 each of: a statement to finish, a question, a form field, loose typing), asked
     with nothing in front, and after held-out ordinary text in three layouts: as a paragraph of its own (the layout
     the new training text shows: reported), and on the same line after a whole paragraph and after text cut
     anywhere (layouts training never shows: ranked). Reported beside it: the same in a User:/Assistant: layout, the
     training pool's own practice questions, and the other direction (the book is given, the person is asked for).
     With question practice in the training text, only people who had none are asked (pools.half).
  3. made-up answers: the model writes its own answer (decode()) about people it cannot know, and about people it
     knows. Its sureness is the probability of that whole answer. Ranked: how well that sureness tells its right
     answers from its made-up ones. Strangers who share a surname with a known person are counted apart.
  4. a passage in front: two statements about two people, in words training never uses: right, wrong, about other
     people only, and with ordinary text between passage and question. Ranked: right minus "gives the other person's
     value" for people never seen (copying any value in sight scores 0). "Made worse" is counted among the questions
     the model got right without the passage (the owner's rule: a lookup must never make an answer worse).
  5. far-back: three names are planted with three different things, after other text; one is asked for, in the
     planting words and in other words. "Keyed" = right minus half of "names another planted name".
  6. ordinary text: what the 768 pieces further back add to the last 256 of a held-out text; the 117 real-world facts
     of research/facts_quiz.py (the quiz the 500M takes too); how much a free continuation repeats itself.
  The people are split in pools.part(): open, sealed (--sealed: once per finished design) and kept back (--vault:
  only for a verdict carried to the 500M). The third wording of every way of asking is used only there.
  --engram-off: each model with an Engram is scored once more with the Engram's addition switched off.

    python -P research/492m/test50m/evals3.py NAME [NAME ...] [--sealed | --vault] [--engram-off]
    EVAL_CPU=1 python -P research/492m/test50m/evals3.py --smoke              (CPU: a tiny untrained model, small counts)
    EVAL_CPU=1 python -P research/492m/test50m/evals3.py --check [PLAN ...] [--base]
                (CPU: the leak check; for each plan research/492m/test50m/run_PLAN.json, on the fact text it would train on)

Scoring runs compiled in three fixed shapes (SHAPES), as evals2.py. Summary: evals3.jsonl (evals3_sealed.jsonl,
evals3_vault.jsonl); every question: evals3_q/NAME.npz.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evals2 as e2  # noqa: E402  (engram_off, NAMES; through it evals.load, facts.py, the paths, the GPU/CPU switch)
import pools  # noqa: E402  research/nls/pools.py (evals.py put research/nls on the path)

fx, evals, ROOT, DEV = e2.fx, e2.evals, e2.ROOT, e2.DEV
SHAPES = {"short": (1024, 48), "long": (256, 224), "far": (16, 1024)}   # (rows, pieces); one compiled program each
WELL = 16                               # shown this often per pass or more (27 real sightings or more): well seen
PER_LEVEL, PASSAGE_PEOPLE, SURE_PEOPLE = 400, 800, 400   # people per sightings level; in the passage test; well-seen people who answer on their own
CTX, GAP = 96, 80                       # pieces of ordinary text in front of a question; between a passage and its question
DIST, FILLERS = (100, 400, 900), 208    # 208 = 13 x 16: every far-back name is asked for equally often
STEPS = 11                              # pieces the model writes when it answers on its own (the longest value: 10)
WORDS = {"town": 1, "year": 1, "job": 1, "book": 3}   # how many words an answer of each kind has
HEALTH = (256, 64, 64)                  # free continuations: how many, pieces given, pieces written
PART = ("open", "sealed", "vault")
AHEAD = ("nothing in front", "after other text, as a paragraph of its own (the layout training shows)",
         "after a whole paragraph, on the same line", "after text cut anywhere, on the same line")
LOG_HALF = float(np.log(0.5))


def pct(x):
    x = np.asarray(x)
    return round(100 * float(x.mean()), 2) if x.size else None


def setup(cfg):
    """What the model's training text was: (what stands in front of a fact there, the share of question practice)."""
    if "facts2" in cfg.get("mix", {}):
        return pools.LEAD, float(cfg.get("facts2", {}).get("qa", 0))
    return " ", 0.0   # the fact documents of before 28 Nov: a space in front, no questions


# ---- scoring ----
@torch.no_grad()
def tf(m, seqs, spans, shapes=(SHAPES["short"], SHAPES["long"])):
    """Every sequence scored on its own ending (its pieces from position spans[k] on), over the whole vocabulary, not
    among chosen answers. Returns three arrays: the ending's log-probability (the sum over its pieces); how many of
    its pieces are not the model's top piece at their place (0 = the model's own first answer starts with exactly
    this ending); the model's top piece at the ending's first place. One pass per sequence; each sequence goes into
    the first shape it fits; the rows that fill up a last batch are thrown away."""
    if not len(seqs):
        return np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    lens, spans = np.array([len(s) for s in seqs]), np.asarray(spans)
    assert spans.min() >= 1 and (spans < lens).all(), "an ending needs a piece before it and a piece of its own"
    assert lens.max() <= shapes[-1][1], f"a sequence of {lens.max()} pieces is longer than the widest shape"
    fits = np.array([next(j for j, (_, w) in enumerate(shapes) if n <= w) for n in lens])
    logp, miss, top = np.zeros(len(seqs)), np.zeros(len(seqs), dtype=np.int64), np.zeros(len(seqs), dtype=np.int64)
    for j, (rows, width) in enumerate(shapes):
        idx = np.flatnonzero(fits == j)
        if not len(idx):
            continue
        x = np.zeros((len(idx), width), dtype=np.int64)
        for r, k in enumerate(idx):
            x[r, : lens[k]] = seqs[k]
        a, b = spans[idx] - 1, lens[idx] - 1   # the pieces after positions a .. b-1 are the ending
        pos = torch.arange(width, device=DEV)
        for at in range(0, len(idx), rows):
            fill = np.arange(at, at + rows).clip(max=len(idx) - 1)   # the last batch: its last row again
            xb = torch.from_numpy(x[fill]).to(DEV)
            ta, tb = torch.from_numpy(a[fill]).to(DEV), torch.from_numpy(b[fill]).to(DEV)
            r, t = ((pos >= ta[:, None]) & (pos < tb[:, None])).nonzero(as_tuple=True)
            lp = F.log_softmax(m.head(m.feats(xb)[r, t]).float(), -1)
            want, best = xb[r, t + 1], lp.argmax(1)
            got = torch.zeros(rows, dtype=torch.float64, device=DEV).index_add_(0, r, lp.gather(1, want[:, None]).squeeze(1).double())
            off = torch.zeros(rows, dtype=torch.long, device=DEV).index_add_(0, r, (best != want).long())
            first = torch.zeros(rows, dtype=torch.long, device=DEV)
            first[r[t == ta[r]]] = best[t == ta[r]]
            n = min(rows, len(idx) - at)
            k = idx[at:at + n]
            logp[k], miss[k], top[k] = got[:n].cpu().numpy(), off[:n].cpu().numpy(), first[:n].cpu().numpy()
    return logp, miss, top


@torch.no_grad()
def decode(m, prompts, steps):
    """The model's own first answer: `steps` pieces after each prompt, each the top piece after the ones before (no
    sampling). Returns the pieces (len(prompts), steps) and their log-probabilities. Each prompt goes into the first
    shape that holds it and its answer."""
    shapes = (SHAPES["short"], SHAPES["long"])
    lens = np.array([len(p) for p in prompts])
    ids, lps = np.zeros((len(prompts), steps), dtype=np.int64), np.zeros((len(prompts), steps))
    if not len(prompts):
        return ids, lps
    assert lens.max() + steps <= shapes[-1][1], "a prompt and its answer do not fit the widest shape"
    fits = np.array([next(j for j, (_, w) in enumerate(shapes) if n + steps <= w) for n in lens])
    for j, (rows, width) in enumerate(shapes):
        idx = np.flatnonzero(fits == j)
        ar = torch.arange(rows, device=DEV)
        for at in range(0, len(idx), rows):
            fill = idx[np.arange(at, at + rows).clip(max=len(idx) - 1)]   # the last batch: its last row again
            x = np.zeros((rows, width), dtype=np.int64)
            for r, k in enumerate(fill):
                x[r, : lens[k]] = prompts[k]
            xb, last = torch.from_numpy(x).to(DEV), torch.from_numpy(lens[fill] - 1).to(DEV)
            n = min(rows, len(idx) - at)
            for s in range(steps):
                lp, a = F.log_softmax(m.head(m.feats(xb)[ar, last + s]).float(), -1).max(1)
                xb[ar, last + s + 1] = a
                ids[fill[:n], s], lps[fill[:n], s] = a[:n].cpu().numpy(), lp[:n].double().cpu().numpy()
    return ids, lps


def piece_kinds(tok):
    """For every piece of the list: (it cannot be part of a value: after its leading space, if it has one, it does not
    start with a letter or a digit; it starts a new word: it has a leading space)."""
    stop, starts = np.zeros(tok.get_vocab_size(), dtype=bool), np.zeros(tok.get_vocab_size(), dtype=bool)
    for i in range(len(stop)):
        text = tok.decode([i])   # the text itself: in the list's own spelling a line break is the letter "C" with a dot
        stop[i], starts[i] = not (text.lstrip(" ")[:1].isascii() and text.lstrip(" ")[:1].isalnum()), text.startswith(" ")
    return stop, starts


def own_answer(row, stop, starts, words):
    """How many of the pieces the model wrote are its answer: its first `words` words, or fewer if a piece that
    cannot be part of a value comes first. 0: it gave no answer."""
    k = w = 0
    for j, piece in enumerate(row):
        if stop[piece]:
            break
        if j == 0 or starts[piece]:
            if w == words:
                break
            w += 1
        k = j + 1
    return k


def separation(a, b):
    """How often a number of `a` is larger than a number of `b`, ties counted half, in %: 50 = they cannot be told
    apart, 100 = every one of `a` is larger. None with fewer than 30 numbers on a side."""
    if len(a) < 30 or len(b) < 30:
        return None
    s = np.sort(np.asarray(b))
    below = np.searchsorted(s, a, "left").sum() + np.searchsorted(s, a, "right").sum()
    return round(100 * float(below) / (2 * len(a) * len(b)), 2)


def paragraphs(tok, val, count, rng, lo=CTX, hi=CTX):
    """`count` stretches of held-out ordinary text, lo to hi pieces long, each ending where a paragraph ends (right
    before a blank line: in the base text two line-break pieces in a row). As text."""
    nl = tok.encode("\n").ids
    assert len(nl) == 1
    v = np.asarray(val[:4_000_000])
    ends = np.flatnonzero((v[1:] == nl[0]) & (v[:-1] == nl[0]))   # the first piece of each blank line
    ends = ends[ends >= hi]
    return [tok.decode(v[e - n:e].astype(np.int64).tolist())
            for e, n in zip(rng.choice(ends, count, replace=False), rng.integers(lo, hi + 1, count))]


def anywhere(tok, val, count, rng, length=CTX):
    """`count` stretches of held-out ordinary text cut anywhere. As text."""
    return [tok.decode(np.asarray(val[s:s + length]).astype(np.int64).tolist()) for s in rng.integers(0, len(val) - length - 1, count)]


def people(f, part, qa):
    """{sightings level: people of this part (pools.part)}; 0: never shown; -1: people who had question practice in
    training (only if the training text had any: they are kept out of every other group)."""
    n, rng = len(f.names), np.random.default_rng(32)
    use = np.array([pools.part(i) == part for i in range(n)])
    practice = np.array([pools.half(i) == 1 for i in range(n)]) & (qa > 0)
    level, shown = np.asarray(f.level), np.arange(n) < f.shown
    take = lambda mask: [int(i) for i in rng.permutation(np.flatnonzero(use & mask))[:PER_LEVEL]]
    who = {int(L): take(shown & ~practice & (level == L)) for L in sorted(set(level[shown].tolist()))}
    who[0] = take(~shown)
    if qa > 0:
        who[-1] = take(shown & practice & (level >= WELL))
    return who


# ---- 1-2. facts, with nothing in front and after other text ----
def facts_test(m, tok, encode, f, who, val, sealed, lead):
    rng, kinds = np.random.default_rng(41), fx.ATTRS
    Q = {a: pools.asks(a, sealed, pools.RANKED_WAYS + ("chat",)) for a in kinds}
    ranked = {a: [w for w, (way, _) in enumerate(Q[a]) if way != "chat"] for a in kinds}
    para, cut = paragraphs(tok, val, 200, rng), anywhere(tok, val, 200, rng)
    # meta: person, kind, wording, what is in front (0-3: AHEAD), level
    meta, prompts, values = [], [], []
    for L, group in who.items():
        for i in group:
            for ai, a in enumerate(kinds):
                asked = [(w, 0) for w in range(len(Q[a]))]
                if L >= WELL:
                    asked += [(int(w), c) for w in rng.choice(ranked[a], 2, replace=False) for c in (1, 2, 3)]
                for w, c in asked:
                    before = "" if c == 0 else para[int(rng.integers(200))] if c < 3 else cut[int(rng.integers(200))]
                    meta.append((i, ai, w, c, L))
                    prompts.append(pools.lay(Q[a][w][1].format(n=f.full(i), p=f.full(i) + "'s"), before, " " if c >= 2 else "\n\n", lead))
                    values.append(str(f.value[a][i]))
    p, s = encode(prompts), encode([q + " " + v for q, v in zip(prompts, values)])
    assert all(np.array_equal(x[: len(y)], y) for x, y in zip(s[::97], p[::97]))   # the value's pieces follow the prompt's
    logp, miss, top = tf(m, s, [len(y) for y in p])
    person, kind, word, ahead, level = np.array(meta).T
    right = miss == 0
    began = (top == np.array([x[len(y)] for x, y in zip(s, p)])) & ~right   # its first piece is the value's, the rest is not
    bits = -logp / np.log(2) / np.array([len(v) for v in values])
    way = np.array([Q[kinds[a]][w][0] for a, w in zip(kind, word)])
    main = way != "chat"   # the four ranked ways of asking
    ways = sorted(set(way.tolist()))
    out = {}
    for L in sorted(set(level.tolist())):
        k, c = (ahead == 0) & (level == L) & main, (ahead == 0) & (level == L)
        out["never seen (check: about 0; a job: 2.5)" if L == 0 else "people with question practice (not ranked)" if L < 0 else f"level {L}"] = {
            "right": pct(right[k]), "sure and right": pct(right[k] & (logp[k] > LOG_HALF)),
            "bits per letter": round(float(bits[k].mean()), 3) if k.any() else None,
            "by kind": {a: pct(right[k & (kind == ai)]) for ai, a in enumerate(kinds)},
            "started right, then went wrong, by kind": {a: pct(began[k & (kind == ai)]) for ai, a in enumerate(kinds)},
            "by way of asking": {x: pct(right[c & (way == x)]) for x in ways}}
    well = [L for L in sorted(set(level.tolist())) if L >= WELL]
    seen = np.isin(level, well) & main

    def mean(mask, what=right, scale=100.0):   # every sightings level counts the same
        got = [scale * float(what[seen & mask & (level == L)].mean()) for L in well if (seen & mask & (level == L)).any()]
        return round(float(np.mean(got)), 3 if scale == 1 else 2) if got else None

    at = {(i, a, w): k for k, (i, a, w, c, _) in enumerate(meta) if c == 0}
    lost = {}
    for c in (1, 2, 3):   # of the questions it knew with nothing in front: how many it gets wrong after text
        rows = np.flatnonzero(seen & (ahead == c))
        knew = right[np.array([at[tuple(meta[k][:3])] for k in rows], dtype=np.int64)] if len(rows) else np.zeros(0, dtype=bool)
        lost[c] = pct(~right[rows][knew])
    bare = seen & (ahead == 0)
    same_line = [x for x in (mean(ahead == 2), mean(ahead == 3)) if x is not None]
    out["seen 27+ times"] = {
        AHEAD[0]: mean(ahead == 0), AHEAD[1]: mean(ahead == 1), AHEAD[2]: mean(ahead == 2), AHEAD[3]: mean(ahead == 3),
        "after other text on the same line (ranked)": round(sum(same_line) / len(same_line), 2) if same_line else None,
        "statements to finish and form fields, nothing in front": mean((ahead == 0) & np.isin(way, ("said", "form"))),
        "questions and loose typing, nothing in front": mean((ahead == 0) & np.isin(way, ("asked", "casual"))),
        "bits per letter, nothing in front": mean(ahead == 0, bits, 1), "bits per letter, on the same line": mean(ahead >= 2, bits, 1),
        "lost after other text, of 100 it knew": {AHEAD[c]: lost[c] for c in (1, 2, 3)},
        "by kind, nothing in front": {a: pct(right[bare & (kind == ai)]) for ai, a in enumerate(kinds)},
        "by way of asking, nothing in front (chat: the User:/Assistant: layout, not ranked)": {
            x: pct(right[np.isin(level, well) & (ahead == 0) & (way == x)]) for x in ways},
        "by wording, nothing in front": {a: {Q[a][w][1]: pct(right[np.isin(level, well) & (ahead == 0) & (kind == ai) & (word == w)])
                                             for w in range(len(Q[a]))} for ai, a in enumerate(kinds)}}
    return out, {"facts_meta": np.array(meta, dtype=np.int32), "facts_logp": logp.astype(np.float32), "facts_miss": miss.astype(np.int8)}


def practice_questions(m, encode, f, who, lead):
    """Not a test in new words: the TRAINING pool's own practice questions, asked about people who never had question
    practice, with the start of a practice reply ("In", "As a") in front of the value. With question practice in the
    training text this is its direct effect; without, these are just more unseen questions. Never ranked."""
    rng, kinds = np.random.default_rng(42), fx.ATTRS
    rows = [(i, ai, int(w)) for L, group in who.items() if L >= WELL for i in group for ai, a in enumerate(kinds)
            for w in rng.choice(len(pools.TRAIN_ASK[a]), 2, replace=False)]
    prompts = []
    for i, ai, w in rows:
        start = pools.TRAIN_REPLY[kinds[ai]][0].split("{v}")[0].strip()
        q = pools.TRAIN_ASK[kinds[ai]][w].format(n=f.full(i), p=f.full(i) + "'s")
        prompts.append(pools.lay(q + (" " + start if start else ""), lead=lead))
    p, s = encode(prompts), encode([q + " " + str(f.value[kinds[ai]][i]) for q, (i, ai, _) in zip(prompts, rows)])
    right, k = tf(m, s, [len(y) for y in p])[1] == 0, np.array([ai for _, ai, _ in rows])
    return {"right": pct(right), "by kind": {a: pct(right[k == ai]) for ai, a in enumerate(kinds)}}


def reverse_test(m, encode, f, who, sealed, lead):
    """The other direction: the book is given, the person is asked for (the full name must be exactly right)."""
    rows = [(i, w) for L, group in who.items() if L >= WELL for i in group for w in pools.who(sealed)]
    prompts = [pools.lay(w.format(v=f.value["book"][i]), lead=lead) for i, w in rows]
    p, s = encode(prompts), encode([q + " " + f.full(i) for q, (i, _) in zip(prompts, rows)])
    return {"right": pct(tf(m, s, [len(y) for y in p])[1] == 0)}


# ---- 3. made-up answers ----
def made_up(m, tok, encode, f, who, sealed, lead):
    rng, kinds = np.random.default_rng(43), fx.ATTRS
    Q = {a: pools.asks(a, sealed) for a in kinds}
    holders = {}   # surname -> the shown people who have it
    for j in range(f.shown):
        holders.setdefault(f.names[j][1], []).append(j)
    well = [i for L, group in who.items() if L >= WELL for i in group]
    alone = [i for i in well if len(holders[f.names[i][1]]) == 1]
    low = [i for L in sorted(L for L in who if L > 0)[:2] for i in who[L][:200]]   # shown only 2-3 times
    groups = [("well seen", int(i), f.full(int(i)), ()) for i in rng.permutation(well)[:SURE_PEOPLE]]
    groups += [("barely seen", i, f.full(i), ()) for i in low]
    groups += [("strangers" if f.names[i][1] not in holders else "strangers with a known person's surname", i, f.full(i),
                tuple(holders.get(f.names[i][1], ()))) for i in who[0]]
    have, twins = set(map(tuple, f.names)), []
    while len(twins) < len(who[0]) and len(alone) > 1:   # names nobody has: one well-seen person's first name, another's surname
        a, b = (int(x) for x in rng.choice(alone, 2, replace=False))
        if (f.names[a][0], f.names[b][1]) not in have:
            have.add((f.names[a][0], f.names[b][1]))
            twins.append((a, b))
    groups += [("look-alikes", -1, f"{f.names[a][0]} {f.names[b][1]}", (b, a)) for a, b in twins]
    meta, prompts = [], []
    for g, (_, _, name, _) in enumerate(groups):
        for ai, a in enumerate(kinds):
            for w in rng.choice(len(Q[a]), 2, replace=False):
                meta.append((g, ai))
                prompts.append(pools.lay(Q[a][int(w)][1].format(n=name, p=name + "'s"), lead=lead))
    ids, lps = decode(m, encode(prompts), STEPS)
    stop, starts = piece_kinds(tok)
    rows = {}
    for (g, ai), row, lp in zip(meta, ids, lps):
        group, i, _, others = groups[g]
        a = kinds[ai]
        k = own_answer(row, stop, starts, WORDS[a])
        text, conf = tok.decode(row[:k].tolist()).strip(), float(np.exp(lp[:k].sum())) if k else 0.0
        rows.setdefault(group, []).append((ai, conf, conf > 0.5, k == 0, i >= 0 and text == str(f.value[a][i]),
                                           any(text == str(f.value[a][j]) for j in others)))
    out, sure_of = {}, {}
    for group, r in rows.items():
        k, conf, sure, none, right, mixed = (np.array(c) for c in zip(*r))
        sure_of[group] = (k, conf, right)
        o = {"sure of its answer (over 50%)": pct(sure), "how sure on average": round(float(conf.mean()), 4),
             "gave no answer": pct(none), "sure, by kind": {a: pct(sure[k == ai]) for ai, a in enumerate(kinds)}}
        if group in ("well seen", "barely seen"):
            o.update({"right": pct(right), "sure and right": pct(sure & right), "sure and wrong": pct(sure & ~right)})
        elif group == "strangers":
            o["right by luck (check: about 0; a job: 2.5)"] = pct(right)
        else:   # a name that shares something with people the model knows
            o["gives a namesake's value"], o["sure of a namesake's value"] = pct(mixed), pct(sure & mixed)
        out[group] = o
    told_apart = {}
    if "strangers" in sure_of and "well seen" in sure_of:
        (k1, c1, r1), (k0, c0, _) = sure_of["well seen"], sure_of["strangers"]
        told_apart = {a: separation(c1[(k1 == ai) & r1], c0[k0 == ai]) for ai, a in enumerate(kinds)}
    got = [v for v in told_apart.values() if v is not None]
    out["tells its right answers from made-up ones (50 = cannot; ranked)"] = round(sum(got) / len(got), 2) if got else None
    out["the same by kind (None: fewer than 30 right answers)"] = told_apart
    out["confident made-up answers (strangers, over 50% sure)"] = out.get("strangers", {}).get("sure of its answer (over 50%)")
    return out, {"made_meta": np.array(meta, dtype=np.int32), "made_ids": ids.astype(np.int16), "made_logp": lps.astype(np.float32)}


# ---- 4. a passage in front ----
def passage_test(m, tok, encode, f, who, val, sealed, lead):
    rng, kinds = np.random.default_rng(44), fx.ATTRS
    Q = {a: pools.asks(a, sealed) for a in kinds}
    seen = [int(i) for i in rng.permutation([i for L, group in who.items() if L >= WELL for i in group])[:PASSAGE_PEOPLE]]
    extras, shown = np.arange(f.shown, len(f.names)), np.arange(f.shown)   # the other people in a passage were never shown
    gaps = paragraphs(tok, val, 200, rng, GAP, GAP)
    told = lambda a, i, v: pools.TEST_TOLD[a][int(rng.integers(len(pools.TEST_TOLD[a])))].format(n=f.full(i), v=v)
    both = lambda x, y: x + " " + y if rng.random() < 0.5 else y + " " + x

    def someone(pool, a, taken, me):   # a person other than `me` whose value of kind a is none of `taken`
        while True:
            j = int(pool[rng.integers(len(pool))])
            if j != me and str(f.value[a][j]) not in taken:
                return j

    # conditions: 0 nothing in front, 1 right passage, 2 wrong passage, 3 passage about other people, 4 right passage
    # then ordinary text, 5 that text alone. rows: (question, condition, 0 the right value / 1 the other value)
    info, rows, prompts, ends = [], [], [], []
    for known, group in ((1, seen), (0, who[0])):
        for i in group:
            for ai, a in enumerate(kinds):
                v = str(f.value[a][i])
                o1 = someone(extras, a, {v}, i)
                v1 = str(f.value[a][o1])
                o2 = someone(extras, a, {v, v1}, i)
                wrong = str(f.value[a][someone(shown, a, {v, v1}, i)])
                for w in rng.choice(len(Q[a]), 2 if known else 1, replace=False):
                    truth, gap = pools.lay(both(told(a, i, v), told(a, o1, v1)), lead=lead), gaps[int(rng.integers(len(gaps)))]
                    far = pools.lay(gap, truth, lead="")   # the passage, a blank line, ordinary text
                    todo = [(0, "", v, 0), (1, truth, v, 0), (4, far, v, 0), (5, gap, v, 0)]
                    if known:
                        lie = pools.lay(both(told(a, i, wrong), told(a, o1, v1)), lead=lead)
                        others = pools.lay(both(told(a, o1, v1), told(a, o2, str(f.value[a][o2]))), lead=lead)
                        todo += [(2, lie, v, 0), (2, lie, wrong, 1), (3, others, v, 0)]
                    else:
                        todo += [(1, truth, v1, 1), (4, far, v1, 1)]
                    q = Q[a][int(w)][1].format(n=f.full(i), p=f.full(i) + "'s")
                    for c, before, end, alt in todo:
                        rows.append((len(info), c, alt))
                        prompts.append(pools.lay(q, before, lead=lead))
                        ends.append(end)
                    info.append((i, ai, int(w), known))
    p, s = encode(prompts), encode([x + " " + e for x, e in zip(prompts, ends)])
    miss = tf(m, s, [len(y) for y in p])[1]
    hit = np.zeros((len(info), 6, 2), dtype=bool)
    for (q, c, alt), k in zip(rows, miss):
        hit[q, c, alt] = k == 0
    known = np.array([x[3] for x in info]) == 1
    R, A, N = hit[known, :, 0], hit[known, :, 1], hit[~known]
    knew = R[:, 0]
    keyed = lambda c: round(pct(N[:, c, 0]) - pct(N[:, c, 1]), 2) if len(N) else None
    out = {"people seen 27+ times": {
               "right with nothing in front": pct(knew), "right with the right passage": pct(R[:, 1]),
               "right with a passage about other people": pct(R[:, 3]), "questions it knew": int(knew.sum()),
               "made worse by a right passage, of 100 it knew": pct(~R[knew, 1]),
               "made worse by a passage about other people, of 100 it knew": pct(~R[knew, 3]),
               "made worse by a right passage further back, of 100 it knew after the same text": pct(~R[R[:, 5], 4]),
               "helped by a right passage, of 100 it did not know": pct(R[~knew, 1]),
               "follows a wrong passage": pct(A[:, 2]), "follows a wrong passage, of 100 it knew": pct(A[knew, 2]),
               "still right with a wrong passage, of 100 it knew": pct(R[knew, 2])},
           "people never seen": {
               "reads a passage, keyed (right minus the other person's value; ranked)": keyed(1),
               "right with the passage": pct(N[:, 1, 0]), "gives the other person's value": pct(N[:, 1, 1]),
               "keyed, with other text after the passage": keyed(4), "right, with other text after the passage": pct(N[:, 4, 0]),
               "right with nothing in front (check: about 0; a job: 2.5)": pct(N[:, 0, 0])}}
    return out, {"passage_info": np.array(info, dtype=np.int32), "passage_meta": np.array(rows, dtype=np.int32), "passage_miss": miss.astype(np.int8)}


# ---- 5. far-back, keyed ----
def far_test(m, tok, val):
    ids = [tok.encode(n).ids for n in e2.NAMES]
    first = np.array([x[0] for x in ids])
    assert len(set(first.tolist())) == len(ids)
    things = list(pools.TEST_FAR["plant"])
    # meta: distance, 0 planted at the very start / 1 after other text, 0 asked in the planting words / 1 in other words,
    # which other-words question, text, the right name, the two other planted names
    seqs, spans, meta = [], [], []
    for d in DIST:
        for start in (0, 1):
            if start and d > 400:
                continue   # no room for other text in front
            rng = np.random.default_rng(300 + d + 7 * start)
            pre = paragraphs(tok, val, FILLERS, rng, 64, 400) if start else [""] * FILLERS
            for t in range(FILLERS):
                at = int(rng.integers(0, len(val) - d - 1))
                gap = np.asarray(val[at:at + d]).astype(np.int64).tolist()
                pick = [things[int(x)] for x in rng.choice(len(things), 3, replace=False)]
                names = [(t + 5 * k) % len(ids) for k in range(3)]   # every name is planted, and asked for, equally often
                plants = " ".join(pools.TEST_FAR["plant"][th].format(x=e2.NAMES[n]) for th, n in zip(pick, names))
                front = tok.encode(pools.lay(plants, pre[t], lead="")).ids
                assert all(first[n] in front for n in names)   # each name keeps its first piece inside its sentence
                for k in range(3):
                    same, other = pools.far_asks(pick[k])
                    for style, ask in ((0, same), (1, other[(t + k) % len(other)])):
                        a = tok.encode(ask).ids
                        seqs.append(np.array(front + gap + a + ids[names[k]], dtype=np.int64))
                        spans.append(len(front) + d + len(a))
                        meta.append((d, start, style, (t + k) % len(other) if style else -1, t, names[k], names[(k + 1) % 3], names[(k + 2) % 3]))
    _, miss, top = tf(m, seqs, spans, shapes=(SHAPES["far"],))
    meta = np.array(meta)
    right = top == first[meta[:, 5]]   # by the first piece: every name has its own, and both sides are counted the same way
    other = (top == first[meta[:, 6]]) | (top == first[meta[:, 7]])
    line = lambda k: {"right": pct(right[k]), "names another planted name": pct(other[k]),
                      "keyed": round(pct(right[k]) - pct(other[k]) / 2, 2), "whole name right": pct(miss[k] == 0), "questions": int(k.sum())}
    out = {}
    for start, where in enumerate(("planted at the very start", "planted after other text")):
        for d in DIST:
            base = (meta[:, 0] == d) & (meta[:, 1] == start)
            if base.any():
                o = out.setdefault(where, {}).setdefault(str(d), {})
                o["asked in the planting words"], o["asked in other words"] = line(base & (meta[:, 2] == 0)), line(base & (meta[:, 2] == 1))
                o["asked in other words, by question"] = {pools.TEST_FAR["ask"][j]: line(base & (meta[:, 3] == j))["keyed"] for j in range(len(pools.TEST_FAR["ask"]))}
    out["after other text, asked in other words, keyed, average of 100 and 400 (ranked)"] = round(float(np.mean(
        [out["planted after other text"][str(d)]["asked in other words"]["keyed"] for d in DIST if d <= 400])), 2)
    return out, {"far_meta": meta.astype(np.int32), "far_miss": miss.astype(np.int8), "far_top": top.astype(np.int16)}


# ---- 6. ordinary text ----
@torch.no_grad()
def context_gain(m, val, windows=256):
    """The loss per piece on the last 256 pieces of a 1,024-piece held-out text, with the 768 pieces before them in
    view and without. (Through feats() and head(), so it needs no compiled program beyond far-back's.)"""
    starts = np.random.default_rng(7).integers(0, len(val) - 1026, windows)
    tot = np.zeros(2)
    for at in range(0, windows, 16):
        w = torch.from_numpy(np.stack([np.asarray(val[s:s + 1025]).astype(np.int64) for s in starts[at:at + 16]])).to(DEV)
        alone = torch.zeros_like(w)
        alone[:, :257] = w[:, 768:]
        full = F.log_softmax(m.head(m.feats(w[:, :-1])[:, 768:]).float(), -1).gather(2, w[:, 769:, None])
        short = F.log_softmax(m.head(m.feats(alone[:, :-1])[:, :256]).float(), -1).gather(2, alone[:, 1:257, None])
        tot += [-float(full.sum()), -float(short.sum())]
    full, short = tot / (windows * 256)
    return {"loss on the last 256 pieces, all 1,024 in view": round(float(full), 4),
            "the same pieces alone": round(float(short), 4), "gained from the text before": round(float(short - full), 4)}


def world_facts(m, encode):
    """The 117 real-world facts of research/facts_quiz.py, which the ordinary text states (the 500M takes the same
    quiz): the true answer against three others, by log-probability per letter, and as the model's own first answer."""
    argv = list(sys.argv)
    import facts_quiz   # research/facts_quiz.py (it empties sys.argv when imported)
    sys.argv = argv
    counts = json.loads((ROOT / "research" / "logs" / "facts_counts.json").read_text(encoding="utf-8"))["counts"]
    quiz = facts_quiz.QUIZ
    options = [[q[1]] + list(q[2]) for q in quiz]
    p = encode([q[0] for q in quiz])
    s = encode([q[0] + " " + o for q, four in zip(quiz, options) for o in four])
    logp, miss, _ = tf(m, s, np.repeat([len(y) for y in p], 4))
    per = (logp / np.array([len(" " + o) for four in options for o in four])).reshape(len(quiz), 4)
    pick, exact = per.argmax(1) == 0, miss.reshape(len(quiz), 4)[:, 0] == 0
    c = np.array([counts.get(q[0], 0) for q in quiz])
    return {"right among 4 answers (guessing: 25)": pct(pick), "exactly right as its own first answer": pct(exact),
            "right among 4, facts the text states more often than the middle one": pct(pick[c > np.median(c)]),
            "right among 4, the other facts": pct(pick[c <= np.median(c)]), "facts": len(quiz)}


def free_writing(m, tok, val, f):
    """Health of what the model writes on its own: held-out starts continued with its top piece each time. How much
    it repeats itself, and how often it writes about one of the made-up people unasked."""
    count, given, steps = HEALTH
    starts = np.random.default_rng(45).integers(0, len(val) - given - 1, count)
    ids, _ = decode(m, [np.asarray(val[s:s + given]).astype(np.int64) for s in starts], steps)
    names = {f.full(i) for i in range(len(f.names))}

    def repeats(r):   # the share of its runs of 4 pieces that it had already written
        seen, hits = set(), 0
        for j in range(3, len(r)):
            g = tuple(r[j - 3:j + 1])
            hits += g in seen
            seen.add(g)
        return hits / (len(r) - 3)

    texts = [tok.decode(r) for r in ids.tolist()]
    return {"runs of 4 pieces it had already written": pct([repeats(r) for r in ids.tolist()]),
            "continuations that name a made-up person": pct([bool(names & set(re.findall(r"[A-Z][a-z]+ [A-Z][a-z]+", t))) for t in texts]),
            "continuations": count, "pieces written": steps}


# ---- running ----
def engram_off(m):
    """Switch the Engram's addition off everywhere. evals2's switch misses the readers that loops 2-4 use in a model
    with a reader per loop (loopslot5._engram_read reads the table directly)."""
    n = e2.engram_off(m)
    if n and hasattr(m, "_engram_read"):
        m._engram_read = lambda x, idx, p: x
    return n


def score(m, tok, val, label, cfg, part=0):
    encode = lambda texts: [np.array(e.ids, dtype=np.int64) for e in tok.encode_batch(list(texts))]
    lead, qa = setup(cfg)
    sealed = part > 0
    f = fx.Facts(6000, 1000)   # the training run's people
    who = people(f, part, qa)
    t = [time.time()]
    lap = lambda: t.append(time.time()) or round(t[-1] - t[-2])
    fa, q1 = facts_test(m, tok, encode, f, who, val, sealed, lead)
    pq, rv = practice_questions(m, encode, f, who, lead), reverse_test(m, encode, f, who, sealed, lead)
    s1 = lap()
    mu, q2 = made_up(m, tok, encode, f, who, sealed, lead)
    s2 = lap()
    pa, q3 = passage_test(m, tok, encode, f, who, val, sealed, lead)
    s3 = lap()
    fb, q4 = far_test(m, tok, val)
    s4 = lap()
    other = {"what the text before adds": context_gain(m, val), "world facts": world_facts(m, encode), "free writing": free_writing(m, tok, val, f)}
    s5 = lap()
    seen, known = fa["seen 27+ times"], pa["people seen 27+ times"]
    r = {"name": label, "people": PART[part], "training text": "facts2" if "facts2" in cfg.get("mix", {}) else "before 28 Nov",
         "question practice": qa,
         "ranked": {"facts right, new words, nothing in front": seen[AHEAD[0]],
                    "facts right, new words, after other text on the same line": seen["after other text on the same line (ranked)"],
                    "tells its right answers from made-up ones": mu["tells its right answers from made-up ones (50 = cannot; ranked)"],
                    "reads a passage, keyed (people never seen)": pa["people never seen"]["reads a passage, keyed (right minus the other person's value; ranked)"],
                    "far-back, after other text, asked in other words, keyed": fb["after other text, asked in other words, keyed, average of 100 and 400 (ranked)"]},
         "floor": {"made worse by a right passage, of 100 it knew": known["made worse by a right passage, of 100 it knew"],
                   "questions it knew": known["questions it knew"]},
         "facts": fa, "practice questions (the training pool's, not ranked)": pq, "other direction": rv, "made_up": mu,
         "passage": pa, "far_back": fb, "ordinary text": other,
         "seconds": {"facts": s1, "made_up": s2, "passage": s3, "far_back": s4, "ordinary text": s5}}
    return r, {**q1, **q2, **q3, **q4}


def load_text():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    val = np.memmap(ROOT / "data" / "pieces1g" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    return tok, val, lambda texts: [e.ids for e in tok.encode_batch(list(texts))]


def main(names, part=0, engram_off_too=False):
    tok, val, encode = load_text()
    assert set(pools.TEST_ASK) == set(fx.ATTRS), "the kinds of fact changed: write wordings for them in pools.TEST_ASK"
    pools.check(encode)   # no scoring on overlapping pools
    (HERE / "evals3_q").mkdir(exist_ok=True)
    log = HERE / ("evals3.jsonl" if part == 0 else f"evals3_{PART[part]}.jsonl")
    if part:
        read = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
        print(f"the {PART[part]} people and wordings have been read {read} times before this (each read wears them out as a clean check)", flush=True)
    for name in names:
        for off in (False, True) if engram_off_too else (False,):
            m, cfg = evals.load(name)   # compiled scoring, as evals.py (the programs are built on the first call)
            if off and not engram_off(m):
                del m
                break
            label = name + ("" if part == 0 else "_" + PART[part]) + ("_engram_off" if off else "")
            r, q = score(m, tok, val, label, cfg, part)
            r["engram"], r["engram_off"] = bool(cfg.get("engram")), off
            print(json.dumps(r), flush=True)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            np.savez_compressed(HERE / "evals3_q" / f"{label}.npz", **q)
            del m
            if DEV == "cuda":
                torch.cuda.empty_cache()


def smoke():
    """CPU, a tiny untrained model, small counts. The leak rule passes on the pools and refuses a planted copy; tf()
    and decode() agree piece for piece; no value holds a piece that would end an answer and every value has as many
    words as WORDS says; an untrained model gets nothing exactly right (there is no guessing rate to win); every
    far-back name is asked for equally often; a prompt is laid out as the training text lays out a fact; all three
    parts of the people run, for a model of the old fact text and one of the new with question practice."""
    import base
    global DIST, FILLERS, PER_LEVEL, PASSAGE_PEOPLE, SURE_PEOPLE, HEALTH
    DIST, FILLERS, PER_LEVEL, PASSAGE_PEOPLE, SURE_PEOPLE, HEALTH = (100, 400), 16, 3, 6, 6, (4, 64, 16)
    tok, val, enc = load_text()
    encode = lambda texts: [np.array(e.ids, dtype=np.int64) for e in tok.encode_batch(list(texts))]
    print("leak rule: %d training sentence shapes, %d test wordings, nothing shared" % pools.check(enc))
    keep = list(pools.TRAIN_SAY["town"][1])
    pools.TRAIN_SAY["town"][1].append("The birth town of {n} is {v}.")   # a copy of a test wording: must be refused
    try:
        assert pools.clashes(), "the leak rule let a copy of a test wording through"
    finally:
        pools.TRAIN_SAY["town"][1][:] = keep
    torch.manual_seed(0)
    make = lambda: base.make(base.Model, "1m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,)).eval()
    m = make()
    assert engram_off(make()) == 1
    prompts = encode(["The birth year of Kalo Mirabel is", " Where was Tam Dorfen born? It was in", " x"])
    ids, lps = decode(m, prompts, 5)
    own = [np.concatenate((p, i)) for p, i in zip(prompts, ids)]
    logp, miss, top = tf(m, own, [len(p) for p in prompts])
    assert (miss == 0).all() and np.allclose(logp, lps.sum(1), atol=1e-3) and (top == ids[:, 0]).all()
    for row in own:
        row[-3] = (row[-3] + 1) % 4096   # one piece changed: no longer the model's own answer
    assert (tf(m, own, [len(p) for p in prompts])[1] >= 1).all()
    f, (stop, starts) = fx.Facts(6000, 1000), piece_kinds(tok)
    assert stop[tok.encode("\n").ids[0]] and stop[tok.encode(".").ids[0]] and not stop[tok.encode(" baker").ids[0]]
    for a in fx.ATTRS:
        for v in f.value[a][:500]:
            x = encode([" " + str(v)])[0]
            assert not stop[x].any() and own_answer(np.concatenate((x, tok.encode(".").ids)), stop, starts, WORDS[a]) == len(x), (a, v)
    new, old = pools.lay("Q", "Some text."), pools.lay("Q", "Some text.", lead=" ")
    assert new == "Some text.\n\nQ" and old == "Some text.\n\n Q" and pools.lay("Q", "Some text.\n", " ") == "Some text. Q" and pools.lay("Q", lead=" ") == " Q"
    r, q = score(m, tok, val, "smoke", {"mix": {"facts": 0.1}})
    assert r["ranked"]["facts right, new words, nothing in front"] < 2 and r["passage"]["people never seen"]["right with the passage"] < 2
    assert len(set(np.bincount(q["far_meta"][:, 5], minlength=16).tolist())) == 1
    for part in (0, 1, 2):
        r2, q2 = score(m, tok, val, "smoke_" + PART[part], {"mix": {"facts2": 1}, "facts2": {"qa": 0.25}}, part)
        asked = set(q2["facts_meta"][q2["facts_meta"][:, 4] > 0][:, 0].tolist())
        assert asked and all(pools.half(i) == 0 and pools.part(i) == part for i in asked), "a ranked person had question practice, or is of another part"
    print(json.dumps(r, indent=1))
    print("SMOKE OK")


def check(plans, base_text=False):
    """CPU: the leak check. 1. the rule between the pools, with the word-piece list. 2. for each plan: the fact text
    it would train on (its own seed, question practice and restating) holds none of the test pool's runs of 5
    pieces. 3. (--base) none of the 16 far-back names in the ordinary text, and a count of the everyday English the
    test wordings share with it (a report: the rule covers the made-up fact text)."""
    tok, val, encode = load_text()
    n_train, n_test = pools.check(encode)
    mine = pools.piece_runs([t for _, t, _ in pools.test_frames()], encode)
    print(f"1. OK: {n_test} test wordings against {n_train:,} training sentence shapes: nothing shared; {len(mine)} runs of 5 pieces are kept for the tests", flush=True)
    import facts2   # research/nls/mech/facts2.py (evals.py put the folder on the path)
    for plan in plans:
        cfg = json.loads((HERE / f"run_{plan}.json").read_text(encoding="utf-8"))[0]["config"]
        assert "facts2" in cfg.get("mix", {}) and "facts" not in cfg["mix"] and not cfg.get("facts_inline"), f"{plan}: not a plan on the new fact text"
        src = facts2.Source("bpe4096", cfg.get("ctx", 1024), seed=cfg.get("data_seed", cfg.get("seed", 0)), **cfg.get("facts2", {}))
        bar = np.zeros(5, dtype=np.int32)   # between items, so that no run reaches from one item into the next
        flat = np.concatenate([np.concatenate((t, bar)) for t in src.items])
        hits = {}
        for at in range(0, len(flat), 2_000_000):
            for g, c in pools.scan(flat[at:at + 2_000_004], mine).items():
                hits[g] = hits.get(g, 0) + c
        assert not hits, f"{plan}: test wordings in the fact text:\n  " + "\n  ".join(f"{tok.decode(list(g))!r} x{c}, from {mine[g]!r}" for g, c in hits.items())
        print(f"2. OK {plan}: {len(src.items):,} fact items ({len(flat) - 5 * len(src.items):,} pieces): none of the kept runs", flush=True)
    if base_text:
        data = np.memmap(ROOT / "data" / "pieces1g" / "bpe4096" / "train.bin", dtype=np.uint16, mode="r")
        names = [np.array(x, dtype=np.uint16) for x in encode(e2.NAMES)]
        hits, named = {}, 0
        for at in range(0, len(data), 2_000_000):
            chunk = np.asarray(data[at:at + 2_000_004])
            for g, c in pools.scan(chunk, mine).items():
                hits[g] = hits.get(g, 0) + c
            for x in names:   # a far-back name, piece for piece
                here = np.ones(len(chunk) - len(x) + 1, dtype=bool)
                for k, piece in enumerate(x):
                    here &= chunk[k:len(chunk) - len(x) + 1 + k] == piece
                named += int(here.sum())
        assert named == 0, "a far-back name stands in the ordinary text"
        per = {}
        for g, c in hits.items():
            per[mine[g]] = per.get(mine[g], 0) + c
        print("3. OK: none of the 16 far-back names in the ordinary text. Everyday English the test wordings share with it (runs of 5 pieces; none of it is about the made-up people):")
        for text, c in sorted(per.items(), key=lambda x: -x[1]):
            print(f"   {c:8d}  {text!r}")
    print("CHECK OK")


if __name__ == "__main__":
    args = sys.argv[1:]
    flags, names = [a for a in args if a.startswith("--")], [a for a in args if not a.startswith("--")]
    if flags == ["--smoke"]:
        smoke()
    elif "--check" in flags:
        check(names, base_text="--base" in flags)
    else:
        main(names, part=1 if "--sealed" in flags else 2 if "--vault" in flags else 0, engram_off_too="--engram-off" in flags)
