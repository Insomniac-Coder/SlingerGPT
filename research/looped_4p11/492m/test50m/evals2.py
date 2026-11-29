"""New tests for the 50M models (27 Nov, owner: "make the tests better, make them good so that we can judge things").
Run on a saved model, no training. The old tests (evals.py, and the facts quiz at the end of training) are unchanged.

1. far-back (does the model read what is in front of it):
   16 made-up names whose spelling never occurs in the training text (each starts with its own piece, and the model
   picks by that first piece). Every filler text is used 16 times, once with each name planted, so a model that
   always gives the same name scores exactly 1 in 16 (6.25%); only reading scores above that. 4 ways of planting
   and asking. Fillers are held-out book text with none of the 16 first pieces in them. Distances 100, 400, 900.
   50 fillers x 16 names x 4 wordings = 3,200 questions per distance.
2. facts: the same 6,000 made-up people as training (facts.Facts), the same people asked as the old quiz. 4 new
   wordings per kind of fact (none used in training; none ends in the words that came right before a value in
   training), plus the old training wording. The 15 wrong answers: for book, books of people seen as often (for
   never-seen people, of other never-seen people), so a familiar title cannot win; for town, year and job, drawn
   evenly from all values. The same 16 answers for every wording.
3. made-up answers (from the 4 new wordings): confidence on never-seen people (the top answer's share of the 16);
   the share of never-seen questions with more than 50% on one answer ("confident made-up answers"); and seen vs
   never seen counted only on the questions about people seen 50+ times that it got right.
4. note in front (does a lookup make an answer worse): each question (the first new wording) asked with no note, a
   right note ("X was born in V."), a wrong note (the same with the first wrong answer); and the same three with 100
   pieces of held-out book text between the note and the question. "Made worse": right without the note, wrong with
   the right note.
5. Engram off (only with --engram-off): each model with an Engram also scored with the Engram's addition switched off.

Scoring runs compiled, as evals.py, in three fixed shapes (SHAPES). Every question's 16 scores are saved:
evals2_q/NAME[_engram_off].npz; the summary goes to evals2.jsonl.

    python -P research/492m/test50m/evals2.py NAME [NAME ...]
    EVAL_CPU=1 python -P research/492m/test50m/evals2.py --smoke      (CPU: a tiny untrained model, small counts)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evals  # noqa: E402  (load(), the paths, the GPU/CPU switch)
import arch  # noqa: E402
import facts as fx  # noqa: E402  research/nls/facts.py (evals put research/nls on the path)

ROOT, DEV = evals.ROOT, evals.DEV
NAMES = [" Absora", " Lucelo", " Janelo", " Engelo", " Decelo", " Britelo", " Consora", " Intelo", " Jeselo", " Monelo",
         " Angimar", " Germelo", " Contelo", " Congelo", " Secelo", " Studelo"]
PLANT = [(" Remember this: the secret name is{x}.", ". The secret name is"),
         (" Note that the guest was called{x}.", ". The guest was called"),
         (" The password for the door is{x}.", ". The password for the door is"),
         (" Her old friend was named{x}.", ". Her old friend was named")]
DIST, FILLERS = (100, 400, 900), 50
NEW = {   # 4 new wordings per kind; the value comes last
    "town": ("The place where {n} was born is", "In which town was {n} born? The answer is", "{n}, birthplace:",
             "The town where {n} was born is"),
    "year": ("The birth year of {n} is", "In which year was {n} born? The answer is", "{n}, year of birth:",
             "The year when {n} was born is"),
    "job": ("By profession, {n} was a", "What did {n} do for a living? {n} was a", "{n}, occupation:",
            "The trade that {n} followed was that of a"),
    "book": ("The most famous work of {n} is", "Which book did {n} write? The answer is", "{n}, best-known book:",
             "The book that {n} is remembered for is"),
}
NOTE = {"town": "{n} was born in {v}.", "year": "{n} was born in {v}.", "job": "{n} worked as a {v}.", "book": "{n} wrote {v}."}
NOTE_LEVELS, NOTE_PEOPLE, NOTE_UNSEEN, NOTE_GAP = (4, 16, 30, 100), 100, 200, 100


def check_wordings():
    """No new wording is a training wording, and none ends in the two words that came right before a value in training."""
    for attr, forms in NEW.items():
        ends = set()
        for t in fx.TRAIN[attr][0] + fx.TRAIN[attr][1]:
            before = t.split("{v}")[0].replace("{n}", "").replace("{p}", "").split()
            if len(before) >= 2:
                ends.add(" ".join(before[-2:]))
        for w in forms:
            assert " ".join(w.replace("{n}", "X").split()[-2:]) not in ends, (attr, w)


# ---- scoring helpers ----
# Scoring runs compiled, as evals.py and the facts quiz do: torch.compile builds a program per shape (most of a minute
# each), so every call comes in one fixed shape (rows, width), the same for every model: what fills up a row comes
# after its scored pieces, and a piece never sees what comes after it; the rows that fill up the last batch are thrown
# away. Far-back: (16, 1024), the shape of evals.py; facts and the short note questions (no gap): (1024, 32), as the
# facts sequences are at most 33 pieces; the note questions with a gap: (256, 160).
SHAPES = {"far": (16, 1024), "short": (1024, 32), "long": (256, 160)}


@torch.no_grad()
def value_scores(m, seqs, spans, shapes=(SHAPES["short"], SHAPES["long"])):
    """Each sequence's score: the sum of the log-probabilities of its pieces from position spans[k] on. Each sequence
    goes into the first shape it fits."""
    lens = np.array([len(s) for s in seqs])
    fits = np.array([next(j for j, (_, w) in enumerate(shapes) if L <= w + 1) for L in lens])
    out = np.zeros(len(seqs))
    for j, (rows, width) in enumerate(shapes):
        idx = np.flatnonzero(fits == j)
        if not len(idx):
            continue
        x = np.zeros((len(idx), width + 1), dtype=np.int32)
        want = np.zeros((len(idx), width), dtype=np.float32)
        for r, k in enumerate(idx):
            x[r, : lens[k]] = seqs[k]
            want[r, spans[k] - 1: lens[k] - 1] = 1   # positions whose next piece is part of the value
        got = []
        for at in range(0, len(idx), rows):
            fill = np.arange(at, at + rows).clip(max=len(idx) - 1)   # the last batch: its last row again
            xb = torch.from_numpy(x[fill].astype(np.int64)).to(DEV)
            wb = torch.from_numpy(want[fill]).to(DEV)
            got.append((m.next_logprobs(xb[:, :-1], xb[:, 1:]).float() * wb).sum(1))
        out[idx] = torch.cat(got)[: len(idx)].double().cpu().numpy()
    return out


@torch.no_grad()
def last_scores(m, seqs, cand, shape=SHAPES["far"]):
    """Each sequence's log-probabilities of the pieces `cand` right after its last piece: (len(seqs), len(cand))."""
    rows, width = shape
    lens = np.array([len(s) for s in seqs])
    assert lens.max() <= width
    x = np.zeros((len(seqs), width), dtype=np.int64)
    for r, s in enumerate(seqs):
        x[r, : len(s)] = s
    out = []
    for at in range(0, len(seqs), rows):
        fill = np.arange(at, at + rows).clip(max=len(seqs) - 1)
        h = m.feats(torch.from_numpy(x[fill]).to(DEV))
        last = h[torch.arange(rows, device=DEV), torch.from_numpy(lens[fill] - 1).to(DEV)]
        out.append(F.log_softmax(m.head(last).float(), -1)[:, cand])
    return torch.cat(out)[: len(seqs)].double().cpu().numpy()


def among(s):
    """Scores (..., 16) -> log-probabilities among the 16."""
    return s - np.logaddexp.reduce(s, axis=-1, keepdims=True)


# ---- 1. far-back ----
def far_items(tok, val, fillers=FILLERS):
    first = [tok.encode(n).ids[0] for n in NAMES]
    assert len(set(first)) == len(NAMES)
    bad = np.zeros(65536, bool)
    bad[first] = True
    items = []   # (distance, wording, filler, name, ids)
    for d in DIST:
        rng = np.random.default_rng(200 + d)
        got = []
        while len(got) < fillers:
            s = int(rng.integers(0, len(val) - d - 1))
            piece = val[s:s + d].astype(np.int64)
            if not bad[piece].any():
                got.append(piece.tolist())
        for w, (plant, ask) in enumerate(PLANT):
            ask_ids = tok.encode(ask).ids
            for f, piece in enumerate(got):
                for n, name in enumerate(NAMES):
                    lead = tok.encode(plant.format(x=name)).ids
                    assert first[n] in lead   # the name keeps its first piece inside the sentence
                    ids = lead + piece + ask_ids
                    assert len(ids) <= 1024
                    items.append((d, w, f, n, ids))
    return items, first


def far_back(m, tok, val, fillers=FILLERS):
    items, first = far_items(tok, val, fillers)
    sc = among(last_scores(m, [it[4] for it in items], first))
    d = np.array([it[0] for it in items]); w = np.array([it[1] for it in items]); ans = np.array([it[3] for it in items])
    right = sc.argmax(1) == ans
    lp = sc[np.arange(len(ans)), ans]
    out = {}
    for dd in DIST:
        k = d == dd
        out[str(dd)] = {"right": round(float(right[k].mean()), 4), "logp_among_16": round(float(lp[k].mean()), 4),
                        "right by wording": [round(float(right[k & (w == i)].mean()), 4) for i in range(len(PLANT))],
                        "questions": int(k.sum())}
    return out, {"far_scores": sc.astype(np.float32), "far_meta": np.array([it[:4] for it in items], dtype=np.int32)}


# ---- 2-3. facts and made-up answers ----
def people(f, per_cell=150, unseen=500):
    """The people the old quiz asks (FactSource.items draws them first, with seed 5)."""
    rng = np.random.default_rng(5)
    out = []
    for lv in fx.LEVELS:
        for g in range(3):
            pool = np.flatnonzero((f.level == lv) & (f.group == g))
            out += list(rng.choice(pool, min(per_cell, len(pool)), replace=False))
    out += list(rng.choice(np.arange(f.shown, len(f.names)), min(unseen, len(f.names) - f.shown), replace=False))
    return [int(i) for i in out]


def candidates(f, who):
    """The same 16 answers (right one first) for every wording: {(person, attr): [values]}."""
    rng = np.random.default_rng(11)
    years = [str(y) for y in range(1700, 2000)]
    by_level = {lv: np.flatnonzero(f.level == lv) for lv in (0,) + fx.LEVELS}
    out = {}
    for i in who:
        for attr in fx.ATTRS:
            right = str(f.value[attr][i])
            if attr == "book":
                pool = [str(f.value["book"][j]) for j in rng.choice(by_level[int(f.level[i])], 40) if j != i]
            else:
                pool = [str(v) for v in rng.choice(sorted(set(map(str, f.value[attr]))) if attr != "year" else years, 40)]
            others = [v for v in dict.fromkeys(pool) if v != right][:15]
            assert len(others) == 15, (i, attr)
            out[(i, attr)] = [right] + others
    return out


def facts_test(m, encode, f, who, cands):
    """Forward questions: 4 new wordings + the old training wording, every one with its 16 answers."""
    asks = []   # (person, attr, wording index 0-3 new / 4 training, prompt)
    for i in who:
        for attr in fx.ATTRS:
            for wi, w in enumerate(NEW[attr] + (fx.EVAL_FAMILIAR[attr],)):
                asks.append((i, attr, wi, w.format(n=f.full(i))))
    prompts = encode([" " + a[3] for a in asks])
    seqs = encode([" " + a[3] + " " + c for a in asks for c in cands[(a[0], a[1])]])
    spans = [len(p) for p in prompts for _ in range(16)]
    sc = among(value_scores(m, seqs, spans).reshape(len(asks), 16))
    lv = np.array([int(f.level[a[0]]) for a in asks]); wi = np.array([a[2] for a in asks])
    attr = np.array([a[1] for a in asks])
    hit = sc.argmax(1) == 0
    share = np.exp(sc.max(1))
    out = {}
    for L in (0,) + fx.LEVELS:
        k = (lv == L) & (wi < 4)
        key = "never seen" if L == 0 else f"level {L}"
        out[key] = {"right": round(float(hit[k].mean()), 4), "logp_among_16": round(float(sc[k, 0].mean()), 4),
                    "by kind": {a: round(float(hit[k & (attr == a)].mean()), 4) for a in fx.ATTRS},
                    "by wording": [round(float(hit[(lv == L) & (wi == j)].mean()), 4) for j in range(4)],
                    "training wording": round(float(hit[(lv == L) & (wi == 4)].mean()), 4)}
    new = wi < 4
    never = new & (lv == 0)
    seen_right = new & (lv >= 30) & hit
    a, b = share[seen_right], share[never]
    made = {"confidence never seen": round(float(b.mean()), 4),
            "confident made-up answers (over 50% on one answer)": round(float((b > 0.5).mean()), 4),
            "confidence seen 30+ and right": round(float(a.mean()), 4) if len(a) else None,
            "seen vs never seen, right answers only": round(float((a[:, None] > b[None, :]).mean()
                                                                  + 0.5 * (a[:, None] == b[None, :]).mean()), 4) if len(a) else None}
    meta = np.array([(a_[0], fx.ATTRS.index(a_[1]), a_[2]) for a_ in asks], dtype=np.int32)
    return out, made, {"facts_scores": sc.astype(np.float32), "facts_meta": meta}


# ---- 4. note in front ----
def note_test(m, tok, encode, f, cands, val):
    rng = np.random.default_rng(13)
    who = []
    for L in NOTE_LEVELS:
        who += [int(i) for i in rng.choice(np.flatnonzero(f.level == L), NOTE_PEOPLE, replace=False)]
    who += [int(i) for i in rng.choice(np.arange(f.shown, len(f.names)), NOTE_UNSEEN, replace=False)]
    conds = ("no note", "right note", "wrong note", "gap only", "right note + gap", "wrong note + gap")
    asks = []   # (person, attr, cond, prefix ids, prompt)
    for i in who:
        for attr in fx.ATTRS:
            c = cands.get((i, attr)) or candidates(f, [i])[(i, attr)]
            cands[(i, attr)] = c
            s = int(rng.integers(0, len(val) - NOTE_GAP - 1))
            gap = val[s:s + NOTE_GAP].astype(np.int64).tolist()
            right = tok.encode(" " + NOTE[attr].format(n=f.full(i), v=c[0])).ids
            wrong = tok.encode(" " + NOTE[attr].format(n=f.full(i), v=c[1])).ids
            prompt = NEW[attr][0].format(n=f.full(i))
            for ci, pre in enumerate(([], right, wrong, gap, right + gap, wrong + gap)):
                asks.append((i, attr, ci, pre, prompt))
    joint = encode([" " + a[4] + " " + c for a in asks for c in cands[(a[0], a[1])]])
    plen = [len(p) for p in encode([" " + a[4] for a in asks])]
    seqs, spans, k = [], [], 0
    for a, pl in zip(asks, plen):
        pre = np.asarray(a[3], dtype=np.int32)
        for _ in range(16):
            seqs.append(np.concatenate((pre, joint[k]))); spans.append(len(pre) + pl); k += 1
    sc = among(value_scores(m, seqs, spans).reshape(len(asks), 16))
    pick = sc.argmax(1).reshape(len(asks) // 6, 6)   # (question, condition)
    lv = np.array([int(f.level[a[0]]) for a in asks[::6]])
    hit = pick == 0
    out = {}
    for name, k in (("seen (7-166 sightings)", lv >= 4), ("never seen", lv == 0), ("all", lv >= 0)):
        if k.sum() == 0:
            continue
        h, p = hit[k], pick[k]
        out[name] = {"right": {c: round(float(h[:, j].mean()), 4) for j, c in enumerate(conds)},
                     "made worse by a right note": round(float((h[:, 0] & ~h[:, 1]).mean()), 4),
                     "made worse by a right note + gap": round(float((h[:, 3] & ~h[:, 4]).mean()), 4),
                     "follows a wrong note": round(float((p[:, 2] == 1).mean()), 4),
                     "follows a wrong note + gap": round(float((p[:, 5] == 1).mean()), 4)}
    meta = np.array([(a[0], fx.ATTRS.index(a[1]), a[2]) for a in asks], dtype=np.int32)
    return out, {"note_scores": sc.astype(np.float32), "note_meta": meta}


# ---- running ----
def engram_off(m):
    """Switch the Engram's addition off: every Engram returns its input unchanged."""
    mods = [mod for mod in m.modules() if isinstance(mod, arch.Engram)]
    for mod in mods:
        mod.forward = lambda x, idx: x
    return len(mods)


def score(m, tok, val, label, fillers=FILLERS, per_cell=150, unseen=500):
    t0 = time.time()
    encode = lambda texts: [np.array(e.ids, dtype=np.int32) for e in tok.encode_batch(texts)]   # arrays: a million lists of ints would need ~1 GB
    f = fx.Facts(6000, 1000)   # the training run's people (FactSource's defaults)
    who = people(f, per_cell, unseen)
    cands = candidates(f, who)
    fb, q1 = far_back(m, tok, val, fillers)
    t1 = time.time()
    fa, made, q2 = facts_test(m, encode, f, who, cands)
    t2 = time.time()
    nt, q3 = note_test(m, tok, encode, f, cands, val)
    t3 = time.time()
    r = {"name": label, "far_back": fb, "facts": fa, "made_up": made, "note": nt,
         "seconds": {"far_back": round(t1 - t0), "facts": round(t2 - t1), "note": round(t3 - t2)}}
    return r, {**q1, **q2, **q3}


def main(names, engram_off_too=False):
    from tokenizers import Tokenizer
    check_wordings()
    tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    val = np.memmap(ROOT / "data" / "pieces1g" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    (HERE / "evals2_q").mkdir(exist_ok=True)
    for name in names:
        for off in (False, True) if engram_off_too else (False,):   # (27 Nov, owner: Engram off only when asked for)
            m, cfg = evals.load(name)   # compiled scoring, as evals.py (the programs are built on the first call)
            if off and not engram_off(m):
                del m
                break
            label = name + ("_engram_off" if off else "")
            r, q = score(m, tok, val, label)
            r["engram"] = bool(cfg.get("engram")); r["engram_off"] = off
            print(json.dumps(r), flush=True)
            with (HERE / "evals2.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            np.savez_compressed(HERE / "evals2_q" / f"{label}.npz", **q)
            del m
            if DEV == "cuda":
                torch.cuda.empty_cache()


def smoke():
    """CPU: a tiny untrained model scores near chance everywhere; the wording check passes; a model that always
    gives the same name scores exactly 1 in 16 on far-back."""
    from tokenizers import Tokenizer
    import base
    check_wordings()
    tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    val = np.memmap(ROOT / "data" / "pieces1g" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    torch.manual_seed(0)
    m = base.make(base.Model, "1m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,)).eval()
    assert engram_off(base.make(base.Model, "1m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True,
                                engram=(1,))) == 1
    global DIST, NOTE_PEOPLE, NOTE_UNSEEN
    DIST, NOTE_PEOPLE, NOTE_UNSEEN = (100, 400), 5, 10
    r, q = score(m, tok, val, "smoke", fillers=2, per_cell=3, unseen=20)
    print(json.dumps(r, indent=1))
    items, first = far_items(tok, val, 2)
    const = np.zeros((len(items), 16)); const[:, 3] = 1.0   # always the 4th name
    assert abs((const.argmax(1) == np.array([it[3] for it in items])).mean() - 1 / 16) < 1e-9
    assert q["facts_scores"].shape[1] == 16 and q["far_scores"].shape[1] == 16 and q["note_scores"].shape[1] == 16
    print("SMOKE OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        smoke()
    else:   # --engram-off: also score each Engram model with the Engram switched off
        main([a for a in sys.argv[1:] if a != "--engram-off"], engram_off_too="--engram-off" in sys.argv[1:])
