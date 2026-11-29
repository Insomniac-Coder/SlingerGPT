"""CPU check of the new 50M fact text (research/nls/pools.py, research/nls/mech/facts2.py). No GPU, a few minutes.
    python -P work/scratch/tools/check_facts2_cpu.py
1. The training pool and the test pool share nothing (pools.check, with the word-piece list), and the rule refuses
   planted leaks of every kind.
2. The plan is exact: every shown fact is written SEEN[level] times; no never-shown person; questions only about
   practice people; a restating belongs to its own fact and is never a question; a surname stands alone only if
   nobody else has it; with the defaults there is no question and no restating.
3. Rows: 1,025 pieces; every item whole, with a blank line or a line break in front of it (or at the row's start);
   without the items a row is one unbroken stretch of the ordinary text; a row is cut into pieces exactly as its own
   text would be cut (so a test built from text sees the same pieces).
4. A quarter of a run on the real text: sightings by level, share of pieces, rows that start with an item, how many
   blank lines are followed by a fact item, the time to build a batch.
5. No 5-piece run of a test wording in any item; how many there are in the ordinary text (reported, not a failure).
6. The old paths are unchanged."""
import random
import re
import sys
import time

import numpy as np
from tokenizers import Tokenizer

ROOT = r"D:\Code_secondary\llm-demo"
sys.path.insert(0, ROOT + r"\research\nls")
sys.path.insert(0, ROOT + r"\research\nls\mech")
import facts  # noqa: E402
import facts2  # noqa: E402
import pools  # noqa: E402

tok = Tokenizer.from_file(ROOT + r"\data\pieces\bpe4096\tokenizer.json")
enc = facts.tokenizer("bpe4096")
base = np.memmap(ROOT + r"\data\pieces1g\bpe4096\train.bin", dtype=np.uint16, mode="r")
L = 1025

# 1
n_train, n_test = pools.check(enc)
plants = (("a test wording copied into training", lambda: pools.TRAIN_SAY["town"][1].append("The birth town of {n} is {v}.")),
          ("a training sentence as a test passage", lambda: pools.TEST_TOLD["town"].append("{n} was born in {v}.")),
          ("a record line in training", lambda: pools.TRAIN_MULTI["town year"].append("Name: {n}. Town: {town}. Born: {year}.")),
          ("a word kept for the tests in training", lambda: pools.TRAIN_SAY["job"][0].append("{n} chose the profession of {v}.")),
          ("a practice question with a test question's words", lambda: pools.TRAIN_ASK["town"].append("Where was {n} born?")),
          ("a training cue before the value in a test", lambda: pools.TEST_ASK["job"]["said"].append("In those years {n} worked as a")),
          ("a passage that repeats a question's words", lambda: pools.TEST_TOLD["town"].append("People say the birth town of {n} is {v}.")),
          ("a far-back question with a planting sentence's word", lambda: pools.TEST_FAR["ask"].append(". And the {t} was called")),
          ("5 word pieces only", lambda: (pools.TRAIN_OPEN.append("As it was and as it is,"), pools.TEST_ASK["town"]["said"].append("As it was and as it is, {n} is from"))))
for what, plant in plants:
    lists = (pools.TRAIN_SAY["town"][1], pools.TEST_TOLD["town"], pools.TRAIN_MULTI["town year"], pools.TRAIN_SAY["job"][0], pools.TRAIN_ASK["town"],
             pools.TEST_ASK["job"]["said"], pools.TEST_FAR["ask"], pools.TRAIN_OPEN, pools.TEST_ASK["town"]["said"])
    keep = [list(x) for x in lists]
    plant()
    caught = pools.clashes(enc)
    for x, was in zip(lists, keep):
        x[:] = was
    assert caught, "the leak rule did not catch: " + what
assert not pools.clashes(enc)
print(f"1. OK: {n_train:,} training sentence shapes, {n_test} test wordings, nothing shared; {len(plants)} planted leaks all caught", flush=True)

# 2
t0 = time.time()
src = facts2.Source("bpe4096", ctx=1024, seed=1, qa=0.25, again=0.3)
print(f"   built in {time.time() - t0:.0f} s: {len(src.items):,} items in {len(src.units):,} units, "
      f"{sum(map(len, src.items)) / 1e6:.2f}M pieces, {src.rate:.2f} items a row", flush=True)
f = src.f
texts, owner, units = src.write(random.Random(5), 0.25, 0.3)
plan = np.zeros((len(f.names), 4), dtype=np.int64)
for i, kinds in owner:
    plan[i, kinds] += 1
want = np.array([facts2.SEEN.get(int(v), 0) for v in f.level])
assert (plan == want[:, None]).all(), "a fact is not written exactly SEEN[level] times"
assert plan[f.shown:].sum() == 0, "a never-shown person is in the text"
asks = ["?" in t for t in texts]
assert any(asks) and not any(a and pools.half(i) == 0 for a, (i, _) in zip(asks, owner)), "a question about a test person"
pairs = [u for u in units if len(u) == 2]
assert pairs and all(owner[a][0] == owner[b][0] and set(owner[b][1]) <= set(owner[a][1]) and not asks[b] for a, b in pairs)
assert all(t.startswith(pools.LEAD) and t[len(pools.LEAD)] != " " and t[-1] != " " and "\n" not in t and "{" not in t
           for t in texts), "an item is not laid out as plain sentences"
shared = [(t, i) for t, (i, _) in zip(texts, owner) if not src.alone[i]]
assert shared and not any(re.search(r"\b%s\b" % re.escape(f.names[i][1]), t.replace(f.full(i), "")) for t, i in shared), \
    "a surname alone that somebody else has too"
plain = facts2.Source("bpe4096", ctx=1024, seed=1, shown=600, unseen=100, rows=25_600)   # the default: no questions, no restating
t_plain, _, u_plain = plain.write(random.Random(5), 0.0, 0.0)
assert not any("?" in t for t in t_plain) and all(len(u) == 1 for u in u_plain)
print(f"2. OK: {len(texts):,} items; every fact written exactly as planned; {sum(asks):,} question items, all about practice "
      f"people; {len(pairs):,} restatings; surnames alone only where nobody shares them ({sum(src.alone)} of {len(src.alone)} people); "
      f"with the defaults no question and no restating", flush=True)
for t in random.Random(0).sample(texts, 8):
    print("      " + t)

# 3. on text cut in one go (the big file has a seam every megabyte, where a word can be cut in two)
text = tok.decode(base[:400_000].astype(np.int64).tolist())
text = text[text.index("\n\n") + 2:]
clean = np.asarray(tok.encode(text).ids, dtype=np.uint16)
at = np.random.default_rng(3).integers(0, len(clean) - L - facts2.EXTRA, 256)
rows = src.rows(256, clean, at)
assert rows.shape == (256, L) and rows.min() >= 0 and rows.max() < 4096
n_items = n_lead = n_line = n_same = 0
for r in range(256):
    row, rest, done = rows[r], [], 0
    for pos, j, front in src.placed[r]:                # in reading order
        t = src.items[j]
        sep = (None, src.sep1, src.sep)[front]
        start = pos - (0 if front == 0 else len(sep))
        assert np.array_equal(row[pos:pos + len(t)], t[:max(0, L - pos)]), "an item is not written whole"
        assert (front == 0) == (pos == 0), "only a row's first item has nothing in front of it"
        assert front == 0 or pos >= L or np.array_equal(row[start:pos], sep), "no blank line or line break in front of an item"
        rest.append(row[done:start])
        done = pos + len(t)
        n_items, n_lead, n_line = n_items + 1, n_lead + (front == 0), n_line + (front == 1)
    rest = np.concatenate(rest + [row[done:]])
    w = clean[at[r]:at[r] + L + facts2.EXTRA].astype(np.int64)
    assert any(np.array_equal(w[k:k + len(rest)], rest) for k in range(facts2.EXTRA + 1)), "the ordinary text is broken"
    cuts = [(p - 1, p + 1) for p in range(1, L) if row[p - 1] == src.nl and row[p] == src.nl]   # blank lines: (first piece, after)
    if len(src.two) == 1:
        cuts += [(p, p + 1) for p in range(L) if row[p] == src.two[0]]
    if len(cuts) >= 2:   # from the first blank line's end to the last one's start: whole paragraphs and whole items
        span = row[min(cuts)[1]:max(cuts)[0]].tolist()
        assert tok.encode(tok.decode(span)).ids == span, "a row is not cut the way its own text is cut"
        n_same += 1
assert n_items > 300 and n_lead > 10 and n_line > 60
print(f"3. OK: 256 rows, {n_items} items ({n_lead} at a row's start, {n_line} on the next line), all whole and with the right break "
      f"in front; the ordinary text unbroken; {n_same} rows cut exactly as their own text", flush=True)

# 4. a quarter of a run on the real text, with the defaults
src = facts2.Source("bpe4096", ctx=1024, seed=2)
t0 = time.time()
for _ in range(2001):
    src.rows(32, base)
e = src.evaluate()
print(f"4. 64,032 rows in {time.time() - t0:.0f} s ({(time.time() - t0) / 2001 * 1000:.1f} ms a batch): {e}")
got = {v: 4 * e[f"sightings level {v}"] for v in facts.LEVELS}
print("   sightings in a whole run: " + ", ".join(f"level {v}: {got[v]:.1f} (plan {facts2.SEEN[v]})" for v in facts.LEVELS))
assert 156 <= got[100] <= 168 and 45 <= got[30] <= 51 and 24 <= got[16] <= 28, got
assert 0.05 <= e["share of pieces in fact items"] <= 0.08 and 0.08 <= e["rows that start with an item"] <= 0.12, e
assert 0.14 <= e["blank lines followed by a fact item"] <= 0.22 and 0.28 <= e["items on the next line, of all items inside a row"] <= 0.36, e
assert src.seen[src.f.shown:].sum() == 0 and 0.24 <= e["the plan was read this many times"] <= 0.26, e

# 5
runs = pools.piece_runs([t for _, t, _ in pools.test_frames()], enc)
bar = np.zeros(5, dtype=np.int32)
flat = np.concatenate([np.concatenate((t, bar)) for t in src.items])
hits = {}
for a in range(0, len(flat), 2_000_000):   # in parts: little memory
    for g, c in pools.scan(flat[a:a + 2_000_004], runs).items():
        hits[g] = hits.get(g, 0) + c
assert not hits, "a 5-piece run of a test wording is in the fact text: " + ", ".join(repr(tok.decode(list(g))) for g in hits)
in_base = pools.scan(np.asarray(base[:5_000_000]), runs)
print(f"5. OK: none of the {len(runs)} five-piece runs kept for the tests is in the {len(src.items):,} items; in 5M pieces of "
      f"ordinary text: {sum(in_base.values())} (everyday English, reported only): "
      + ", ".join(f"{tok.decode(list(g))!r} x{c}" for g, c in sorted(in_base.items(), key=lambda x: -x[1])[:6]))

# 6
w = facts.FactSource("bpe4096", ctx=1024, seed=1).next(4)
assert w.shape == (4, L) and w.min() >= 0 and w.max() < 4096
print("6. OK: the old fact rows (\"mix\": {\"facts\": 0.1}) are built as before")
print("ALL OK")
