"""CPU check of the training-data fix (28 Nov, facts_inline): fact documents written inside rows of ordinary text.
1. Every row keeps its ordinary text except where whole fact documents were written, 2 or 3 per row, never overlapping.
2. Sightings: over a run's worth of rows the most-shown facts are seen about as often as in today's runs (about 166).
3. The old path (no facts_inline) is unchanged: FactSource.next still gives rows made of fact documents only.
    python -P work/scratch/tools/check_facts_inline_cpu.py"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\Code_secondary\llm-demo\research\nls")
import facts  # noqa: E402

t0 = time.time()
src = facts.FactSource("bpe4096", ctx=1024, seed=1)
print(f"built in {time.time() - t0:.0f} s: {len(src.docs):,} documents per pass, "
      f"{np.mean([len(d[2]) for d in src.docs]):.1f} pieces each on average, longest {max(len(d[2]) for d in src.docs)}")

# 1. one batch: ordinary text marked as -1 so every written piece can be found
chunk = torch.full((32, 1025), -1, dtype=torch.int64)
start = src.cursor
src.sprinkle(chunk, 2.07)
docs = src.docs[start:src.cursor]
written = (chunk >= 0).sum(1)
assert sum(len(d[2]) for d in docs) == int(written.sum()), "documents overlap or were cut"
k = 0
for r in range(32):
    row = chunk[r].numpy()
    runs = np.flatnonzero(np.diff(np.concatenate(([0], (row >= 0).astype(int), [0]))))
    spans = list(zip(runs[::2], runs[1::2]))
    n = 0
    for a, b in spans:           # each written stretch is one or more whole documents in order
        while a < b:
            t = docs[k][2]
            assert np.array_equal(row[a:a + len(t)], t), f"row {r}: document {k} not whole"
            a, k, n = a + len(t), k + 1, n + 1
    assert n in (2, 3), f"row {r}: {n} documents"
    assert (row < 0).sum() > 800, f"row {r}: ordinary text mostly kept"
print(f"1. OK: 32 rows, {k} whole documents ({k / 32:.2f} a row), {int(written.sum()) / (32 * 1025):.1%} of the pieces are facts")

# 2. sightings over 2,000 updates of 32 rows, scaled to the 8,000 of a run
seen0 = src.seen.copy()
t0 = time.time()
c = torch.zeros(32, 1025, dtype=torch.int64)
for _ in range(2000):
    src.sprinkle(c, 2.07)
lv = src.f.level[: src.seen.shape[0]]
per = {L: 4 * float((src.seen - seen0)[lv == L].mean()) for L in facts.LEVELS}
print(f"2. sightings per fact over 8,000 updates (from 2,000 in {time.time() - t0:.0f} s): "
      + ", ".join(f"level {L}: {v:.1f}" for L, v in per.items()))
assert 160 <= per[100] <= 172, f"level 100 should be seen about 166 times, got {per[100]:.1f}"

# 3. the old path is unchanged
w = facts.FactSource("bpe4096", ctx=1024, seed=1).next(4)
assert w.shape == (4, 1025) and w.min() >= 0 and w.max() < 4096
print("3. OK: rows of fact documents only, as before, when facts_inline is off")
print("ALL OK")
