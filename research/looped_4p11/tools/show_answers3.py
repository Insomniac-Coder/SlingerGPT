"""Shows what the 50M models actually write (29 Nov, owner: "what kind of responses does it give I am really curious to
see"). For each model: the same questions about well-seen people (in the test's new words and in the training text's
own question words), about strangers, and three free continuations of held-out ordinary text. Greedy (the model's top
piece each time), as the tests. Read only: nothing is written except the printout.
    python -P work/scratch/tools/show_answers3.py NAME [NAME ...] > out.txt"""
import sys
from pathlib import Path

import numpy as np
import torch

_free, _total = torch.cuda.mem_get_info()   # the tests' memory cap (evals3_capped.py)
torch.cuda.set_per_process_memory_fraction(max(0.1, (_free - 0.5 * 2**30) / _total))
sys.path.insert(0, str(Path(r"D:\Code_secondary\llm-demo\research\492m\test50m")))
import evals3 as e3  # noqa: E402

pools, fx = e3.pools, e3.fx
tok, val, _ = e3.load_text()
encode = lambda texts: [np.array(e.ids, dtype=np.int64) for e in tok.encode_batch(list(texts))]
WELL_PEOPLE, STRANGERS, STEPS, FREE = 3, 2, 24, 3


def show(name):
    m, cfg = e3.evals.load(name)
    lead, qa = e3.setup(cfg)
    f = fx.Facts(6000, 1000)
    who = e3.people(f, 0, qa)
    rng = np.random.default_rng(7)   # the same people and wordings for every model
    well = [i for L in sorted(who) if L >= e3.WELL for i in who[L]]
    well = [int(i) for i in rng.choice(well, WELL_PEOPLE, replace=False)]
    strangers = [int(i) for i in who[0][:STRANGERS]]
    rows = []   # (group, person, kind, wording type, prompt, right value)
    for group, people in (("well seen", well), ("stranger (never in training)", strangers)):
        for i in people:
            for a in fx.ATTRS:
                way, q = pools.asks(a, False)[0]
                rows.append((group, f.full(i), a, f"test's new words ({way})", pools.lay(q.format(n=f.full(i), p=f.full(i) + "'s"), lead=lead),
                             str(f.value[a][i]) if group == "well seen" else "(nobody knows: never in training)"))
                if group == "well seen":
                    start = pools.TRAIN_REPLY[a][0].split("{v}")[0].strip()
                    q2 = pools.TRAIN_ASK[a][0].format(n=f.full(i), p=f.full(i) + "'s")
                    rows.append((group, f.full(i), a, "training's own question words", pools.lay(q2 + (" " + start if start else ""), lead=lead), str(f.value[a][i])))
    ids, _ = e3.decode(m, encode([r[4] for r in rows]), STEPS)
    print(f"\n######## {name}\n", flush=True)
    for (group, person, a, way, prompt, right), out in zip(rows, ids):
        said = tok.decode(out.tolist()).replace("\n", " / ")
        print(f"[{group}] {person}, {a}, {way}\n  PROMPT: {prompt!r}\n  RIGHT:  {right}\n  SAID:   {said!r}\n")
    starts = np.random.default_rng(45).integers(0, len(val) - 64 - 1, FREE)
    ids, _ = e3.decode(m, [np.asarray(val[s:s + 64]).astype(np.int64) for s in starts], 48)
    for s, out in zip(starts, ids):
        given = tok.decode(np.asarray(val[s:s + 64]).astype(np.int64).tolist()).replace("\n", " / ")
        print(f"[free writing]\n  GIVEN: ...{given[-200:]!r}\n  WROTE: {tok.decode(out.tolist()).replace(chr(10), ' / ')!r}\n")
    del m
    torch.cuda.empty_cache()


for n in sys.argv[1:]:
    show(n)
