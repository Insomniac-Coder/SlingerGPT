"""CPU: small changes that must give exactly the same results.

  1. finding [46]: the facts source draws its filler words by index (research/nls/facts.py): the same documents, in
     the same order, from the same random stream as before, and faster
  2. finding [39]: mixed-in windows written into the batch before its copy to the card: the same batch
  3. finding [32]: FastMuon's momentum is saved and loaded: a continued optimiser makes the same updates as one that
     was never stopped (a fresh one does not)
  4. finding [40]: the facts quiz tokenises its prompts and candidates in two calls: for a model that does not score
     compiled, the same summary as the original file's quiz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import facts  # noqa: E402

OLD_FACTS = common.original("research_nls_facts")
OLD_FACTS.ROOT = facts.ROOT   # (the old file looks for the tokenizer relative to its own folder)


def main():
    # 1. two deals each (the second is the one that used to stop training mid-run)
    t0 = time.time()
    new = facts.FactSource("bpe4096", 1024, seed=1)
    new._deal()
    t_new = time.time() - t0
    t0 = time.time()
    old = OLD_FACTS.FactSource("bpe4096", 1024, seed=1)
    old._deal()
    t_old = time.time() - t0
    same = len(new.docs) == len(old.docs) and all(a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2]) for a, b in zip(new.docs, old.docs))
    stream = new.rng.bit_generator.state == old.rng.bit_generator.state
    windows = np.array_equal(new.next(64), old.next(64)) and np.array_equal(new.seen, old.seen)
    print(f"1. facts source, 2 deals of {len(new.docs):,} documents: identical documents {same}, same random stream afterwards {stream}, "
          f"same windows {windows}; time {t_old:.1f} s -> {t_new:.1f} s")
    assert same and stream and windows

    # 2. the harness's two ways of mixing windows into a batch
    rng = np.random.default_rng(0)
    chunk = torch.from_numpy(rng.integers(0, 4096, (32, 1025)))
    rows = np.flatnonzero(rng.random(32) < 0.1)
    w = torch.from_numpy(rng.integers(0, 4096, (len(rows), 1025)))
    before = chunk.clone()
    x, y = before[:, :-1], before[:, 1:]
    x[torch.from_numpy(rows)], y[torch.from_numpy(rows)] = w[:, :-1], w[:, 1:]          # as before: after the copy
    after = chunk.clone()
    after[rows] = w                                                                      # now: before the copy
    print(f"2. {len(rows)} mixed-in windows: the same batch either way: {torch.equal(before, after)}")
    assert len(rows) and torch.equal(before, after)

    # 3. FastMuon continued from its saved state
    torch.set_num_threads(4)
    cfg = common.plan("B", small=True)
    models = [common.build(cfg, device="cpu") for _ in range(3)]          # never stopped, continued, fresh optimiser
    muons = [common.optimizers(m, cfg)[0] for m in models]
    assert all(type(o).__name__ == "FastMuon" for o in muons)
    gen = torch.Generator().manual_seed(0)

    def step(which, on):
        """The same random gradients for the given optimisers; loops >= on have none (as while the loops grow)."""
        grads = {}
        for i in which:
            for (n, p), (_, p0) in zip(models[i].named_parameters(), models[which[0]].named_parameters()):
                off = n.startswith("loop_d") and int(n[-1]) >= on
                if p0 not in grads:
                    grads[p0] = None if off else torch.randn(p0.shape, generator=gen) * 0.01
                p.grad = None if grads[p0] is None else grads[p0].clone()
            muons[i].step()

    for on in (1, 2, 2):
        step([0, 1], on)
    state = muons[1].state_dict()
    models[1], models[2] = common.build(cfg, device="cpu"), common.build(cfg, device="cpu")
    for m in models[1:]:
        m.load_state_dict(models[0].state_dict())
    muons[1], muons[2] = common.optimizers(models[1], cfg)[0], common.optimizers(models[2], cfg)[0]
    muons[1].load_state_dict(state)
    for on in (2, 3, 4):
        step([0, 1, 2], on)
    gap = lambda a, b: max(float((p - q).abs().max()) for p, q in zip(a.parameters(), b.parameters()))
    print(f"3. FastMuon, 3 updates, saved, 3 more (loops switching on): continued against never stopped {gap(models[0], models[1]):.1e}; "
          f"a fresh optimiser instead {gap(models[0], models[2]):.1e}; momentum entries saved {len(state['momentum'])}")
    assert gap(models[0], models[1]) == 0 and gap(models[0], models[2]) > 0

    # 4. the facts quiz, the original file's and today's, on every 20th item
    quiz = [f.FactSource("bpe4096", 64, shown=600, unseen=100) for f in (OLD_FACTS, facts)]
    for q in quiz:
        some = q.items()[::20]
        q.items = lambda some=some: some
    was, now = (json.dumps(q.evaluate(models[0], "cpu")) for q in quiz)
    print(f"4. facts quiz, {len(quiz[0].items())} items on the small model: the original file's summary and today's are the same: {was == now}")
    assert was == now and len(quiz[0].items()) > 100
    print("small changes OK")


if __name__ == "__main__":
    main()
