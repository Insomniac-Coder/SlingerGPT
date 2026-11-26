"""Extra scores for the 50M test models (24 Nov), run on a saved model after its training run (GPU, short):

  near/far loss: held-out book text in 1,024-piece windows, loss per piece averaged over the first 256 positions
                 ("near": a local layer that looks back 256 sees as much as a global one) and over positions 256-1,023
                 ("far": local layers cannot see the start of the window)
  far-back quiz: "Remember this: the secret name is X." then D pieces of held-out book text, then ". The secret name
                 is" and the model picks among 16 one-piece names (chance 6.25%). D = 100 (inside a 256 look-back),
                 400 and 900 (beyond it). 300 questions per distance; the same questions for every model.

Scoring runs compiled (25 Nov), both scores through one compiled program (batches of 16 windows of 1,024 pieces).
16-bit rounding falls differently there than in the uncompiled passes of before: the losses move by about 1e-4, and
of the 300 picks at a distance a few between two names that close change (audit/fixes.md, section 28).

    python -P research/492m/test50m/evals.py NAME [NAME ...]      (models/NAME.pt; results appended to evals.jsonl)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
for p in ("research", "research/nls", "research/nls/mech"):
    sys.path.insert(0, str(ROOT / p))
if not os.environ.get("EVAL_CPU"):   # (the CPU smoke test must not touch the GPU: a run may be training on it)
    import lab  # noqa: E402,F401  the GPU memory cap, and the folder the runs keep their compiled programs in
import arch  # noqa: E402
import base  # noqa: E402
import loopslot5  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent
NAMES = [" Sam", " Tom", " Anna", " Jack", " Lucy", " Ben", " Max", " Lily", " Jane", " John", " Mary", " James",
         " Ann", " Bob", " Joe", " Tim"]
DIST = (100, 400, 900)
QUESTIONS = 300
NEAR = 256
DEV = "cpu" if os.environ.get("EVAL_CPU") else "cuda"   # EVAL_CPU=1: CPU smoke test while the GPU trains


def load(name):
    ck = torch.load(ROOT / "models" / f"{name}.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=cfg.get("ctx", 256), modern=False, engram=tuple(cfg.get("engram") or ()), vocab=4096,   # 26 Nov: the run's own Engram
              **{k: v for k, v in cfg.items() if k in fields and k != "context"})
    if cfg.get("mech"):   # a looped run (loopslot5), as before
        m = base.make(loopslot5.Model, "1m", device="cpu", **kw, **{k: v for k, v in cfg["args"].items() if k != "fast_muon"},
                      fast_muon=cfg["args"].get("fast_muon", False))
    else:   # 26 Nov: a plain run (the pico-style 50M), the harness's base.Model, as nls_lab builds it
        m = base.make(base.Model, "1m", device="cpu", **kw, **cfg.get("args", {}))
    m.load_state_dict(ck["model"])
    m = m.to(DEV).eval()
    if DEV == "cuda" and cfg.get("compiled", True):   # the training harness's switch (nls_lab): with it, scoring
        m.compiled_features = torch.compile(m.features)   # runs compiled (base.Model.compile_scoring)
    return m, cfg


@torch.no_grad()
def near_far(m, val):
    rng = np.random.default_rng(7)
    starts = rng.integers(0, len(val) - 1026, 256)
    tot = torch.zeros(1024, device=DEV)
    for i in range(0, len(starts), 16):
        w = torch.from_numpy(np.stack([val[s:s + 1025].astype(np.int64) for s in starts[i:i + 16]])).to(DEV)
        tot += m.loss(w[:, :-1], w[:, 1:])[1].sum(0)
    per_pos = tot / len(starts)
    return round(float(per_pos[:NEAR].mean()), 4), round(float(per_pos[NEAR:].mean()), 4)


@torch.no_grad()
def far_scores(m, val, tok, d):
    """The far-back quiz at distance d: each question's log-probabilities of the 16 names, (questions, 16), and the
    number of the right name."""
    lead = tok.encode(" Remember this: the secret name is").ids
    ask = tok.encode(". The secret name is").ids
    dot = tok.encode(".").ids
    cand = [tok.encode(n).ids[0] for n in NAMES]
    length = len(lead) + 1 + len(dot) + d + len(ask)   # every question at one distance is this long
    rng = np.random.default_rng(100 + d)
    # 16 questions per pass. Compiled scoring builds a program per shape, so there they come as rows of whole
    # 1,024-piece windows, the shape near_far has: what fills up a row comes after its question, and a piece never
    # sees what comes after it. The rows that fill up the last pass are thrown away.
    x = np.zeros((-(-QUESTIONS // 16) * 16, 1024 if m.scores_compiled() else length), dtype=np.int64)
    ans = np.zeros(QUESTIONS, dtype=np.int64)
    for q in range(QUESTIONS):   # drawn in this order (the name, then the place in the text), as from the start
        ans[q] = rng.integers(0, len(NAMES))
        s = int(rng.integers(0, len(val) - d - 1))
        x[q, :length] = lead + [cand[ans[q]]] + dot + val[s:s + d].astype(np.int64).tolist() + ask
    x = torch.from_numpy(x).to(DEV)
    last = torch.cat([m.feats(x[at:at + 16])[:, length - 1] for at in range(0, len(x), 16)])[:QUESTIONS]
    return F.log_softmax(m.head(last).float(), -1)[:, cand].double().cpu(), ans


def far_back(m, val, tok):
    out = {}
    for d in DIST:
        sc, ans = far_scores(m, val, tok, d)
        right = (sc.argmax(1).numpy() == ans).mean()
        logp = (sc[np.arange(QUESTIONS), ans] - torch.logsumexp(sc, 1)).mean()
        out[str(d)] = {"right": round(float(right), 4), "logp_among_16": round(float(logp), 4)}
    return out


def main(names):
    tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    val = np.memmap(ROOT / "data" / "pieces1g" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    for name in names:
        m, cfg = load(name)
        near, far = near_far(m, val)
        fb = far_back(m, val, tok)
        r = {"name": name, "near_loss": near, "far_loss": far, "far_back": fb}
        print(json.dumps(r))
        with (HERE / "evals.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
