"""Extra scores for the 50M test models (24 Nov), run on a saved model after its training run (GPU, short):

  near/far loss: held-out book text in 1,024-piece windows, loss per piece averaged over the first 256 positions
                 ("near": a local layer that looks back 256 sees as much as a global one) and over positions 256-1,023
                 ("far": local layers cannot see the start of the window)
  far-back quiz: "Remember this: the secret name is X." then D pieces of held-out book text, then ". The secret name
                 is" and the model picks among 16 one-piece names (chance 6.25%). D = 100 (inside a 256 look-back),
                 400 and 900 (beyond it). 300 questions per distance; the same questions for every model.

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
    kw = dict(context=cfg.get("ctx", 256), modern=False, engram=(), vocab=4096,
              **{k: v for k, v in cfg.items() if k in fields and k != "context"})
    m = base.make(loopslot5.Model, "1m", device="cpu", **kw, **{k: v for k, v in cfg["args"].items() if k != "fast_muon"},
                  fast_muon=cfg["args"].get("fast_muon", False))
    m.load_state_dict(ck["model"])
    return m.to(DEV).eval(), cfg


@torch.no_grad()
def logits(m, idx):
    return m.head(m.features(idx)).float()


@torch.no_grad()
def near_far(m, val):
    rng = np.random.default_rng(7)
    starts = rng.integers(0, len(val) - 1026, 256)
    tot = torch.zeros(1024, device=DEV)
    for i in range(0, len(starts), 16):
        w = torch.from_numpy(np.stack([val[s:s + 1025].astype(np.int64) for s in starts[i:i + 16]])).to(DEV)
        per = F.cross_entropy(logits(m, w[:, :-1]).flatten(0, 1), w[:, 1:].flatten(), reduction="none").view(-1, 1024)
        tot += per.sum(0)
    per_pos = tot / len(starts)
    return round(float(per_pos[:NEAR].mean()), 4), round(float(per_pos[NEAR:].mean()), 4)


@torch.no_grad()
def far_back(m, val, tok):
    lead = tok.encode(" Remember this: the secret name is").ids
    ask = tok.encode(". The secret name is").ids
    dot = tok.encode(".").ids
    cand = torch.tensor([tok.encode(n).ids[0] for n in NAMES], device=DEV)
    out = {}
    for d in DIST:
        rng = np.random.default_rng(100 + d)
        right, logp = 0, 0.0
        for q in range(QUESTIONS):
            ans = int(rng.integers(0, len(NAMES)))
            s = int(rng.integers(0, len(val) - d - 1))
            seq = lead + [int(cand[ans])] + dot + val[s:s + d].astype(np.int64).tolist() + ask
            sc = F.log_softmax(logits(m, torch.tensor([seq], device=DEV))[0, -1], -1)[cand]
            right += int(sc.argmax()) == ans
            logp += float(sc[ans] - torch.logsumexp(sc, 0))
        out[str(d)] = {"right": round(right / QUESTIONS, 4), "logp_among_16": round(logp / QUESTIONS, 4)}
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
