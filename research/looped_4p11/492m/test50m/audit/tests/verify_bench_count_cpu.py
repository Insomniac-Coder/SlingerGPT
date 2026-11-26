"""CPU (verifier, 25 Nov): the cloud benchmark's count of useful maths (bench_cloud.maths_per_piece), which its
TFLOP/s figures come from.

  1. without document masks the count is what it was: a piece looks at (window + 1) / 2 pieces on average, in a
     local layer at no more than the look-back (the closed form the count used before, kept here to compare)
  2. with documents masked, attention is counted inside each document only (hand-made documents)
  3. on the benchmark's own long-document segment (16,384 pieces, a document end every 3,000 pieces on average) the
     old count, which took every piece as looking back over the whole window, overstated the maths: by how much, for
     the 500M plan and for the 50M run B model that fixes.md section 15 reports at 56.6 TFLOP/s
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import arch  # noqa: E402

spec = importlib.util.spec_from_file_location("bench_cloud", common.ROOT / "research" / "492m" / "bench_cloud.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def old_count(c, stored, loops, window):
    """bench_cloud.maths_per_piece as it was before 25 Nov."""
    w, hd = c.width, c.width // c.heads
    kv = c.kv_heads or c.heads
    feed = 6 * w * (c.ffn // c.experts * c.expert_k if c.experts else c.ffn)
    total = 2 * w * c.vocab
    for i in [0] + list(range(1, 1 + stored * loops)) + [c.layers - 1]:
        look = c.local_window if c.local_window and i not in c.global_layers else 0
        seen = (window + 1) / 2 if not look or window <= look else (look * (look + 1) / 2 + (window - look) * look) / window
        total += 2 * w * (w + 2 * kv * hd) + 2 * w * w + 4 * w * seen + feed
    return total


def config(path):
    cfg = json.loads(path.read_text())[0]["config"]
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    return arch.Cfg(**{**arch.CONFIGS["1m"], "vocab": 4096, **{k: v for k, v in cfg.items() if k in fields}}), cfg["args"]["stored"]


def main():
    plans = {"500M plan": config(common.ROOT / "research" / "492m" / "bench_500m.json"), "50M run B": config(common.TEST50 / "run_B.json")}
    worst = 0.0
    for c, stored in plans.values():
        for window in (1024, 2048, 4096, 16384):
            for loops in (1, 2, 3, 4):
                x = torch.randint(1, c.vocab, (2, window))
                new = bench.maths_per_piece(c, stored, loops, bench.pieces_behind(x, False))
                worst = max(worst, abs(new / old_count(c, stored, loops, window) - 1))
    print(f"1. no document masks, both plans, 4 windows x 1-4 loops: the count against the closed form it replaced: largest gap {worst:.1e}")
    assert worst < 1e-6
    x = torch.tensor([[5, 5, 0, 5, 5, 5, 0, 5, 0, 0, 5, 5]])
    behind = bench.pieces_behind(x, True)
    assert behind.tolist() == [[1, 2, 3, 1, 2, 3, 4, 1, 2, 1, 1, 2]], behind
    assert bench.pieces_behind(x, False).tolist() == [list(range(1, 13))]
    doc = arch.document_mask(x, 0, 0)[0, 0]                       # the mask itself: allowed pieces per piece
    assert doc.sum(1).tolist() == behind[0].tolist() and arch.document_mask(x, 2, 0)[0, 0].sum(1).tolist() == behind[0].clamp(max=2).tolist()
    print("2. hand-made documents: pieces counted per piece = the pieces arch.document_mask lets it look at (all the way back, and look-back 2)")
    torch.manual_seed(0)
    for name, (c, stored) in plans.items():
        x = torch.randint(1, c.vocab, (64, 16384))
        x[torch.rand(x.shape) < 1 / 3000] = 0                     # as bench_cloud's long-document segment
        behind = bench.pieces_behind(x, True)
        over = old_count(c, stored, 4, 16384) / bench.maths_per_piece(c, stored, 4, behind)
        print(f"3. {name}, 16,384 window, documents masked: a piece looks at {float(behind.float().mean()):,.0f} pieces of its document on average "
              f"(the old count took 8,192); the old count overstated the maths {over:.2f} times" + (f": 56.6 TFLOP/s was really {56.6 / over:.1f}" if "run B" in name else ""))
        assert over > 1.2
    print("benchmark count OK")


if __name__ == "__main__":
    main()
