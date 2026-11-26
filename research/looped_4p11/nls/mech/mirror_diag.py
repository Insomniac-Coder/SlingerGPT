"""Why Mirror Memory's stage-0 gate failed (17 Nov): reverse recall 68% at 1,000 facts, 9% at the gate's 20,000 facts
plus 200,000 noise pairs. Each line below changes one thing at the gate's load (d 256, sixth-power energy, tied):

    python -P research/nls/mech/mirror_diag.py        (GPU, a few minutes; results appended to logs/mirror_diag.jsonl)

  repro         the gate's own setting (expect about 9%)
  lr x3         learning rate 0.03 instead of 0.01 (under-trained?)
  train x3      every fact seen 300 times instead of 100 (under-trained?)
  no noise      the same facts without the noise pairs (is the noise what blurs it?)
  d64 x65k      four times the rows at a quarter of the width, same 4.2M weights (out of room?)
  d128 x32k     twice the rows at half the width, same 4.2M weights
  d256 x65k     four times the rows at full width, 16.8M weights (over the gate's budget; shows the trend only)
Each with its untied control, as the gate requires (tied reverse >= 40% and untied at most half of that).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror_gate as g  # noqa: E402

LOG = HERE.parent / "logs" / "mirror_diag.jsonl"
VARIANTS = [   # name, d, rows, lr, sightings, noise
    ("repro", 256, 16384, 1e-2, 100, True),
    ("lr x3", 256, 16384, 3e-2, 100, True),
    ("train x3", 256, 16384, 1e-2, 300, True),
    ("no noise", 256, 16384, 1e-2, 100, False),
    ("d64 x65k", 64, 65536, 1e-2, 100, True),
    ("d128 x32k", 128, 32768, 1e-2, 100, True),
    ("d256 x65k", 256, 65536, 1e-2, 100, True),
]

if __name__ == "__main__":
    assert torch.cuda.is_available()
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(max(0.1, (free - 0.5 * 2**30) / total))
    torch.backends.cuda.matmul.allow_tf32 = True
    seqs, n_names, n_titles = g.made_up(100_000, 100_000, 20_000)
    rng = np.random.default_rng(1)
    fxy, nxy = g.setup(20_000, 1, 200_000, n_names, n_titles, len(seqs), rng)
    sigs = {}
    for name, d, rows, lr, seen, noise in VARIANTS:
        if d not in sigs:
            sigs[d] = g.phrase_signatures(g.codes(4096, d), seqs).to("cuda")
        for tied in (True, False):
            while g.gpu_temp() >= 85:
                time.sleep(60)
            r = g.run(sigs[d], fxy, nxy if noise else np.zeros((0, 2), dtype=np.int64), d, rows, "sixth", tied, seen, "cuda", lr=lr)
            r = {"variant": name, "d": d, "rows": rows, "lr": lr, "sightings": seen, "noise": noise, "tied": tied, **r}
            print(f"{name:10} {'tied  ' if tied else 'untied'}: reverse {r['reverse']:.3f} forward {r['forward']:.3f} "
                  f"loss {r['final pair loss']:.3f} ({r['train seconds']:.0f} s, {r['weights M']}M weights)", flush=True)
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps({**r, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
