"""CPU: builds the 500M looped model of research/492m/bench_500m.json (as bench_cloud.py builds it, with rotary tables
for 16,384 pieces) and adds up the memory one GPU needs to train it, before any activations: weights, their
gradients, FastMuon's momentum, AdamW's two tables, and the rounding's buffers. One rounding step and one forward
pass on a 64-piece text check that the configuration runs.

    python -P dry_500m_cpu.py
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import arch, base, loopslot5  # noqa: E402

GB = 2 ** 30


def main():
    cfg = json.loads((common.ROOT / "research" / "492m" / "bench_500m.json").read_text())[0]["config"]
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=16384, modern=False, engram=(1,) if cfg.get("engram") else (), vocab=4096)
    kw.update({k: v for k, v in cfg.items() if k in fields})
    torch.manual_seed(1)
    model = base.make(loopslot5.Model, "1m", device="cpu", **kw, **cfg["args"])
    opts = model.make_optimizers("muon", cfg["lr"])
    params = sum(p.numel() for p in model.parameters())
    stored = sum(p.numel() for p in model.loop_m.values())
    muon = sum(p.numel() for g in opts[0].param_groups for p in g["params"])
    adam = sum(p.numel() for g in opts[1].param_groups for p in g["params"])
    buffers = {}
    for n, b in model.named_buffers():
        kind = n.split("_")[0] if n.split("_")[0] in ("fix", "w16", "exc", "wlev", "alpha") else "other"
        buffers[kind] = buffers.get(kind, 0) + b.numel() * b.element_size()
    need = {"trained numbers (32-bit)": params * 4, "their gradients": params * 4, "FastMuon momentum": muon * 4,
            "AdamW's two tables": adam * 8, **{f"buffers: {k}": v for k, v in sorted(buffers.items())}}
    print(f"{params / 1e6:.1f}M trained numbers; {stored / 1e6:.1f}M stored 4+11 slots x 4 loops; rotary tables {tuple(model.cos.shape)}")
    for k, v in need.items():
        print(f"   {k:28s} {v / GB:6.2f} GB")
    print(f"   {'total before activations':28s} {sum(need.values()) / GB:6.2f} GB per GPU")
    x = torch.randint(1, model.c.vocab, (1, 65))
    with torch.no_grad():
        model.before_step(x[:, :-1], 1, 0.9)
    loss, _ = model.loss(x[:, :-1], x[:, 1:])
    print(f"one rounding step and one forward pass on the CPU: loss {float(loss):.3f} (4 loops on: {model.loops_on == 4})")
    assert torch.isfinite(loss) and model.loops_on == 4
    print("500M dry run OK")


if __name__ == "__main__":
    main()
