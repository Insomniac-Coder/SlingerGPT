"""CPU: the attention gate's start (finding [11], changed at the owner's word on 24 Nov): every gate starts at
exactly 1 (its weights at 0), and nothing else about a fresh model changed.

  1. run B's full-size loop model, fresh: all 26 gate matrices are 0, so every gate is exactly 1 for any input
  2. against the code before the fixes, same seed: every other starting value of the plain model is bit for bit the
     same (the gate is zeroed after the start-value step, which still draws the same random numbers)
  3. a small model with run B's options: loop growing's copies keep the gates at 0; one training update gives every
     gate a non-zero gradient and moves it away from 1
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import arch  # noqa: E402

OLD = common.original("research_arch", grouped_mm="research_grouped_mm")


def gates(model, x):
    """Every layer's gate, 2 x sigmoid(x W), for inputs x (rows, width)."""
    return torch.stack([2 * torch.sigmoid(blk.ogate(x)) for blk in model.blocks])


def main():
    torch.set_num_threads(4)
    # 1. the full-size model of run B
    model = common.build(common.plan("B"), device="cpu")
    weights = [blk.ogate.weight for blk in model.blocks]
    g = gates(model, torch.randn(64, model.c.width) * 3)
    print(f"1. run B's model, fresh: {len(weights)} gate matrices, largest |weight| {max(float(w.abs().max()) for w in weights):.1e}; "
          f"gates between {float(g.min()):.6f} and {float(g.max()):.6f}")
    assert len(weights) == 26 and all(float(w.abs().max()) == 0 for w in weights) and float(g.min()) == 1 == float(g.max())

    # 2. the same seed in the old and the new code (the plain model with run B's layer options)
    kw = {**arch.CONFIGS["1m"], "layers": 4, "width": 384, "heads": 6, "kv_heads": 3, "ffn": 1184, "vocab": 4096, "attn_gate": True,
          "experts": 16, "expert_k": 4, "modern": False, "rope": True, "qknorm": True, "swiglu": True}
    torch.manual_seed(5)
    new = arch.GPT(arch.Cfg(**kw))
    torch.manual_seed(5)
    old = OLD.GPT(OLD.Cfg(**kw))
    differ = [n for (n, p), (_, q) in zip(new.named_parameters(), old.named_parameters()) if not torch.equal(p, q)]
    old_gate = max(float(b.ogate.weight.abs().max()) for b in old.blocks)
    print(f"2. same seed, old and new code: {sum(1 for _ in new.parameters())} parameters, differing: {differ} "
          f"(old code's gate weights up to {old_gate:.3f}, new code's 0)")
    assert differ == [f"blocks.{i}.ogate.weight" for i in range(4)] and old_gate > 0.01

    # 3. a small loop model: copies while growing, then one training update with all loops on
    cfg = common.plan("B", small=True)
    model = common.build(cfg, device="cpu")
    opts = common.optimizers(model, cfg)
    x = torch.randint(0, 4096, (4, cfg["ctx"] + 1), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        model.before_step(x, 0, 0.1)    # 1 loop on: the others are copied from it
    still = all(float(blk.ogate.weight.abs().max()) == 0 for blk in model.blocks)
    with torch.no_grad():
        model.before_step(x, 1, 0.8)    # all 4 loops on
    for o in opts:
        for g_ in o.param_groups:
            g_["lr"] = g_["base_lr"] * model.group_lr_factor(g_, 0.5)
    loss, _ = model.loss(x[:, :-1], x[:, 1:])
    loss.backward()
    grads = [float(blk.ogate.weight.grad.abs().max()) for blk in model.blocks]
    for o in opts:
        o.step()
    moved = [float(blk.ogate.weight.abs().max()) for blk in model.blocks]
    g = gates(model, torch.randn(64, model.c.width))
    print(f"3. small model: gates still 0 after loop growing's copies: {still}; after one update: smallest gate gradient {min(grads):.1e}, "
          f"smallest largest-weight {min(moved):.1e}, gates now between {float(g.min()):.4f} and {float(g.max()):.4f}")
    assert still and min(grads) > 0 and min(moved) > 0 and float(g.min()) < 1 < float(g.max())
    print("gate start OK")


if __name__ == "__main__":
    main()
