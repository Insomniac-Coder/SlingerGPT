"""GPU: the expert picker's scores in true 32-bit (findings [16]/[49], changed at the owner's word on 24 Nov), with
TF32 switched on for the program as research/lab.py does for training.

  1. the picker's weights for the chosen experts against a 64-bit reference: uncompiled and compiled (the same
     operation: the multiply routine with TF32 switched off around it when it runs) are right to 32-bit accuracy; the
     code before the change is shown beside them (TF32: about 3 digits)
  2. the experts picked against the 64-bit picks: they differ only for pieces whose 4th and 5th scores are closer
     than 32-bit numbers can tell apart
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (research/lab.py: memory cap, and TF32 on)
from common import arch  # noqa: E402

OLD = common.original("research_arch", grouped_mm="research_grouped_mm")


def main():
    assert torch.backends.cuda.matmul.allow_tf32, "this check must run with TF32 on, as training does"
    c = arch.Cfg(**{**arch.CONFIGS["1m"], "vocab": 512, "width": 384, "heads": 6, "ffn": 1184, "experts": 16, "expert_k": 4,
                    "modern": False, "rope": True, "qknorm": True, "swiglu": True})
    torch.manual_seed(0)
    blk = arch.Block(c).cuda()
    with torch.no_grad():
        blk.router.weight.normal_(0, 0.02)
        blk.expert_bias.copy_(torch.randn(16) * 0.01)
    x = torch.randn(16384, 384, device="cuda")
    s64 = torch.sigmoid(x.double() @ blk.router.weight.double().t())
    ranked = (s64 + blk.expert_bias.double()).sort(-1, descending=True).values
    margin = ranked[:, 3] - ranked[:, 4]                      # between the last expert picked and the first left out
    sel64 = (s64 + blk.expert_bias.double()).topk(4, -1).indices.sort(-1).values

    def weights64(sel):
        g = s64.gather(1, sel)
        return g / g.sum(-1, keepdim=True) * 4

    results = {}
    with torch.no_grad():
        for label, fn in (("uncompiled", lambda: arch.expert_choice(blk, x)), ("compiled", lambda: torch.compile(arch.expert_choice)(blk, x)),
                          ("code before the change", lambda: OLD.expert_choice(blk, x))):
            sel, g, _ = fn()
            err = float((g.double() - weights64(sel)).abs().max())
            other = (sel.sort(-1).values != sel64).any(-1)
            widest = float(margin[other].max()) if other.any() else 0.0
            results[label] = (err, int(other.sum()), widest)
            print(f"{label:24s}: weights of the chosen experts off the 64-bit reference by at most {err:.1e}; pieces with other experts "
                  f"than the 64-bit picks: {int(other.sum())} of {len(x)} (their 64-bit margin at most {widest:.1e})")
    assert torch.backends.cuda.matmul.allow_tf32, "the uncompiled path must leave the program's TF32 switch as it found it"
    for label in ("uncompiled", "compiled"):
        err, n, widest = results[label]
        assert err < 5e-6 and widest < 1e-6, (label, results[label])       # 32-bit accuracy; only true ties flip
    assert results["code before the change"][0] > 20 * max(results["uncompiled"][0], results["compiled"][0])   # (the old error was real)
    print("picker OK")


if __name__ == "__main__":
    main()
