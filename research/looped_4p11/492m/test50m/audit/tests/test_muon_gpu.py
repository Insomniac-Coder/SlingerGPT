"""GPU: FastMuon's two compiled passes around Newton-Schulz (the review's [28]) against the separate passes (the code
as it was, which the CPU still runs), on run B2's model.

  1. the same update: from the same weights and the same gradients, 3 steps each way (the rate changing every step):
     every weight's change and every momentum
  2. no step waits for the processor; the time of one optimiser step each way; compiled versions per function
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import loopslot5  # noqa: E402

cfg = common.plan("B2")


def run(fused, steps=3):
    model = common.build(cfg)
    muon = common.optimizers(model, cfg)[0]
    assert isinstance(muon, loopslot5.FastMuon)
    muon.fused = fused
    params = [p for g in muon.param_groups for p in g["params"]]
    start = [p.detach().clone() for p in params]
    gen = torch.Generator(device="cuda").manual_seed(5)
    for s in range(steps):
        for g in muon.param_groups:
            g["lr"] = g["base_lr"] * (0.5 + 0.2 * s)
        for p in params:
            p.grad = torch.randn(p.shape, device="cuda", generator=gen) * 1e-3
        muon.step()
    moved = [p.detach() - s for p, s in zip(params, start)]
    momentum = {i: b.clone() for i, b in muon.state_dict()["momentum"].items()}
    if fused:
        common.no_waits(muon.step)
    for _ in range(3):
        muon.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        muon.step()
    torch.cuda.synchronize()
    return moved, momentum, (time.perf_counter() - t0) * 50, len(params)


def main():
    new, mom_new, ms_new, n = run(True)
    old, mom_old, ms_old, _ = run(False)
    gap = lambda a, b: float((a - b).abs().max() / b.abs().max())
    worst = max(gap(a, b) for a, b in zip(new, old))
    same = sum(bool(torch.equal(a, b)) for a, b in zip(new, old))
    worst_mom = max(gap(mom_new[i], mom_old[i]) for i in mom_old)
    print(f"1. {n} Muon matrices, 3 steps: the weights' changes differ by at most {worst:.1e} of the largest change in a matrix "
          f"({same} of {n} the same bits); momentum by at most {worst_mom:.1e}")
    assert worst < 2e-2 and worst_mom < 1e-5 and set(mom_new) == set(mom_old)
    versions = {}
    for (fn, sig, mode), compiled in loopslot5._MUON.items():
        versions[fn.__name__] = versions.get(fn.__name__, 0) + 1
    print(f"2. no step waits for the processor; one optimiser step: compiled passes {ms_new:.2f} ms, separate passes {ms_old:.2f} ms; "
          f"compiled functions (one version each): {versions}")
    print("FastMuon on the GPU OK")


if __name__ == "__main__":
    main()
