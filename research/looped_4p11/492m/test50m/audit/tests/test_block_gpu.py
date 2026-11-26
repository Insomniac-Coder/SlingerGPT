"""GPU (and CPU): two changes to the compiled training pass that must give the same numbers.

  1. finding [14]: the attention gate's scores from the qkv multiply (loopslot.run_block) against a multiply of their
     own (the code before the fixes): a whole block's output and every gradient, on the CPU in 32-bit and on the GPU
     in 16-bit, dense and with experts
  2. findings [25]/[44]: output layer + score cap + loss compiled as one function (base.Model.head_loss) against the
     same function uncompiled: the loss at every position, the gradients, no waits, time and memory
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import loopslot  # noqa: E402

OLD = common.original("research_nls_mech_loopslot")


def block_pass(run_block, model, x):
    """Layer 2 (stored block 0, loop 1) forward and backward: output and the gradients of everything it uses."""
    blk = model.blocks[1]
    W = {n: model.loop_m[f"0_{n}"] + model.loop_d[f"0_{n}_0"] for n in loopslot.NAMES}
    xi = x.clone().requires_grad_(True)
    t = x.shape[1]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        y = run_block(blk, model.c, xi, model.cos[:t], model.sin[:t], W)
    wrt = [xi] + list(W.values()) + list(blk.parameters())
    return y.float(), torch.autograd.grad(y.float().square().mean(), wrt)


def worst(a, b):
    return max(float((x - y).abs().max() / y.abs().max().clamp_min(1e-30)) for x, y in zip(a, b))


def main():
    for name in ("A", "B"):
        for device, limit in (("cpu", 1e-5), ("cuda", 3e-2)):
            model = common.build(common.plan(name, small=True), device=device)
            with torch.no_grad():
                for blk in model.blocks:   # gates and pickers away from their starting values
                    blk.ogate.weight.normal_(0, 0.1)
            x = torch.randn(4, 64, 128, device=device)
            new, old = block_pass(loopslot.run_block, model, x), block_pass(OLD.run_block, model, x)
            out, grads = worst([new[0]], [old[0]]), worst(new[1], old[1])
            print(f"1. run {name} (small) on the {device}: a block with the gate in the qkv multiply against a gate multiply of its own: "
                  f"output {out:.1e}, {len(new[1])} gradients {grads:.1e} (largest gap / largest value)")
            assert out < limit and grads < limit * 3 and float(new[1][0].abs().max()) > 0

    # 2. the compiled head and loss, at run B's training shapes (16 texts of 1,024 pieces, 4,096 word pieces)
    model = common.build(common.plan("B"))
    h = torch.randn(16, 1024, 384, device="cuda").bfloat16().requires_grad_(True)
    y = torch.randint(0, 4096, (16, 1024), device="cuda")
    compiled = torch.compile(model.head_loss)

    def one(fn):
        model.zero_grad(set_to_none=True)
        h.grad = None
        per = fn(h, y)
        per.mean().backward()
        return per.detach(), [h.grad.float().clone(), model.out.weight.grad.clone(), model.out.bias.grad.clone()]

    plain, fused = one(model.head_loss), one(compiled)
    each = [worst([a], [b]) for a, b in zip(fused[1], plain[1])]
    print(f"2. head + score cap + loss, compiled against uncompiled: loss per position {float((plain[0] - fused[0]).abs().max()):.1e} "
          f"(mean loss {float(plain[0].mean()):.4f}); gradients (hidden states, output matrix, bias) " + ", ".join(f"{g:.1e}" for g in each)
          + " (they come out of 16-bit multiplies: one 16-bit step is 3.9e-03)")
    assert float((plain[0] - fused[0]).abs().max()) < 1e-4 and max(each) < 5e-3
    common.no_waits(lambda: one(compiled))
    for label, fn in (("uncompiled", model.head_loss), ("compiled", compiled)):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(10):
            one(fn)
        torch.cuda.synchronize()
        print(f"2. {label}: {(time.perf_counter() - t0) * 100:.1f} ms per chunk (forward + backward), peak memory above the start "
              f"{(torch.cuda.max_memory_allocated() - start) / 2**20:.0f} MB")
    print("   (compiled: no step waits for the processor)")
    print("block and head OK")


if __name__ == "__main__":
    main()
