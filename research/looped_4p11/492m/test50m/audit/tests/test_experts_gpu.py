"""GPU: the experts' feed-forward part after findings [0]/[12] (each piece's weight on the down multiply's input, its k
results added up inside the multiply), [1] (row widths in memory a multiple of 16), [8]/[15] (8-bit sort keys), at
the 50M test model's expert width (74) and the 500M's (248).

  1. output and gradients (input, up, up bias, down, down bias, picker) against the CPU one-expert-at-a-time version in
     32-bit, and the same for the code before the fixes: the new gaps must not be larger
  2. new against old directly; the same experts picked, the same loads counted
  3. the masked version (every expert computed, unchosen scaled by 0) against the sparse one
  4. compiled against uncompiled; no step waits for the processor; time and memory of one layer, old and new
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import arch  # noqa: E402

OLD = common.original("research_arch", grouped_mm="research_grouped_mm")
NAMES = ("input", "up", "up bias", "down", "down bias", "picker")


def block(module, w, ffn, device="cuda"):
    c = module.Cfg(**{**module.CONFIGS["1m"], "vocab": 512, "width": w, "heads": w // 64, "ffn": ffn, "experts": 16,
                      "expert_k": 4, "modern": False, "rope": True, "qknorm": True, "swiglu": True})
    torch.manual_seed(0)
    blk = module.Block(c)
    for p in blk.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return blk.to(device)


def run(module, blk, x, fn=None):
    """experts_ffn forward and backward: output, the six gradients, the experts picked per piece, the loads."""
    picks = []
    choose = module.expert_choice
    module.expert_choice = lambda b, xx: (lambda out: (picks.append(out[0].sort(-1).values), out)[1])(choose(b, xx))
    blk.expert_load.zero_()
    xi = x.clone().requires_grad_(True)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            y = (fn or module.experts_ffn)(blk, xi, blk.up.weight, blk.up.bias, blk.down.weight, blk.down.bias)
        grads = torch.autograd.grad(y.float().square().sum(), [xi, blk.up.weight, blk.up.bias, blk.down.weight, blk.down.bias, blk.router.weight])
    finally:
        module.expert_choice = choose
    return y.float().cpu(), [g.float().cpu() for g in grads], picks[0].cpu(), blk.expert_load.clone().cpu()


def gap(a, b):
    return float((a - b).abs().max() / b.abs().max())


def main():
    torch.backends.cuda.matmul.allow_tf32 = False   # the picker in true 32-bit on both sides, so the same experts are picked
    for w, ffn in ((384, 1184), (512, 16 * 248)):
        x = torch.randn(4, 256, w, generator=torch.Generator().manual_seed(1))
        ref = run(arch, block(arch, w, ffn, "cpu"), x)
        new = run(arch, block(arch, w, ffn), x.cuda())
        old = run(OLD, block(OLD, w, ffn), x.cuda())
        g_new, g_old = [gap(a, b) for a, b in zip(new[1], ref[1])], [gap(a, b) for a, b in zip(old[1], ref[1])]
        print(f"1. expert width {ffn // 16}, GPU 16-bit against CPU 32-bit: output new {gap(new[0], ref[0]):.1e} (old {gap(old[0], ref[0]):.1e}); "
              "gradients " + ", ".join(f"{n} {a:.1e} ({b:.1e})" for n, a, b in zip(NAMES, g_new, g_old)))
        assert gap(new[0], ref[0]) < 3e-2 and max(g_new) < 5e-2
        assert gap(new[0], ref[0]) <= 1.5 * gap(old[0], ref[0]) and all(a <= 1.5 * b + 1e-4 for a, b in zip(g_new, g_old))
        same_picks = torch.equal(new[2], old[2]) and torch.equal(new[2], ref[2])
        print(f"2. new against old: output {gap(new[0], old[0]):.1e}, gradients " + ", ".join(f"{n} {gap(a, b):.1e}" for n, a, b in zip(NAMES, new[1], old[1]))
              + f"; same experts picked: {same_picks}, same loads: {torch.equal(new[3], old[3])}")
        assert same_picks and torch.equal(new[3], old[3]) and torch.equal(new[3], ref[3]) and gap(new[0], old[0]) < 3e-2
        blk = block(arch, w, ffn)
        masked = run(arch, blk, x.cuda(), fn=arch.experts_masked)
        print(f"3. masked against sparse on the GPU: output {gap(masked[0], new[0]):.1e}, gradients "
              + ", ".join(f"{n} {gap(a, b):.1e}" for n, a, b in zip(NAMES, masked[1], new[1])))
        assert gap(masked[0], new[0]) < 3e-2 and max(gap(a, b) for a, b in zip(masked[1], new[1])) < 5e-2
    torch.backends.cuda.matmul.allow_tf32 = True

    # 4. compiled against uncompiled, waits, time and memory at the 50M shapes (8 texts of 1,024 pieces)
    x = torch.randn(8, 1024, 384, device="cuda")
    blk = block(arch, 384, 1184)
    plain = run(arch, blk, x)
    compiled = run(arch, blk, x, fn=torch.compile(arch.experts_ffn))
    flips = int((plain[2] != compiled[2]).any(-1).sum())
    print(f"4. compiled against uncompiled: pieces with other experts {flips} of {plain[2].shape[0]}; output {gap(compiled[0], plain[0]):.1e}, "
          "gradients " + ", ".join(f"{n} {gap(a, b):.1e}" for n, a, b in zip(NAMES, compiled[1], plain[1])))
    assert flips <= 8 and gap(compiled[0], plain[0]) < 3e-2 and max(gap(a, b) for a, b in zip(compiled[1], plain[1])) < 5e-2

    def step(module, b):
        xi = x.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = module.experts_ffn(b, b.n2(xi), b.up.weight, b.up.bias, b.down.weight, b.down.bias)
        y.float().square().mean().backward()

    for label, module in (("old", OLD), ("new", arch)):
        b = block(module, 384, 1184)
        for _ in range(3):
            step(module, b)
        if module is arch:
            common.no_waits(lambda: step(arch, b))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(20):
            step(module, b)
        torch.cuda.synchronize()
        print(f"4. one layer, forward + backward, uncompiled, {label}: {(time.perf_counter() - t0) * 50:.2f} ms, "
              f"peak memory above the start {(torch.cuda.max_memory_allocated() - before) / 2**20:.0f} MB")
    print("   (the new code: no step waits for the processor)")
    print("experts on the GPU OK")


if __name__ == "__main__":
    main()
