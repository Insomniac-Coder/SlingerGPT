"""SlingerGPT nano's 4-bit (NVFP4) conversion and multiply at its own sizes (2 Dec 2026): the checks of
research/nvfp4_train.py's self-check, run at the shapes the nano's 20 middle layers use (width 768: qkv 2,304 x 768,
o 768 x 768, SwiGLU up 3,968 x 768, down 768 x 1,984; 1,984 = 62 x 32 had never been run) instead of the 53M's.

    python -P research/nano/check_nvfp4_nano.py [ROWS]        ROWS = positions per multiply (default 16,384)

Needs torchao for the reference converter (torch214 on the laptop lacks it: append the user's site-packages last, as for
research/nvfp4_train.py's self-check). On the server (sm_100) run it once before the first training: the FP4 multiply
there is another card's cuBLAS code."""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nvfp4_train as N  # noqa: E402
from torchao.prototype.mx_formats.nvfp4_tensor import nvfp4_quantize, per_tensor_amax_to_scale  # noqa: E402
from torchao.prototype.mx_formats.utils import to_blocked  # noqa: E402

SHAPES = {"qkv": (2304, 768), "o": (768, 768), "up": (3968, 768), "down": (768, 1984)}   # (out, in), as F.linear
M = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
dev = "cuda"


def ref(x):   # torchao's reference converter, swizzled as cuBLAS reads it (as the self-check)
    s, q = nvfp4_quantize(x, 16, per_tensor_amax_to_scale(x.abs().amax()))
    return q.view(torch.uint8), to_blocked(s.view(x.shape[0], -1)).view(torch.uint8)


def deq(q, s, g, R, C):   # NVFP4 back to fp32 (the self-check's helper)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=q.device)
    v = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).flatten(1)
    r = torch.arange(R, device=q.device)[:, None]
    c = torch.arange(C // 16, device=q.device)[None, :]
    ri = r % 128
    off = ((r // 128) * (-(-(C // 16) // 4)) + c // 4) * 512 + (ri % 32) * 16 + (ri // 32) * 4 + c % 4
    return v * s.view(N.F8).float()[off].repeat_interleave(16, 1) * g


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def bench(fn, n=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t) / n


torch.manual_seed(0)
N.prepare(dev)
print(f"NVFP4 at SlingerGPT nano's sizes, {M:,} positions, {torch.cuda.get_device_name()}")
for name, (n, k) in SHAPES.items():
    print(f"{name} {n} x {k}:")
    w = torch.randn(n, k, device=dev) * 0.03
    # 1. the converter against torchao, bit for bit: the weight's forward copy, its transposed copy (input gradient),
    #    an input and an output gradient of the multiply
    for label, t in (("weight", w), ("weight transposed", w.t().contiguous()),
                     ("input", torch.randn(M, k, device=dev, dtype=torch.bfloat16)),
                     ("output gradient", torch.randn(M, n, device=dev, dtype=torch.bfloat16) * 1e-3)):
        q, s, g = N.quant(t)
        rq, rs = ref(t)
        same = torch.equal(q, rq) and torch.equal(s[:rs.numel()], rs) and not s[rs.numel():].any()
        print(f"  converter vs torchao, {label} {tuple(t.shape)}: {'bit for bit' if same else 'DIFFERENT'}")
        assert same
    # 2. the model converts each stored matrix's 4 loops in one call (loopslot5._nvfp4): the same as one by one
    T = torch.randn(4, n, k, device=dev) * 0.03
    T[2] *= 7   # its own multiplier per loop
    for t in (T, T.transpose(1, 2).contiguous()):
        q3, s3, g3 = N.quant(t)
        same = all(torch.equal(a, b) for i in range(4) for a, b in zip((q3[i], s3[i], g3[i]), N.quant(t[i])))
        print(f"  4 loops in one call {tuple(t.shape)} = one by one: {'bit for bit' if same else 'DIFFERENT'}")
        assert same
    # 3. the both-forms converter (stage 2) = quant(x) and quant(x^T), for an input and an output gradient
    for label, t in (("input", torch.randn(M, k, device=dev, dtype=torch.bfloat16)),
                     ("output gradient", torch.randn(M, n, device=dev, dtype=torch.bfloat16))):
        same = all(torch.equal(u, v) for u, v in zip((*N.quant(t), *N.quant(t.t().contiguous())), N.quant2(t)))
        print(f"  both-forms converter, {label} {tuple(t.shape)}: {'bit for bit' if same else 'DIFFERENT'}")
        assert same
    # 4. forward (stage 2) = the de-converted input times the de-converted weight (float error only)
    x = torch.randn(M, k, device=dev, dtype=torch.bfloat16, requires_grad=True)
    wp = w.clone().requires_grad_()
    W7 = (wp, *N.quant(w), *N.quant(w.t().contiguous()))
    dw_, dx_ = torch.empty_like(w), torch.empty(x.shape, device=dev)
    N.quant(w, deq=dw_)
    N.quant(x.detach(), deq=dx_)
    out = N.linear(x, W7)
    e = rel(out, dx_ @ dw_.t())
    print(f"  4-bit forward vs de-converted reference: {e:.2e} | vs exact 32-bit: {rel(out, x.detach().float() @ w.t()):.3f}")
    assert e < 1e-2
    # 5. backward (stage 2: dy rounded at random, the transposed forms Hadamard-mixed) against the exact gradients
    dy = torch.randn(M, n, device=dev, dtype=torch.bfloat16) * 1e-3
    dy[:, 7] *= 50
    xtq, xts, xtg = N._fwd4(x.detach(), *W7)[1:]
    dx_ref, dw_ref = dy.float() @ w, dy.float().t() @ x.detach().float()
    outs = [N._bwd4(dy, *W7[4:], xtq, xts, xtg) for _ in range(8)]
    e_dx, e_dw = rel(outs[0][0], dx_ref), rel(outs[0][1], dw_ref)
    e_dw8 = rel(sum(o[1].float() for o in outs) / 8, dw_ref)
    print(f"  input gradient vs exact {e_dx:.3f} | weight gradient vs exact {e_dw:.3f} (average of 8: {e_dw8:.3f})")
    assert e_dx < 0.3 and e_dw < 0.3 and e_dw8 < e_dw
    out.backward(dy)   # through autograd: shapes and finite
    assert x.grad.shape == x.shape and wp.grad.shape == w.shape and torch.isfinite(x.grad).all() and torch.isfinite(wp.grad).all()
    # 6. compiled forward and backward; 37 rows (scoring's odd counts)
    x.grad = wp.grad = None
    torch.compile(lambda x, W: N.linear(x, W).float().square().mean())(x, W7).backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(wp.grad).all()
    xo = torch.randn(37, k, device=dev, dtype=torch.bfloat16)
    W4 = (wp, *N.quant(w))
    eo = float((N.linear(xo, W4).float() - N.linear(torch.cat([xo, xo.new_zeros(91, k)]), W4)[:37].float()).abs().max())
    assert N.linear(xo, W7).shape == (37, n) and eo == 0
    print("  compiled forward and backward, 37 rows: OK")
    # 7. time, one multiply forward + both backward multiplies: 16-bit against NVFP4 stage 2
    xb = torch.randn(M, k, device=dev, dtype=torch.bfloat16, requires_grad=True)
    wb = w.bfloat16().requires_grad_()
    g16 = torch.randn(M, n, device=dev, dtype=torch.bfloat16)
    Wn = (wb, *N.quant(w), *N.quant(w.t().contiguous()))
    t16, t4 = bench(lambda: F.linear(xb, wb).backward(g16)), bench(lambda: N.linear(xb, Wn).backward(g16))
    print(f"  ms forward + backward: 16-bit {t16:.3f} | NVFP4 {t4:.3f} ({t16 / t4:.2f}x)")
print("ALL OK")
