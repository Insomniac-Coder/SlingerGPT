"""Building the weights inside the multiply (23 Nov, owner-approved): y = x @ W_p^T for one loop p of a shared 4+11 grid,
where the weights are unpacked inside the GPU routine instead of being built as a full grid first.

    way2_mm   reads only this loop's bits: the 2-bit shared plane + its pair's 7-bit plane (9 bits per weight)
    way1_mm   reads the whole 16-bit way 1 number per weight and divides out this loop's choice
    int4_mm   normal 4-bit (two weights per byte, one step per row): the reference at the same storage
    dense     a plain 16-bit grid already built for this loop (what decoding to full grids gives)

    python -P research/nls/mech/split_matmul.py check     correctness on the processor (Triton interpreter)
    python -P research/nls/mech/split_matmul.py bench     speed on the GPU
"""
import os
import sys

if len(sys.argv) > 1 and sys.argv[1] == "check":
    os.environ["TRITON_INTERPRET"] = "1"

import numpy as np
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_store import pack_bits  # noqa: E402

K11 = 11


@triton.jit
def _way2_kernel(x_ptr, s_ptr, p_ptr, tab_ptr, rms_ptr, y_ptr, M, R, C, sxm, sym,
                 ODD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn, pm = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        rk = k0 + tl.arange(0, BK)
        xm = (rm[:, None] < M) & (rk[None, :] < C)
        x = tl.load(x_ptr + rm[:, None] * sxm + rk[None, :], mask=xm, other=0.0)
        wm = (rn[:, None] < R) & (rk[None, :] < C)
        idx = rn[:, None].to(tl.int64) * C + rk[None, :]
        sb = tl.load(s_ptr + (idx >> 2), mask=wm, other=0).to(tl.int32)
        s = (sb >> ((idx & 3) * 2).to(tl.int32)) & 3                         # shared choice, 2 bits
        bp = idx * 7
        b0 = tl.load(p_ptr + (bp >> 3), mask=wm, other=0).to(tl.int32)
        b1 = tl.load(p_ptr + (bp >> 3) + 1, mask=wm, other=0).to(tl.int32)
        pair = ((b0 | (b1 << 8)) >> (bp & 7).to(tl.int32)) & 127              # this pair of loops, 7 bits
        if ODD:
            c = pair // 11
        else:
            c = pair % 11
        w = tl.load(tab_ptr + s * 11 + c, mask=wm, other=0.0)                  # allowed value, in row sizes
        acc += tl.dot(x.to(tl.float16), tl.trans(w.to(tl.float16)))
    r = tl.load(rms_ptr + rn, mask=rn < R, other=0.0)
    tl.store(y_ptr + rm[:, None] * sym + rn[None, :], acc * r[None, :], mask=(rm[:, None] < M) & (rn[None, :] < R))


@triton.jit
def _way1_kernel(x_ptr, n_ptr, tab_ptr, rms_ptr, y_ptr, M, R, C, sxm, sym,
                 DIV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn, pm = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        rk = k0 + tl.arange(0, BK)
        xm = (rm[:, None] < M) & (rk[None, :] < C)
        x = tl.load(x_ptr + rm[:, None] * sxm + rk[None, :], mask=xm, other=0.0)
        wm = (rn[:, None] < R) & (rk[None, :] < C)
        n = tl.load(n_ptr + rn[:, None].to(tl.int64) * C + rk[None, :], mask=wm, other=0).to(tl.int32) & 0xFFFF   # all 16 bits
        s = n & 3
        c = ((n >> 2) // DIV) % 11
        w = tl.load(tab_ptr + s * 11 + c, mask=wm, other=0.0)
        acc += tl.dot(x.to(tl.float16), tl.trans(w.to(tl.float16)))
    r = tl.load(rms_ptr + rn, mask=rn < R, other=0.0)
    tl.store(y_ptr + rm[:, None] * sym + rn[None, :], acc * r[None, :], mask=(rm[:, None] < M) & (rn[None, :] < R))


@triton.jit
def _int4_kernel(x_ptr, q_ptr, step_ptr, y_ptr, M, R, C, sxm, sym, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn, pm = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        rk = k0 + tl.arange(0, BK)
        xm = (rm[:, None] < M) & (rk[None, :] < C)
        x = tl.load(x_ptr + rm[:, None] * sxm + rk[None, :], mask=xm, other=0.0)
        wm = (rn[:, None] < R) & (rk[None, :] < C)
        idx = rn[:, None].to(tl.int64) * C + rk[None, :]
        b = tl.load(q_ptr + (idx >> 1), mask=wm, other=0).to(tl.int32)
        q = (b >> ((idx & 1) * 4).to(tl.int32)) & 15                           # 4 bits
        acc += tl.dot(x.to(tl.float16), tl.trans((q.to(tl.float32) - 7.5).to(tl.float16)))
    st = tl.load(step_ptr + rn, mask=rn < R, other=0.0)
    tl.store(y_ptr + rm[:, None] * sym + rn[None, :], acc * st[None, :], mask=(rm[:, None] < M) & (rn[None, :] < R))


def _grid(M, R, BM, BN):
    return (triton.cdiv(R, BN), triton.cdiv(M, BM))


def way2_mm(x, S, P, tab_p, rms, R, C, odd, BN=64, BK=64):
    M = x.shape[0]
    y = torch.empty(M, R, device=x.device, dtype=torch.float32)
    BM = 16 if M <= 16 else 64
    _way2_kernel[_grid(M, R, BM, BN)](x, S, P, tab_p, rms, y, M, R, C, x.stride(0), y.stride(0), ODD=odd, BM=BM, BN=BN, BK=BK)
    return y


def way1_mm(x, n16, tab_p, rms, R, C, loop, BN=64, BK=64):
    M = x.shape[0]
    y = torch.empty(M, R, device=x.device, dtype=torch.float32)
    BM = 16 if M <= 16 else 64
    _way1_kernel[_grid(M, R, BM, BN)](x, n16, tab_p, rms, y, M, R, C, x.stride(0), y.stride(0), DIV=K11 ** loop, BM=BM, BN=BN, BK=BK)
    return y


def int4_mm(x, q4, step, R, C, BN=64, BK=64):
    M = x.shape[0]
    y = torch.empty(M, R, device=x.device, dtype=torch.float32)
    BM = 16 if M <= 16 else 64
    _int4_kernel[_grid(M, R, BM, BN)](x, q4, step, y, M, R, C, x.stride(0), y.stride(0), BM=BM, BN=BN, BK=BK)
    return y


def make_case(R, C, device, seed=0):
    """A random shared grid in the 4+11 slot: choices, table, row sizes, and all the encodings."""
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 4, (R, C), generator=g)
    code = torch.randint(0, 11, (4, R, C), generator=g)
    tab = (torch.arange(4).view(1, 4, 1) - 1.5) * 0.996 + (torch.arange(11).view(1, 1, 11) - 5) * 0.15 * (1 + 0.1 * torch.arange(4).view(4, 1, 1))
    rms = torch.rand(R, generator=g) * 0.05 + 0.02
    W = torch.stack([tab[p][s, code[p]] for p in range(4)]) * rms.view(1, -1, 1)      # (4, R, C) reference weights
    n16 = (s + 4 * (code[0] + 11 * (code[1] + 11 * (code[2] + 11 * code[3])))).to(torch.int32)
    S = torch.from_numpy(pack_bits(s.numpy(), 2))
    P12 = torch.from_numpy(pack_bits((code[0] + 11 * code[1]).numpy(), 7))
    P34 = torch.from_numpy(pack_bits((code[2] + 11 * code[3]).numpy(), 7))
    q4 = torch.randint(0, 16, (R, C), generator=g)
    q4p = torch.from_numpy(pack_bits(q4.numpy(), 4))
    step = torch.rand(R, generator=g) * 0.01 + 0.005
    W4 = (q4.float() - 7.5) * step.view(-1, 1)
    to = lambda t: t.to(device)
    return dict(W=to(W), W4=to(W4), n16=to(n16.to(torch.int16)), S=to(S), P12=to(P12), P34=to(P34), tab=to(tab.float().contiguous()),
                rms=to(rms), q4=to(q4p), step=to(step))


def check():
    torch.manual_seed(0)
    R, C, M = 48, 160, 5
    cs = make_case(R, C, "cpu")
    x = torch.randn(M, C).half()
    worst = 0.0
    for p in range(4):
        ref = x.float() @ cs["W"][p].T
        y2 = way2_mm(x, cs["S"], cs["P12"] if p < 2 else cs["P34"], cs["tab"][p].contiguous(), cs["rms"], R, C, odd=p % 2 == 1, BN=16, BK=32)
        y1 = way1_mm(x, cs["n16"], cs["tab"][p].contiguous(), cs["rms"], R, C, p, BN=16, BK=32)
        scale = float(ref.abs().max())
        worst = max(worst, float((y2 - ref).abs().max()) / scale, float((y1 - ref).abs().max()) / scale)
    ref4 = x.float() @ cs["W4"].T
    y4 = int4_mm(x, cs["q4"], cs["step"], R, C, BN=16, BK=32)
    worst = max(worst, float((y4 - ref4).abs().max()) / float(ref4.abs().max()))
    print(f"way 2, way 1 and 4-bit routines vs plain maths on the same weights: largest relative difference {worst:.1e} "
          f"(16-bit rounding of the weights inside the multiply)")
    assert worst < 5e-3
    print("split_matmul check OK")


def bench():
    dev = "cuda"
    shapes = {"attention qkv": (3840, 1280), "attention out": (1280, 1280), "feed-forward up": (7680, 1280), "feed-forward down": (1280, 3840)}
    print("492M shapes (width 1,280, feed-forward 3,840); time per multiply in microseconds, lower is better")
    print(f"{'matrix':18} {'tokens':>6} {'16-bit grid':>12} {'way 1':>9} {'way 2':>9} {'4-bit':>9}   way 2 vs way 1")
    for name, (R, C) in shapes.items():
        cs = make_case(R, C, dev)
        Wd = cs["W"][1].half().contiguous()
        for M in (1, 16, 256):
            x = torch.randn(M, C, device=dev).half()
            fns = {"dense": lambda: x @ Wd.T,
                   "way1": lambda: way1_mm(x, cs["n16"], cs["tab"][1].contiguous(), cs["rms"], R, C, 1),
                   "way2": lambda: way2_mm(x, cs["S"], cs["P12"], cs["tab"][1].contiguous(), cs["rms"], R, C, odd=True),
                   "int4": lambda: int4_mm(x, cs["q4"], cs["step"], R, C)}
            t = {}
            for k, f in fns.items():
                for _ in range(5):
                    f()
                torch.cuda.synchronize()
                st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                st.record()
                for _ in range(50):
                    f()
                en.record()
                torch.cuda.synchronize()
                t[k] = st.elapsed_time(en) / 50 * 1000
            print(f"{name:18} {M:6d} {t['dense']:12.1f} {t['way1']:9.1f} {t['way2']:9.1f} {t['int4']:9.1f}   {t['way1'] / t['way2']:.2f}x faster")


if __name__ == "__main__":
    {"check": check, "bench": bench}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
