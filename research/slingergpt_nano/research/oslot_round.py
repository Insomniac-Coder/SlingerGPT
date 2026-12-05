"""The owner's 4-bit slot rounding (loopslot5 oslot=True) on the GPU, in Triton (30 Nov; the owner's option 2, "faster
rounding"): the maths of loopslot5._oslot for one stored matrix at a time, the way slot_round.py does it for 4+11.
Every GPU program handles one matrix row and reads the shadow weights where they are: nothing is stacked or copied.

For a matrix with shared shadow m (rows, C), loop differences d_p (rows, C), p < P, and each loop's 32 values sorted,
sv (P, 32):
    t_p = m + d_p
    k_p = the number of midpoints of sv[p] below t_p (the nearest value; the lower one on a tie)
    sums(m, ds, sv)            -> S, N (P, 32): the sum and the count of the weights at each sorted value
    store(m, ds, sv, fix, w16)  fix_p = sv[p, k_p] - t_p; w16_p = t_p + fix_p in 16-bit (what the forward pass uses)
fix and w16 are the PyTorch code's bit for bit (the same adds, midpoints and tie rule). The sums are added up per row,
then the rows' totals (a fixed order: the same on every run), so the refit agrees with PyTorch's to the last bits only.
"""
import torch
import triton
import triton.language as tl

from slot_round import LOOPS, _shadows   # the same reading of the shadow weights as 4+11's routines

BC, WARPS, K = 128, 2, 32   # columns per step along a row; warps; values per loop


@triton.jit
def _near(t, SV, pv, pok, PP: tl.constexpr, BC: tl.constexpr, K: tl.constexpr):
    """t (BC, PP): each weight's nearest of its loop's sorted values, as the value and its place, both (BC, PP)."""
    lv = tl.load(SV + pv * K, mask=pok, other=0.0)
    v = tl.broadcast_to(lv[None, :], (BC, PP))
    c = tl.zeros((BC, PP), tl.int32)
    for j in tl.static_range(1, K):   # sorted: the last midpoint below t gives the value
        nxt = tl.load(SV + pv * K + j, mask=pok, other=0.0)
        above = t > ((nxt + lv) / 2)[None, :]
        v = tl.where(above, nxt[None, :], v)
        c = tl.where(above, j, c)
        lv = nxt
    return v, c


@triton.jit
def _sums(M, D0, D1, D2, D3, SV, S, N, C, P: tl.constexpr, PP: tl.constexpr, BC: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0)
    pv = tl.arange(0, PP)
    pok = pv < P
    kv = tl.arange(0, K)
    acc_s = tl.zeros((PP, K), tl.float32)
    acc_n = tl.zeros((PP, K), tl.float32)
    for c0 in range(0, C, BC):
        cols = c0 + tl.arange(0, BC)
        ok = cols < C
        m, t = _shadows(M, D0, D1, D2, D3, r * C + cols, ok, pv, P, PP, BC)
        v, c = _near(t, SV, pv, pok, PP, BC, K)
        live = ok[:, None] & pok[None, :]
        for b in tl.static_range(K):
            hit = live & (c == b)
            acc_s = tl.where((kv == b)[None, :], acc_s + tl.sum(tl.where(hit, t, 0.0), axis=0)[:, None], acc_s)
            acc_n = tl.where((kv == b)[None, :], acc_n + tl.sum(hit.to(tl.float32), axis=0)[:, None], acc_n)
    out = (r * P + pv[:, None]) * K + kv[None, :]
    tl.store(S + out, acc_s, mask=pok[:, None])
    tl.store(N + out, acc_n, mask=pok[:, None])


@triton.jit
def _store(M, D0, D1, D2, D3, SV, FIX, W16, C, per_loop, P: tl.constexpr, PP: tl.constexpr, BC: tl.constexpr,
           K: tl.constexpr):
    r = tl.program_id(0)
    pv = tl.arange(0, PP)
    pok = pv < P
    for c0 in range(0, C, BC):
        cols = c0 + tl.arange(0, BC)
        ok = cols < C
        at = r * C + cols
        m, t = _shadows(M, D0, D1, D2, D3, at, ok, pv, P, PP, BC)
        v, c = _near(t, SV, pv, pok, PP, BC, K)
        fix = v - t
        out = pv[None, :] * per_loop + at[:, None]
        live = ok[:, None] & pok[None, :]
        tl.store(FIX + out, fix, mask=live)
        tl.store(W16 + out, (t + fix).to(tl.bfloat16), mask=live)


def _args(m, ds, sv):
    rows, C = m.shape
    P = len(ds)
    assert 1 <= P <= LOOPS and sv.shape == (P, K), (P, sv.shape)
    assert P * rows * C < 2 ** 31, "the routines count positions in 32-bit"
    assert all(t.is_contiguous() and t.dtype == torch.float32 for t in (m, sv, *ds)) and all(d.shape == m.shape for d in ds)
    consts = dict(P=P, PP=1 << (P - 1).bit_length(), BC=BC, K=K, num_warps=WARPS)
    return (m, *ds, *[ds[0]] * (LOOPS - P), sv), rows, C, consts   # unused loops' arguments are never read


def sums(m, ds, sv):
    """(S, N), each (P, 32): per loop and sorted value, the sum and the count of the weights nearest to it."""
    tensors, rows, C, consts = _args(m, ds, sv)
    S = torch.empty(rows, len(ds), K, device=m.device, dtype=torch.float32)
    N = torch.empty_like(S)
    _sums[(rows,)](*tensors, S, N, C, **consts)
    return S.sum(0), N.sum(0)


def store(m, ds, sv, fix, w16):
    """Writes fix[:P] (stored weight - shadow weight) and w16[:P] (m + d + fix in 16-bit) for the loops in ds."""
    tensors, rows, C, consts = _args(m, ds, sv)
    assert fix.shape[1:] == w16.shape[1:] == (rows, C) and fix.shape[0] >= len(ds) and fix.is_contiguous() and w16.is_contiguous()
    assert fix.dtype == torch.float32 and w16.dtype == torch.bfloat16
    _store[(rows,)](*tensors, fix, w16, C, rows * C, **consts)
