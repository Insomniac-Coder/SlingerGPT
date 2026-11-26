"""Grouped matrix multiply for the experts (24 Nov), in Triton, with no waiting for the processor and no copies.

PyTorch's torch._grouped_mm on this laptop's GPU (sm_120) copies the expert boundaries to the processor at every call,
so the processor stops 624 times per training update and the GPU sits idle in the gaps. Here every GPU program reads
its expert's boundaries from GPU memory itself, and the number of programs is fixed in advance (an upper bound), so
nothing on the processor ever needs to know how many pieces each expert got. The multiply also reads each piece's
numbers straight from where they are and writes its results straight to where they belong (as MegaBlocks does), so
the pieces are never copied four times and sorted before it, nor sorted back after it.

The (piece, choice) slots: slot s = n * k + j is piece n's j-th choice. `order` lists the slots sorted by expert
(expert 0's first); meta = make_meta(counts) holds each expert's rows, built once per layer (on the GPU).

    y = grouped_mm(x, w, meta, order, k, b=None, gather=False, scatter=False)
        w (E, K, N): one matrix per expert; b (E, N) one bias row per expert or None.
        gather=True:  x is (pieces, K); sorted row r reads piece order[r] // k.   Otherwise x is (slots, K) sorted.
        scatter=True: y is (slots, N) in slot order: sorted row r is written to slot order[r]. Otherwise sorted.
"""
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

BM = 64   # rows per forward tile (fixed: the tile schedule is built with it); the other tile sizes are tried and the
          # fastest kept for each matrix shape (24 Nov: 64-wide tiles wasted 23% of a 148-wide output)
_FWD_CONFIGS = [triton.Config({"BN": bn, "BK": bk}, num_warps=nw, num_stages=ns)
                for bn in (32, 64, 128) for bk in (16, 32, 64) for nw in (4, 8) for ns in (2, 3)]
_DW_CONFIGS = [triton.Config({"WK": wk, "WN": wn, "WR": wr}, num_warps=nw, num_stages=ns)
               for wk in (32, 64) for wn in (32, 64, 128) for wr in (32, 64) for nw in (4, 8) for ns in (2, 3)]


@triton.jit
def _row(ORDER, rows, ok, MODE: tl.constexpr, KCH: tl.constexpr):
    """Where sorted row `rows` lives. MODE 0: right there; 1: piece order[r] // k; 2: slot order[r]."""
    if MODE == 0:
        return rows.to(tl.int64)
    o = tl.load(ORDER + rows, mask=ok, other=0).to(tl.int64)
    if MODE == 1:
        return o // KCH
    return o


@triton.autotune(_FWD_CONFIGS, key=["K", "N", "HAS_B", "IN_MODE", "OUT_MODE"])
@triton.jit
def _fwd(X, W, B, Y, ORDER, row_start, row_end, tile_start, K, N,
         sxm, sxk, swe, swk, swn, sbe, sym, syn, HAS_B: tl.constexpr, IN_MODE: tl.constexpr, OUT_MODE: tl.constexpr,
         KCH: tl.constexpr, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    pn = tl.program_id(1)
    e = 0
    for i in tl.static_range(1, E):   # this program's expert: the last one whose first tile is at or before t
        e = tl.where(t >= tl.load(tile_start + i), i, e)
    r0 = tl.load(row_start + e) + (t - tl.load(tile_start + e)) * BM
    r1 = tl.load(row_end + e)
    r1 = tl.where(t < tl.load(tile_start + E), r1, r0)   # programs past the last tile do nothing
    rm = r0 + tl.arange(0, BM)
    ok = rm < r1
    ri = _row(ORDER, rm, ok, IN_MODE, KCH)
    ro = _row(ORDER, rm, ok, OUT_MODE, KCH)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(X + ri[:, None] * sxm + rk[None, :] * sxk, mask=ok[:, None] & (rk[None, :] < K), other=0.0)
        b = tl.load(W + e * swe + rk[:, None] * swk + rn[None, :] * swn, mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    if HAS_B:
        acc += tl.load(B + e * sbe + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    tl.store(Y + ro[:, None] * sym + rn[None, :] * syn, acc.to(Y.dtype.element_ty), mask=ok[:, None] & (rn[None, :] < N))


@triton.autotune(_DW_CONFIGS, key=["K", "N", "HAS_B", "X_MODE", "DY_MODE"])
@triton.jit
def _dw(X, DY, DW, DB, ORDER, row_start, row_end, K, N, sxm, sxk, sym, syn, swe, swk, swn, sbe,
        HAS_B: tl.constexpr, X_MODE: tl.constexpr, DY_MODE: tl.constexpr, KCH: tl.constexpr,
        WK: tl.constexpr, WN: tl.constexpr, WR: tl.constexpr):
    e = tl.program_id(0)
    pk = tl.program_id(1)
    rk = pk * WK + tl.arange(0, WK)
    rn = tl.program_id(2) * WN + tl.arange(0, WN)
    r0 = tl.load(row_start + e)
    r1 = tl.load(row_end + e)
    acc = tl.zeros((WK, WN), dtype=tl.float32)
    bsum = tl.zeros((WN,), dtype=tl.float32)
    for r in range(r0, r1, WR):   # this expert's rows only; the bounds come from GPU memory
        rr = r + tl.arange(0, WR)
        ok = rr < r1
        xi = _row(ORDER, rr, ok, X_MODE, KCH)
        di = _row(ORDER, rr, ok, DY_MODE, KCH)
        a = tl.load(X + xi[None, :] * sxm + rk[:, None] * sxk, mask=ok[None, :] & (rk[:, None] < K), other=0.0)
        b = tl.load(DY + di[:, None] * sym + rn[None, :] * syn, mask=ok[:, None] & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        if HAS_B:
            bsum += tl.sum(b.to(tl.float32), axis=0)
    tl.store(DW + e * swe + rk[:, None] * swk + rn[None, :] * swn, acc.to(DW.dtype.element_ty), mask=(rk[:, None] < K) & (rn[None, :] < N))
    if HAS_B:   # the bias gradient: the sum of this expert's output gradients (stored once, by the first k-tile)
        tl.store(DB + e * sbe + rn, bsum.to(DB.dtype.element_ty), mask=(rn < N) & (pk == 0))


def _meta(counts):
    c = counts.to(torch.int32)
    ends = c.cumsum(0, dtype=torch.int32)
    tiles = (c + BM - 1) // BM
    tile_start = torch.cat([tiles.new_zeros(1), tiles.cumsum(0, dtype=torch.int32)])   # (E + 1,)
    return ends - c, ends, tile_start


def _forward(x, w, b, order, meta, M, in_mode, out_mode, k):
    K = x.shape[1]
    E, _, N = w.shape
    y = torch.empty(M, N, device=x.device, dtype=x.dtype)
    grid = lambda m_: (triton.cdiv(M, BM) + E, triton.cdiv(N, m_["BN"]))   # enough tiles for any split of the rows
    _fwd[grid](x, w, w if b is None else b, y, order, *meta, K, N, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
               w.stride(2), 0 if b is None else b.stride(0), y.stride(0), y.stride(1), HAS_B=b is not None,
               IN_MODE=in_mode, OUT_MODE=out_mode, KCH=k, E=E, BM=BM)
    return y


# Registered as PyTorch operations (24 Nov) so torch.compile can see around them and fuse the small steps of the
# experts part (gating, adding up), which it could not while that part was marked "do not compile".
@torch.library.custom_op("slinger::gmm3", mutates_args=())
def _gmm(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], rs: torch.Tensor, re: torch.Tensor,
         ts: torch.Tensor, order: torch.Tensor, k: int, gather: bool, scatter: bool) -> torch.Tensor:
    return _forward(x, w, b, order, (rs, re, ts), order.shape[0], 1 if gather else 0, 2 if scatter else 0, k)


@_gmm.register_fake
def _(x, w, b, rs, re, ts, order, k, gather, scatter):
    return x.new_empty(order.shape[0], w.shape[2])


@torch.library.custom_op("slinger::gmm3_bwd", mutates_args=())
def _gmm_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rs: torch.Tensor, re: torch.Tensor, ts: torch.Tensor,
             order: torch.Tensor, k: int, gather: bool, scatter: bool,
             has_b: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    meta = (rs, re, ts)
    dy = dy.contiguous()
    M = order.shape[0]
    # input gradient: dy read in sorted order (from slot order if the forward scattered); written to slot order if
    # the forward gathered pieces, then each piece's k slots are added up
    dxs = _forward(dy, w.transpose(1, 2), None, order, meta, M, 2 if scatter else 0, 2 if gather else 0, k)
    dx = dxs.view(-1, k, dxs.shape[1]).sum(1) if gather else dxs
    E, K, N = w.shape
    dw = torch.empty(E, K, N, device=w.device, dtype=w.dtype)
    db = torch.empty(E, N, device=w.device, dtype=w.dtype) if has_b else w.new_empty(0)
    _dw[lambda m_: (E, triton.cdiv(K, m_["WK"]), triton.cdiv(N, m_["WN"]))](
        x, dy, dw, dw if not has_b else db, order, *meta[:2], K, N, x.stride(0), x.stride(1), dy.stride(0),
        dy.stride(1), dw.stride(0), dw.stride(1), dw.stride(2), db.stride(0) if has_b else 0, HAS_B=has_b,
        X_MODE=1 if gather else 0, DY_MODE=2 if scatter else 0, KCH=k)
    return dx, dw, db


@_gmm_bwd.register_fake
def _(dy, x, w, rs, re, ts, order, k, gather, scatter, has_b):
    E, K, N = w.shape
    return x.new_empty(x.shape), w.new_empty(E, K, N), (w.new_empty(E, N) if has_b else w.new_empty(0))


def _gmm_setup(ctx, inputs, output):
    x, w, b, rs, re, ts, order, k, gather, scatter = inputs
    ctx.save_for_backward(x, w, rs, re, ts, order)
    ctx.k, ctx.gather, ctx.scatter, ctx.has_b = k, gather, scatter, b is not None


def _gmm_backward(ctx, dy):
    x, w, rs, re, ts, order = ctx.saved_tensors
    dx, dw, db = _gmm_bwd(dy, x, w, rs, re, ts, order, ctx.k, ctx.gather, ctx.scatter, ctx.has_b)
    return dx, dw, (db if ctx.has_b else None), None, None, None, None, None, None, None


_gmm.register_autograd(_gmm_backward, setup_context=_gmm_setup)


def make_meta(counts):
    """Each expert's first and last sorted row and first tile: built once per layer and shared by its multiplies."""
    return _meta(counts)


def grouped_mm(x, w, meta, order, k, b=None, gather=False, scatter=False):
    return _gmm(x, w, b, *meta, order, k, gather, scatter)
