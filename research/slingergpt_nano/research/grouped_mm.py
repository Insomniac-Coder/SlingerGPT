"""Grouped matrix multiply for the experts (24 Nov), in Triton, with no waiting for the processor and no copies.

PyTorch's torch._grouped_mm on this laptop's GPU (sm_120) copies the expert boundaries to the processor at every call,
so the processor stops 624 times per training update and the GPU sits idle in the gaps. Here every GPU program reads
its expert's boundaries from GPU memory itself, and the number of programs is fixed in advance (an upper bound), so
nothing on the processor ever needs to know how many pieces each expert got. The multiply also reads each piece's
numbers straight from where they are and writes its results straight to where they belong (as MegaBlocks does), so
the pieces are never copied four times and sorted before it, nor sorted back after it.

The (piece, choice) slots: slot s = n * k + j is piece n's j-th choice. `order` lists the slots sorted by expert
(expert 0's first); meta = make_meta(counts) holds each expert's rows, built once per layer (on the GPU).

    y = swiglu_experts(x, wu, bu, gw, wd, meta, order, k)      the whole experts feed-forward (what the model runs)
    y = grouped_mm(x, w, meta, order, k, b=None, gather=False, scatter=False, sum_k=False, turned=False)
        w (E, K, N): one matrix per expert (turned=True: (E, N, K), the way a Linear layer keeps it: timed 25 Nov,
                      the 384 -> 148 up multiply and its input gradient run 15-25% faster on matrices stored that
                      way); b (E, N) one bias row per expert or None.
        gather=True:  x is (pieces, K); sorted row r reads piece order[r] // k.   Otherwise x is (slots, K) sorted.
        scatter=True: y is (slots, N) in slot order: sorted row r is written to slot order[r]. Otherwise sorted.
        sum_k=True:   y is (pieces, N) in 32-bit: each piece's k results (rounded to w's 16-bit as for scatter) added
                      up. Its gradient (rounded to 16-bit once) is then read per piece, where it is, by the gradient
                      routines, instead of being copied out per slot.

x may be wider than K (the columns past K are not read; its gradient has x's shape and leaves them unwritten). Timed
24 Nov at the 50M shapes: the multiplies that read the 74-wide SwiGLU result run 17-36% faster when its rows are
padded to row(74) = 80 numbers, a multiple of 16 (the routines then read 8 numbers at a time, not 1) and the down
matrix is contiguous; padding the 148-wide up result made its multiply slower, so results are exactly N wide.

25 Nov (speed, phase 2; test50m/audit/fixes.md, section 30):
  - the operations are torch.library.triton_op's: compiled code starts the routines itself, not through Python
    (GMM_TRITON_OP=0 in the environment: plain custom operations, as before);
  - the tile schedule is worked out inside the routine, so the rows per tile (64 or 128) are tuned too;
  - the programs that share input rows run next to each other (the column tile changes fastest);
  - swiglu_experts(): SwiGLU and each slot's weight inside the up multiply, their gradient inside the down multiply's
    input-gradient routine;
  - the tile sizes are timed here (not by Triton's autotuner), on stand-in data of the same shapes, and kept in one
    file in Triton's cache folder, shared by every process on the machine.
  - (section 31) the weight gradient may split each expert's rows over 2 or 4 programs (SPLITS), timed per shape
    together with the adding-up of the partial sums: taken for the up matrices at 65,536 slots (run B2's chunks:
    the whole experts part -1.4%, the update -0.4%), not at 32,768 (run C2's chunks: no gain there).
"""
import json
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
import triton.testing
from torch.utils._python_dispatch import _disable_current_modes

SORTED, PIECE, SLOT = 0, 1, 2   # where sorted row r of a tensor lives: at r; at piece order[r] // k; at slot order[r]
TRITON_OP = os.environ.get("GMM_TRITON_OP", "1") == "1"



def row(n):
    """n rounded up to a multiple of 16: the width in memory of a row of n numbers."""
    return -(-n // 16) * 16


@triton.jit
def _row(ORDER, rows, ok, MODE: tl.constexpr, KCH: tl.constexpr):
    """Where sorted row `rows` lives. MODE 0: right there; 1: piece order[r] // k; 2: slot order[r]."""
    if MODE == 0:
        return rows.to(tl.int64)
    o = tl.load(ORDER + rows, mask=ok, other=0).to(tl.int64)
    if MODE == 1:
        return o // KCH
    return o


# All tensors are read as contiguous: X rows sxm long, Y rows sym long, W (E, A, B) with W[e, k, n] at e * swe + k * swk
# + n * swn (so a matrix can be used turned round without a copy), B (E, N).
# EPI 0: Y = X W (+ B). EPI 1 (SwiGLU forward; W's columns are gate, up, gate, up, ...): Y = the pre-activations, and
# AUX = silu(gate) * up * GW[slot], computed in 32-bit from the 16-bit pre-activations and rounded once. EPI 2 (SwiGLU
# backward; N = the SwiGLU width, X W = the gradient of AUX's product): AUX = the pre-activations, Y = their gradient
# (2 N wide), AUX2[slot, column tile] = this tile's share of the gradient of GW.
@triton.jit
def _fwd(X, W, B, Y, ORDER, row_start, row_end, GW, AUX, AUX2, K, N, sxm, swe, swk, swn, sym, sam,
         HAS_B: tl.constexpr, IN_MODE: tl.constexpr, OUT_MODE: tl.constexpr, EPI: tl.constexpr, NT: tl.constexpr,
         KCH: tl.constexpr, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0)   # the column tile changes fastest: the programs reading the same rows of X run together
    t = tl.program_id(1)
    e = 0       # this program's expert and that expert's first tile: the tile schedule, worked out here
    first = 0
    cum = 0
    for i in tl.static_range(E):
        here = t >= cum
        e = tl.where(here, i, e)
        first = tl.where(here, cum, first)
        cum += (tl.load(row_end + i) - tl.load(row_start + i) + BM - 1) // BM
    if t >= cum:   # programs past the last tile do nothing
        return
    r0 = tl.load(row_start + e) + (t - first) * BM
    r1 = tl.load(row_end + e)
    rm = r0 + tl.arange(0, BM)
    ok = rm < r1
    ri = _row(ORDER, rm, ok, IN_MODE, KCH)
    ro = _row(ORDER, rm, ok, OUT_MODE, KCH)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(X + ri[:, None] * sxm + rk[None, :], mask=ok[:, None] & (rk[None, :] < K), other=0.0)
        b = tl.load(W + e * swe + rk[:, None] * swk + rn[None, :] * swn, mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    if HAS_B:
        acc += tl.load(B + e * N + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    if EPI == 0:
        tl.store(Y + ro[:, None] * sym + rn[None, :], acc.to(Y.dtype.element_ty), mask=ok[:, None] & (rn[None, :] < N))
    else:
        slot = tl.load(ORDER + rm, mask=ok, other=0).to(tl.int64)
        wt = tl.load(GW + slot, mask=ok, other=0.0)
        if EPI == 1:
            pre = acc.to(Y.dtype.element_ty)
            tl.store(Y + ro[:, None] * sym + rn[None, :], pre, mask=ok[:, None] & (rn[None, :] < N))
            g, u = tl.split(tl.reshape(pre.to(tl.float32), (BM, BN // 2, 2)))
            rj = pn * (BN // 2) + tl.arange(0, BN // 2)
            h = g * tl.sigmoid(g) * u * wt[:, None]
            tl.store(AUX + ro[:, None] * sam + rj[None, :], h.to(AUX.dtype.element_ty), mask=ok[:, None] & (rj[None, :] < N // 2))
        else:
            r2 = pn * (2 * BN) + tl.arange(0, 2 * BN)
            m2 = ok[:, None] & (r2[None, :] < 2 * N)
            pre = tl.load(AUX + ro[:, None] * sam + r2[None, :], mask=m2, other=0.0).to(tl.float32)
            g, u = tl.split(tl.reshape(pre, (BM, BN, 2)))
            s = tl.sigmoid(g)
            d = acc.to(Y.dtype.element_ty).to(tl.float32)   # the gradient of the product, rounded to 16-bit as before
            dp = d * wt[:, None]
            dg = dp * u * (s * (1 + g * (1 - s)))
            du = dp * (g * s)
            tl.store(Y + ro[:, None] * sym + r2[None, :], tl.interleave(dg, du).to(Y.dtype.element_ty), mask=m2)
            tl.store(AUX2 + slot * NT + pn, tl.sum(d * (g * s * u), axis=1), mask=ok)


# DW[e, k, n] at (e * K * N) + k * swk + n * swn: (E, K, N), or the matrices turned round, (E, N, K), with swk, swn = 1, K
# WS > 1: each expert's rows go over WS programs (share s takes `per` rows from row s * per on, per a multiple of WR,
# so the shares add up the same WR-row blocks as one program would), and DW is (WS, E, ...) in 32-bit: one partial sum
# per share, added up afterwards in a fixed order (no atomics). DB likewise, (WS, E, N).
@triton.jit
def _dw(X, DY, DW, DB, ORDER, row_start, row_end, K, N, E, sxm, sym, swk, swn,
        HAS_B: tl.constexpr, X_MODE: tl.constexpr, DY_MODE: tl.constexpr, KCH: tl.constexpr,
        WS: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr, WR: tl.constexpr):
    pn = tl.program_id(0)   # the expert changes slowest: its rows of X and DY are read again while still near
    pk = tl.program_id(1)
    es = tl.program_id(2)
    e = es // WS
    s = es % WS
    rk = pk * WK + tl.arange(0, WK)
    rn = pn * WN + tl.arange(0, WN)
    r0 = tl.load(row_start + e)
    r1 = tl.load(row_end + e)
    if WS > 1:
        per = ((r1 - r0 + WS * WR - 1) // (WS * WR)) * WR
        r0 = r0 + s * per
        r1 = tl.minimum(r1, r0 + per)
    e = s * E + e   # where this program's sum goes
    acc = tl.zeros((WK, WN), dtype=tl.float32)
    bsum = tl.zeros((WN,), dtype=tl.float32)
    for r in range(r0, r1, WR):   # this expert's rows only; the bounds come from GPU memory
        rr = r + tl.arange(0, WR)
        ok = rr < r1
        xi = _row(ORDER, rr, ok, X_MODE, KCH)
        di = _row(ORDER, rr, ok, DY_MODE, KCH)
        a = tl.load(X + xi[None, :] * sxm + rk[:, None], mask=ok[None, :] & (rk[:, None] < K), other=0.0)
        b = tl.load(DY + di[:, None] * sym + rn[None, :], mask=ok[:, None] & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        if HAS_B:
            bsum += tl.sum(b.to(tl.float32), axis=0)
    tl.store(DW + e * K * N + rk[:, None] * swk + rn[None, :] * swn, acc.to(DW.dtype.element_ty), mask=(rk[:, None] < K) & (rn[None, :] < N))
    if HAS_B:   # the bias gradient: the sum of this expert's output gradients (stored once, by the first k-tile)
        tl.store(DB + e * N + rn, bsum.to(DB.dtype.element_ty), mask=(rn < N) & (pk == 0))


# ---------------------------------------------------------------- tile sizes: timed once per shape, kept on disk
_chosen = {}   # "routine shape..." -> its tile sizes


def _store():
    return Path(os.environ.get("TRITON_CACHE_DIR") or Path.home() / ".triton" / "cache") / "grouped_mm_tuning_v6.json"


def _read():
    try:
        return json.loads(_store().read_text())
    except (OSError, ValueError):
        return {}


def _tuned(name, key, grid, make, launch):
    """The fastest tile sizes for a routine and shape. Timed once: every combination in `grid` briefly, the 4 fastest
    again 5 times as long (the brief timings are only good to about 10%), then the pipeline depth on top of the
    winner; on stand-in data from make(), so it also works while PyTorch only traces the op. Kept in a file beside
    Triton's compiled routines: later runs and other processes on this machine use the same routines (the same order
    of additions) and skip the timing."""
    key = f"{name} {torch.cuda.get_device_name()} {key}"
    if key not in _chosen:
        _chosen.update(_read())
    if key not in _chosen:
        with _disable_current_modes(), torch.no_grad():
            args = make()

            def ms(c, rep=30):
                try:
                    return triton.testing.do_bench(lambda: launch(args, c), warmup=5, rep=rep, return_mode="median")
                except Exception:   # a tile that does not fit the GPU's shared memory, mostly
                    return float("inf")
            timed = sorted(((ms(c), i) for i, c in enumerate(grid)))[:4]
            timed = [(ms(grid[i], 150), grid[i]) for _, i in timed]
            for stages in (2, 4):
                c = {**min(timed, key=lambda tc: tc[0])[1], "num_stages": stages}
                timed.append((ms(c, 150), c))
            best = min(timed, key=lambda tc: tc[0])
            assert best[0] < float("inf"), key
        _chosen[key] = best[1]
        path = _store()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({**_read(), **_chosen}, indent=0))
        os.replace(tmp, path)
    return _chosen[key]


def _sizes(n, most):
    """The tile sizes worth timing across a width n: those that need at most `most` tiles."""
    fit = [s for s in (16, 32, 64, 128) if -(-n // s) <= most]
    return fit if len(fit) > 1 else [64, 128]


def _size(M):
    """The size class of a multiply over M rows (M to the next power of two): tile sizes are chosen per class."""
    return (M - 1).bit_length()


def _dims(t):
    """t's shape as plain numbers. (While PyTorch traces an op with sizes left open, they are symbols; the tile
    schedule needs numbers, so the compiled code is then tied to these sizes.)"""
    return tuple(int(d) for d in t.shape)


def _like(t, shape=None, dtype=None):
    if t is None and shape is None:
        return None
    return torch.randn(shape or _dims(t), device="cuda", dtype=dtype or t.dtype)


def _stand_ins(M, E):
    """Stand-ins for order and the experts' rows: the slots in random order, spread evenly over the experts."""
    ends = (torch.arange(1, E + 1, device="cuda") * M // E).int()
    return torch.randperm(M, device="cuda"), torch.cat([ends.new_zeros(1), ends[:-1]]), ends


def _flat(t):   # read as one contiguous row of numbers (compiled code is then held to that layout too)
    return t.reshape(-1)


def _launch_fwd(kernel, args, c, K, N, wt, in_mode, out_mode, epi, k):
    x, w, b, y, order, rs, re, gw, aux, aux2 = args
    M, (E, A, B) = _dims(order)[0], _dims(w)
    nt = -(-N // c["BN"])
    kernel[(nt, -(-M // c["BM"]) + E)](   # enough tiles for any split of the rows over the experts
        _flat(x), _flat(w), order if b is None else _flat(b), y, order, rs, re, order if gw is None else gw,
        order if aux is None else aux, order if aux2 is None else aux2, K, N, _dims(x)[1], A * B, 1 if wt else B,
        B if wt else 1, _dims(y)[1], 0 if aux is None else _dims(aux)[1], HAS_B=b is not None, IN_MODE=in_mode,
        OUT_MODE=out_mode, EPI=epi, NT=nt, KCH=k, E=E, **c)   # (order stands in for the tensors a variant does not use)


def _fwd_sizes(args, K, N, wt, in_mode, out_mode, epi, k):
    x, w, b, y, order, rs, re, gw, aux, aux2 = args
    M, E = _dims(order)[0], _dims(w)[0]
    grid = [dict(BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=3)
            for bm in (64, 128) for bn in _sizes(N, 8) for bk in _sizes(K, 12) for nw in (4, 8)]

    def make():
        return (_like(x), _like(w), _like(b), _like(y), *_stand_ins(M, E), _like(gw), _like(aux),
                _like(None, (M, 8), torch.float32) if epi == 2 else None)
    return _tuned("fwd", (K, N, _size(M), b is not None, in_mode, out_mode, epi, wt, E, k), grid, make,
                  lambda a, c: _launch_fwd(_fwd, a, c, K, N, wt, in_mode, out_mode, epi, k))


def _forward(x, w, b, order, rs, re, in_mode, out_mode, k, wt=False, width=None):
    """Every expert's rows of x times its matrix (turned round if wt): (slots, N), or `width` >= N wide with the
    columns past N unwritten."""
    E, A, B = _dims(w)
    K, N = (B, A) if wt else (A, B)
    y = torch.empty(_dims(order)[0], width or N, device=w.device, dtype=w.dtype)
    args = (x, w, b, y, order, rs, re, None, None, None)
    _launch_fwd(_k(_fwd), args, _fwd_sizes(args, K, N, wt, in_mode, out_mode, 0, k), K, N, wt, in_mode, out_mode, 0, k)
    return y


def _launch_dw(kernel, args, c, K, N, x_mode, dy_mode, k, turned):
    x, dy, dw, db, order, rs, re = args
    E, c = _dims(rs)[0], {"WS": 1, **c}
    kernel[(-(-N // c["WN"]), -(-K // c["WK"]), E * c["WS"])](
        _flat(x), _flat(dy), dw, order if db is None else db, order, rs, re, K, N, E, _dims(x)[1], _dims(dy)[1],
        1 if turned else N, K if turned else 1, HAS_B=db is not None, X_MODE=x_mode, DY_MODE=dy_mode, KCH=k, **c)


# The weight gradient's row split (review finding [10]): each expert's rows over 1, 2 or 4 programs, whichever is
# timed fastest for the shape together with the adding-up of the partial sums it brings. (1,): never split.
SPLITS = (1, 2, 4)


def _dw_buffers(ws, shape, E, N, has_b, dtype, device="cuda"):
    """Where the weight-gradient routine writes: the gradients themselves, or with a split `ws` partial sums in 32-bit."""
    lead, dtype = ((), dtype) if ws == 1 else ((ws,), torch.float32)
    return (torch.empty(lead + shape, device=device, dtype=dtype),
            torch.empty(lead + (E, N), device=device, dtype=dtype) if has_b else None)


def _weight_grad(x, dy, order, rs, re, K, N, x_mode, dy_mode, k, has_b, dtype, turned=False):
    """The matrices' gradient (E, K, N), or (E, N, K) if turned, and the bias rows' (E, N) or None: x's rows times dy's,
    added up per expert."""
    M, E = _dims(order)[0], _dims(rs)[0]
    grid = [dict(WK=wk, WN=wn, WR=wr, num_warps=nw, num_stages=3, **({"WS": ws} if ws > 1 else {}))
            for ws in SPLITS for wk in _sizes(K, 12) for wn in _sizes(N, 8) for wr in (32, 64, 128) for nw in (4, 8)]
    shape = (E, N, K) if turned else (E, K, N)

    def make():
        return (_like(x), _like(dy), {ws: _dw_buffers(ws, shape, E, N, has_b, dtype) for ws in SPLITS}, *_stand_ins(M, E))

    def launch(a, c):   # timed with the adding-up that a split brings with it
        ws = c.get("WS", 1)
        dw, db = a[2][ws]
        _launch_dw(_dw, (a[0], a[1], dw, db, *a[3:]), c, K, N, x_mode, dy_mode, k, turned)
        if ws > 1:
            dw.sum(0).to(dtype)
    key = (K, N, _size(M), has_b, x_mode, dy_mode, turned, E, k) + ((SPLITS,) if SPLITS != (1,) else ())
    c = _tuned("dw", key, grid, make, launch)
    ws = c.get("WS", 1)
    dw, db = _dw_buffers(ws, shape, E, N, has_b, dtype, x.device)
    _launch_dw(_k(_dw), (x, dy, dw, db, order, rs, re), c, K, N, x_mode, dy_mode, k, turned)
    if ws > 1:   # the shares' partial sums, added in a fixed order and rounded once
        dw, db = dw.sum(0).to(dtype), (db.sum(0).to(dtype) if has_b else None)
    return dw, db


# ---------------------------------------------------------------- the operations
# Registered as PyTorch operations (24 Nov) so torch.compile can see around them and fuse the small steps of the
# experts part (gating, adding up), which it could not while that part was marked "do not compile". As triton_op's
# (25 Nov) compiled code also starts the routines itself and merges the sums after them with the following steps: the
# processor's work per experts layer (forward + backward) fell from 1.7 to 1.2 ms.
_op = torch.library.triton_op if TRITON_OP else torch.library.custom_op


def _k(kernel):
    return torch.library.wrap_triton(kernel) if TRITON_OP else kernel


import torch._higher_order_ops.triton_kernel_wrap as _tkw   # noqa: E402
if TRITON_OP and hasattr(_tkw, "identify_mutated_tensors"):
    # PyTorch finds out which of a routine's tensors are written by compiling the routine half-way. With this machine's
    # Triton (3.9 under PyTorch 2.11) that step fails ("Function argument index out of range"), and PyTorch then takes
    # every tensor as written: it copies each one before every call, and a tensor given in two places came back
    # wrong. The answer for the two routines is stated here. (PyTorch 2.14 renamed the step get_mutated_tensors and
    # handles Triton 3.7+ itself: 1 Dec, the PyTorch 2.14.1 test environment uses its own answer.)
    _identify = _tkw.identify_mutated_tensors

    def _written(kernel, kwargs, *rest):
        routine = kernel.fn if isinstance(kernel, triton.runtime.Autotuner) else kernel
        if routine is _fwd:
            return ["Y"] + (["AUX"] if kwargs["EPI"] == 1 else ["AUX2"] if kwargs["EPI"] == 2 else [])
        if routine is _dw:
            return ["DW"] + (["DB"] if kwargs["HAS_B"] else [])
        return _identify(kernel, kwargs, *rest)
    _tkw.identify_mutated_tensors = _written


def _fake(op, fn):   # (a triton_op's shapes come from tracing its body)
    if not TRITON_OP:
        op.register_fake(fn)


@_op("slinger::gmm6", mutates_args=())
def _gmm(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], rs: torch.Tensor, re: torch.Tensor,
         order: torch.Tensor, k: int, gather: bool, scatter: bool, turned: bool) -> torch.Tensor:
    return _forward(x, w, b, order, rs, re, PIECE if gather else SORTED, SLOT if scatter else SORTED, k, wt=turned)


_fake(_gmm, lambda x, w, b, rs, re, order, k, gather, scatter, turned: w.new_empty(order.shape[0], w.shape[1 if turned else 2]))


# at: where the forward's result went, and so where dy is read from: SORTED, SLOT, or PIECE (its k results added up)
@_op("slinger::gmm6_bwd", mutates_args=())
def _gmm_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rs: torch.Tensor, re: torch.Tensor,
             order: torch.Tensor, k: int, gather: bool, at: int, has_b: bool,
             turned: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    E, A, B = _dims(w)
    K, N = (B, A) if turned else (A, B)
    dy = dy.contiguous()
    # input gradient: dy read in sorted order, straight from where it is; written to slot order if the forward
    # gathered pieces, then each piece's k slots are added up
    dxs = _forward(dy, w, None, order, rs, re, at, SLOT if gather else SORTED, k, wt=not turned, width=_dims(x)[1])
    dx = dxs.view(-1, k, _dims(x)[1]).sum(1) if gather else dxs
    dw, db = _weight_grad(x, dy, order, rs, re, K, N, PIECE if gather else SORTED, at, k, has_b, w.dtype, turned)
    return dx, dw, (db if has_b else w.new_empty(0))


def _gmm_bwd_fake(dy, x, w, rs, re, order, k, gather, at, has_b, turned):
    return x.new_empty(x.shape), w.new_empty(w.shape), (w.new_empty(w.shape[0], w.shape[1 if turned else 2]) if has_b else w.new_empty(0))


_fake(_gmm_bwd, _gmm_bwd_fake)


def _gmm_setup(ctx, inputs, output):
    x, w, b, rs, re, order, k, gather, scatter, turned = inputs
    ctx.save_for_backward(x, w, rs, re, order)
    ctx.k, ctx.gather, ctx.scatter, ctx.has_b, ctx.turned = k, gather, scatter, b is not None, turned


def _gmm_backward(ctx, dy):
    x, w, rs, re, order = ctx.saved_tensors
    dx, dw, db = _gmm_bwd(dy, x, w, rs, re, order, ctx.k, ctx.gather, SLOT if ctx.scatter else SORTED, ctx.has_b, ctx.turned)
    return dx, dw, (db if ctx.has_b else None), None, None, None, None, None, None, None


_gmm.register_autograd(_gmm_backward, setup_context=_gmm_setup)


class _SumK(torch.autograd.Function):
    """The multiply with each piece's k results added up. Forward: the slot-order result (16-bit) and its sum per
    piece (32-bit), which torch.compile merges with the steps after it. Backward: the per-piece gradient goes
    straight to the gradient routines, so neither the slot-order result nor a per-slot copy of the gradient is kept."""
    @staticmethod
    def forward(ctx, x, w, rs, re, order, k):
        ctx.save_for_backward(x, w, rs, re, order)
        ctx.k = k
        y = _gmm(x, w, None, rs, re, order, k, False, True, False)
        return y.view(-1, k, y.shape[1]).sum(1, dtype=torch.float32)

    @staticmethod
    def backward(ctx, dy):
        x, w, rs, re, order = ctx.saved_tensors
        dx, dw, _ = _gmm_bwd(dy.to(w.dtype), x, w, rs, re, order, ctx.k, False, PIECE, False, False)
        return dx, dw, None, None, None, None


@_op("slinger::gmm6_up", mutates_args=())
def _up(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], gw: torch.Tensor, rs: torch.Tensor, re: torch.Tensor,
        order: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The up multiply with SwiGLU inside: the pre-activations (slots, 2f; gate and up side by side in pairs) and
    silu(gate) * up * gw (slots, row(f)), both sorted by expert."""
    M, (E, N, K) = _dims(order)[0], _dims(w)
    pre = torch.empty(M, N, device=w.device, dtype=w.dtype)
    h = torch.empty(M, row(N // 2), device=w.device, dtype=w.dtype)
    args = (x, w, b, pre, order, rs, re, gw, h, None)
    _launch_fwd(_k(_fwd), args, _fwd_sizes(args, K, N, True, PIECE, SORTED, 1, k), K, N, True, PIECE, SORTED, 1, k)
    return pre, h


_fake(_up, lambda x, w, b, gw, rs, re, order, k: (w.new_empty(order.shape[0], w.shape[1]), w.new_empty(order.shape[0], row(w.shape[1] // 2))))


@_op("slinger::gmm6_down_bwd", mutates_args=())
def _down_bwd(dy: torch.Tensor, h: torch.Tensor, pre: torch.Tensor, gw: torch.Tensor, w: torch.Tensor, rs: torch.Tensor,
              re: torch.Tensor, order: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The down multiply's gradients with SwiGLU's inside: dy (pieces, width) -> the pre-activations' gradient, gw's
    gradient and the down matrices' gradient."""
    M, (E, F, width) = _dims(order)[0], _dims(w)
    dy = dy.contiguous()
    dpre = torch.empty(M, 2 * F, device=w.device, dtype=w.dtype)
    args = (dy, w, None, dpre, order, rs, re, gw, pre, None)
    c = _fwd_sizes(args, width, F, True, PIECE, SORTED, 2, k)
    part = torch.empty(M, -(-F // c["BN"]), device=w.device, dtype=torch.float32)
    _launch_fwd(_k(_fwd), args[:-1] + (part,), c, width, F, True, PIECE, SORTED, 2, k)
    dw, _ = _weight_grad(h, dy, order, rs, re, F, width, SORTED, PIECE, k, False, w.dtype)
    return dpre, part.sum(1), dw


_fake(_down_bwd, lambda dy, h, pre, gw, w, rs, re, order, k: (pre.new_empty(pre.shape), gw.new_empty(gw.shape), w.new_empty(w.shape)))


class _Swiglu(torch.autograd.Function):
    """The experts' feed-forward in two multiplies: up with SwiGLU and each slot's weight inside, down with each
    piece's k results added up. Backward: two routines per multiply; no SwiGLU pass of its own in either direction."""
    @staticmethod
    def forward(ctx, x, wu, bu, gw, wd, rs, re, order, k):
        pre, h = _up(x, wu, bu, gw, rs, re, order, k)
        y = _gmm(h, wd, None, rs, re, order, k, False, True, False)
        ctx.save_for_backward(x, wu, gw, wd, rs, re, order, pre, h)
        ctx.k, ctx.has_b = k, bu is not None
        return y.view(-1, k, y.shape[1]).sum(1, dtype=torch.float32)

    @staticmethod
    def backward(ctx, dy):
        x, wu, gw, wd, rs, re, order, pre, h = ctx.saved_tensors
        dpre, dgw, dwd = _down_bwd(dy.to(wd.dtype), h, pre, gw, wd, rs, re, order, ctx.k)
        dx, dwu, dbu = _gmm_bwd(dpre, x, wu, rs, re, order, ctx.k, True, SORTED, ctx.has_b, True)
        return dx, dwu, (dbu if ctx.has_b else None), dgw, dwd, None, None, None, None


def make_meta(counts):
    """Each expert's first and last sorted row: built once per layer and shared by its multiplies."""
    ends = counts.to(torch.int32).cumsum(0, dtype=torch.int32)
    return ends - counts.to(torch.int32), ends


def grouped_mm(x, w, meta, order, k, b=None, gather=False, scatter=False, sum_k=False, turned=False):
    assert x.shape[1] >= w.shape[2 if turned else 1] and x.dtype == w.dtype, (x.shape, w.shape, x.dtype)
    x, w = x.contiguous(), w.contiguous()
    if sum_k:
        assert b is None and not gather and not scatter and not turned
        return _SumK.apply(x, w, *meta, order, k)
    return _gmm(x, w, b, *meta, order, k, gather, scatter, turned)


def swiglu_experts(x, wu, bu, gw, wd, meta, order, k):
    """sum over a piece's k slots of (silu(gate) * up * gw[slot]) Wd[expert], where gate, up = x Wu[expert] + bu:
    x (pieces, width); wu (E, 2f, width) with each expert's gate and up rows in pairs (gate 0, up 0, gate 1, ...);
    bu (E, 2f) likewise or None; gw (slots,) 32-bit; wd (E, f, width). Returns (pieces, width) in 32-bit."""
    assert x.dtype == wu.dtype == wd.dtype and gw.dtype == torch.float32 and wu.shape[1] == 2 * wd.shape[1]
    return _Swiglu.apply(x.contiguous(), wu.contiguous(), bu, gw.contiguous(), wd.contiguous(), *meta, order, k)


def tuning():
    """The tile sizes chosen so far, by routine and shape. A trainer with one process per GPU passes one process's
    choices to the others (use_tuning) before their first step, so that every GPU runs the same routines and adds up
    in the same order. (On one machine the processes share the choices anyway, through the file in the cache folder.)"""
    return dict(_chosen)


def use_tuning(chosen):
    _chosen.update(chosen)
