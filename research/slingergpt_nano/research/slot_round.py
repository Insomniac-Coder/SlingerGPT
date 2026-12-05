"""The 4+11 slot rounding on the GPU, in Triton (24 Nov): the maths of loopslot5.FastWSnap (_round_group) for one
stored matrix at a time. Every GPU program rounds one matrix row, reading the shadow weights where they are and
writing each result where it is used, so nothing is stacked, copied or split, and no full-size table of codes is
ever written to memory.

Why not the compiled PyTorch version it replaces: that one wrote a 64-bit code table for every shared group (8 full
passes over every weight per update) and needed a new compiled copy for every number of loops switched on, more
copies than PyTorch keeps of one function (8), so the last quarter of every loop-growing run rounded uncompiled.
Triton keeps one compiled routine per setting, on disk, with no such limit.

For a matrix with shared shadow m (rows, C), loop differences d_p (rows, C), p < P, and sorted value lists
lv (passes, S, K) in row sizes:

    size   = sqrt(mean over the row of (mean over the loops of m + d_p) ** 2), at least 1e-12
    x_p    = (m + d_p) / size
    s      = the shared group (of S) whose lists leave the smallest squared error summed over the loops; first on ties
    code_p = the number of midpoints of lv[p, s] below x_p (the nearest value; the lower one on a tie)

    lloyd_sums(m, ds, lv, sums, counts)  adds each x_p, and a 1, into a table at (loop, s, code_p)
    overshoot(m, ds, lv, over)           how far beyond its list's reach the worst loop of each weight lies
    store(m, ds, lv, fix, w16, ...)      the reach clamp: a d_p whose weight lies beyond its list's reach is rewritten
                                         so that it sits on the edge (the others are left exactly as they are);
                                         fix_p = stored weight - shadow weight; and w16_p = m + d_p + fix_p rounded
                                         to 16-bit (what the forward pass uses)
"""
import torch
import triton
import triton.language as tl

BC = 128      # columns per step along a row
WARPS = 2     # both timed on the 50M test model's matrices (384 and 1,184 columns), 24 Nov
LOOPS = 4     # the routines take up to this many loops (one argument per loop's differences)
# The Lloyd sums are added up as whole numbers: x in units of 1 / FIXED of a row size (below fp32's own step for
# every |x| > 1/32). Whole-number adds give the same total in any order, so the refit is the same bit for bit on every
# run and every GPU, and rows may be shared out between GPUs and their tables simply added. A weight beyond REACH row
# sizes (far outside any value list) counts as REACH, which keeps the total of a matrix of up to 2^26 weights in 64 bits.
FIXED, REACH = 2 ** 28, 2 ** 9
SHARE = 4     # rows that share one table of sums (more: a smaller scratch table, but the adds wait for each other)


@triton.jit
def _shadows(M, D0, D1, D2, D3, at, ok, pv, P: tl.constexpr, PP: tl.constexpr, BC: tl.constexpr):
    """One stretch of a row: the shared shadow m (BC,) and every loop's shadow weight m + d_p (BC, PP)."""
    m = tl.load(M + at, mask=ok, other=0.0)
    t = tl.zeros((BC, PP), tl.float32)
    t = tl.where((pv == 0)[None, :], (tl.load(D0 + at, mask=ok, other=0.0) + m)[:, None], t)
    if P > 1:
        t = tl.where((pv == 1)[None, :], (tl.load(D1 + at, mask=ok, other=0.0) + m)[:, None], t)
    if P > 2:
        t = tl.where((pv == 2)[None, :], (tl.load(D2 + at, mask=ok, other=0.0) + m)[:, None], t)
    if P > 3:
        t = tl.where((pv == 3)[None, :], (tl.load(D3 + at, mask=ok, other=0.0) + m)[:, None], t)
    return m, t


@triton.jit
def _row_size(M, D0, D1, D2, D3, row, C, pv, P: tl.constexpr, PP: tl.constexpr, BC: tl.constexpr):
    total = tl.zeros((1,), tl.float32)
    for c0 in range(0, C, BC):
        cols = c0 + tl.arange(0, BC)
        m, t = _shadows(M, D0, D1, D2, D3, row + cols, cols < C, pv, P, PP, BC)
        mean = tl.sum(t, axis=1) / P
        total += tl.sum(mean * mean, axis=0)
    return tl.maximum(tl.sqrt(total / C), 1e-12)


@triton.jit
def _assign(x, LV, pv, pok, S: tl.constexpr, K: tl.constexpr, PP: tl.constexpr, BC: tl.constexpr):
    """x (BC, PP) in row sizes. Returns each weight's shared group s (BC,) and, for that group, every loop's nearest
    value, its code, and the list's reach lo, hi (half a gap beyond its first and last value): all (BC, PP)."""
    for g in tl.static_range(S):
        at = LV + (pv * S + g) * K
        lv = tl.load(at, mask=pok, other=0.0)                 # (PP,): each loop's lowest value of group g
        v = tl.broadcast_to(lv[None, :], (BC, PP))
        c = tl.zeros((BC, PP), tl.int32)
        for j in tl.static_range(1, K):   # the lists are sorted: the last midpoint below x gives the value
            nxt = tl.load(at + j, mask=pok, other=0.0)
            above = x > ((nxt + lv) / 2)[None, :]
            v = tl.where(above, nxt[None, :], v)
            c = tl.where(above, j, c)
            if j == 1:
                lo_g = lv - (nxt - lv) / 2
            if j == K - 1:
                hi_g = nxt + (nxt - lv) / 2
            lv = nxt
        gap = x - v
        err = tl.sum(tl.where(pok[None, :], gap * gap, 0.0), axis=1)
        if g == 0:
            best, s, val, code = err, tl.zeros((BC,), tl.int32), v, c
            lo, hi = tl.broadcast_to(lo_g[None, :], (BC, PP)), tl.broadcast_to(hi_g[None, :], (BC, PP))
        else:
            better = err < best
            best = tl.where(better, err, best)
            s = tl.where(better, g, s)
            val = tl.where(better[:, None], v, val)
            code = tl.where(better[:, None], c, code)
            lo = tl.where(better[:, None], lo_g[None, :], lo)
            hi = tl.where(better[:, None], hi_g[None, :], hi)
    return s, val, code, lo, hi


@triton.jit
def _lloyd_sums(M, D0, D1, D2, D3, LV, SUMS, COUNTS, C, P: tl.constexpr, PP: tl.constexpr, S: tl.constexpr,
                K: tl.constexpr, BC: tl.constexpr, LOOPS: tl.constexpr, FIXED: tl.constexpr, REACH: tl.constexpr,
                SHARE: tl.constexpr):
    r = tl.program_id(0)
    pv = tl.arange(0, PP)
    pok = pv < P
    size = _row_size(M, D0, D1, D2, D3, r * C, C, pv, P, PP, BC)
    for c0 in range(0, C, BC):
        cols = c0 + tl.arange(0, BC)
        ok = cols < C
        m, t = _shadows(M, D0, D1, D2, D3, r * C + cols, ok, pv, P, PP, BC)
        x = t / size
        s, val, code, lo, hi = _assign(x, LV, pv, pok, S, K, PP, BC)
        live = ok[:, None] & pok[None, :]
        # x to the nearest whole 1 / FIXED: floor(2 * FIXED * x), plus 1, halved (all exact)
        whole = (tl.floor(tl.minimum(tl.maximum(x, -REACH), REACH) * (2 * FIXED)).to(tl.int64) + 1) >> 1
        # A table per SHARE rows, not per matrix: few programs meet in one, so the adds seldom wait for each other
        at = ((r // SHARE) * LOOPS + pv[None, :]) * (S * K) + s[:, None] * K + code
        tl.atomic_add(SUMS + at, whole, mask=live)
        tl.atomic_add(COUNTS + at, tl.full((BC, PP), 1, tl.int32), mask=live)


@triton.jit
def _overshoot(M, D0, D1, D2, D3, LV, OVER, C, P: tl.constexpr, PP: tl.constexpr, S: tl.constexpr,
               K: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0)
    pv = tl.arange(0, PP)
    pok = pv < P
    size = _row_size(M, D0, D1, D2, D3, r * C, C, pv, P, PP, BC)
    for c0 in range(0, C, BC):
        cols = c0 + tl.arange(0, BC)
        ok = cols < C
        m, t = _shadows(M, D0, D1, D2, D3, r * C + cols, ok, pv, P, PP, BC)
        x = t / size
        s, val, code, lo, hi = _assign(x, LV, pv, pok, S, K, PP, BC)
        over = tl.maximum(tl.maximum(x - hi, lo - x), 0.0)
        tl.store(OVER + r * C + cols, tl.max(tl.where(pok[None, :], over, 0.0), axis=1), mask=ok)


@triton.jit
def _put(D, at, d, live, pv, p: tl.constexpr, PP: tl.constexpr, BC: tl.constexpr):
    """Loop p's column of d (BC, PP) into that loop's own tensor."""
    tl.store(D + tl.broadcast_to(at[:, None], (BC, PP)), d, mask=live & (pv == p)[None, :])


@triton.jit
def _store(M, D0, D1, D2, D3, LV, FIX, W16, EXC, C, per_loop, P: tl.constexpr, PP: tl.constexpr, S: tl.constexpr,
           K: tl.constexpr, BC: tl.constexpr, CLAMP: tl.constexpr, EXACT: tl.constexpr):
    r = tl.program_id(0)
    pv = tl.arange(0, PP)
    pok = pv < P
    size = _row_size(M, D0, D1, D2, D3, r * C, C, pv, P, PP, BC)
    for c0 in range(0, C, BC):
        cols = c0 + tl.arange(0, BC)
        ok = cols < C
        at = r * C + cols
        m, t = _shadows(M, D0, D1, D2, D3, at, ok, pv, P, PP, BC)
        x = t / size
        s, val, code, lo, hi = _assign(x, LV, pv, pok, S, K, PP, BC)
        live = ok[:, None] & pok[None, :]
        kept = t                                   # the shadow weights after the reach clamp
        if CLAMP:   # only a weight beyond its list's reach is held back, to the edge; the others stay bit for bit
            # (owner, 24 Nov: writing all of them back as x * size - m re-rounded every difference at every update)
            inside = tl.minimum(tl.maximum(x, lo), hi)
            held = inside != x
        if EXACT:                                  # exact copies are not held back, and are used unrounded
            exact = tl.load(EXC + at, mask=ok, other=0) != 0
            if CLAMP:
                held = held & ~exact[:, None]
        if CLAMP:
            kept = tl.where(held, inside * size, t)
        fix = val * size - kept
        if EXACT:
            fix = tl.where(exact[:, None], 0.0, fix)
        used = t                                   # m + d_p, as the forward pass adds them
        if CLAMP:
            d = kept - m[:, None]
            _put(D0, at, d, live & held, pv, 0, PP, BC)
            if P > 1:
                _put(D1, at, d, live & held, pv, 1, PP, BC)
            if P > 2:
                _put(D2, at, d, live & held, pv, 2, PP, BC)
            if P > 3:
                _put(D3, at, d, live & held, pv, 3, PP, BC)
            used = tl.where(held, m[:, None] + d, t)
        out = pv[None, :] * per_loop + at[:, None]
        tl.store(FIX + out, fix, mask=live)
        tl.store(W16 + out, (used + fix).to(tl.bfloat16), mask=live)


def _args(m, ds, lv):
    rows, C = m.shape
    P, (passes, S, K) = len(ds), lv.shape
    assert 1 <= P <= passes <= LOOPS and K >= 2, (P, passes, K)
    assert passes * rows * C < 2 ** 31, "the routines count positions in 32-bit"
    assert all(t.is_contiguous() and t.dtype == torch.float32 for t in (m, lv, *ds)) and all(d.shape == m.shape for d in ds)
    consts = dict(P=P, PP=1 << (P - 1).bit_length(), S=S, K=K, BC=BC, num_warps=WARPS)
    return (m, *ds, *[ds[0]] * (LOOPS - P), lv), rows, C, consts   # unused loops' arguments are never read


def lloyd_tables(rows, lv):
    """The shape of a matrix's tables of Lloyd sums: one (LOOPS, S, K) table per SHARE rows."""
    return -(-rows // SHARE), LOOPS, lv.shape[1], lv.shape[2]


def lloyd_sums(m, ds, lv, sums, counts):
    """Adds into sums (64-bit whole numbers) and counts (32-bit), both lloyd_tables(rows, lv) or longer and zeroed
    by the caller: for every weight, its x in units of 1 / FIXED and a 1, at (its row's table, loop, shared group,
    code). Added up over the tables, sums / FIXED / counts is the average of the weights rounded to each value."""
    tensors, rows, C, consts = _args(m, ds, lv)
    assert rows * C < 2 ** 26, "a matrix this large needs a smaller FIXED (its sums must fit 64 bits)"
    shape = lloyd_tables(rows, lv)
    for t, dtype in ((sums, torch.int64), (counts, torch.int32)):
        assert t.shape[0] >= shape[0] and t.shape[1:] == shape[1:] and t.is_contiguous() and t.dtype == dtype
    _lloyd_sums[(rows,)](*tensors, sums, counts, C, LOOPS=LOOPS, FIXED=FIXED, REACH=REACH, SHARE=SHARE, **consts)


def overshoot(m, ds, lv, over):
    """over (rows, C): how far (in row sizes) each weight's worst loop lies beyond its value list's reach; 0 inside."""
    tensors, rows, C, consts = _args(m, ds, lv)
    assert over.shape == m.shape and over.is_contiguous() and over.dtype == torch.float32
    _overshoot[(rows,)](*tensors, over, C, **consts)


def store(m, ds, lv, fix, w16, clamp, exact=None):
    """Writes, for the loops in ds: with clamp, the differences in ds whose shadow weight lay beyond its value list's
    reach, now on its edge (all others untouched); fix (passes, rows, C) = stored weight - shadow weight; w16
    (passes, rows, C, 16-bit) = m + d + fix, exactly as the forward pass would add them. exact (rows, C, bool): slots
    kept as exact copies (not held back, fix 0)."""
    tensors, rows, C, consts = _args(m, ds, lv)
    assert fix.shape == w16.shape == (lv.shape[0], rows, C) and fix.is_contiguous() and w16.is_contiguous()
    assert fix.dtype == torch.float32 and w16.dtype == torch.bfloat16
    assert exact is None or (exact.shape == m.shape and exact.is_contiguous() and exact.dtype == torch.bool)
    _store[(rows,)](*tensors, fix, w16, m if exact is None else exact, C, rows * C, CLAMP=clamp,
                    EXACT=exact is not None, **consts)
