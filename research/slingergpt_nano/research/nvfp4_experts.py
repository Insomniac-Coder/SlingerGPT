"""Fast 4-bit experts (1 Dec, owner: "go ahead"): the NVFP4 middle layers' experts with only each word's chosen experts
calculated, and every block of 16 numbers inside one expert. The owner's table (blocks of 16 run along ...):
  layer input x (512 per word)                 the 512                                          as today
  up rows (2 x 156 per expert)                 the 512                                          as today
  h (156 per chosen expert -> 160)             the expert's own 156 + 4 zeros                   new
  down columns (156 -> 160)                    the expert's own 156 + 4 zeros                   new
  backward, through the down columns           dy along the 512 (random rounding)               as today
  backward, through the up rows                the expert's own 2 x 156 (each half -> 160)      new (corrected row)
  backward, weight gradients                   16 neighbouring words of the batch, mixed        as today (owner's choice)
Every multiply is Triton's tl.dot_scaled on e2m1 codes with an e4m3 scale per 16 (NVFP4: exact on sm_120,
work/scratch/tools/dot_scaled_nvfp4_gpu.py) times one fp32 multiplier per tensor, as research/nvfp4_train.py.
Scales here are plain row-major (rows, K/16), not cuBLAS's swizzled layout: only these routines read them.

Rows ("padded rows"): each (word, choice) slot s = word * k + j gets one row; rows are sorted by expert and each
expert's run is filled up to a multiple of 16 with empty rows (no word), so a block of 16 rows never holds two
experts' words (the weight gradients' blocks). route() builds the tables; MP (the number of rows) is an upper bound
fixed by the sizes, so nothing waits for the processor."""
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mxfp4_train as _MX  # noqa: E402  (the rounding and random-number pieces, as nvfp4_train)
import nvfp4_train as _NV  # noqa: E402

F8_MAX, F4_MAX = 448.0, 6.0
CODE = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def ceil16(n):
    return -(-n // 16) * 16


def multiplier(t, bound=1.0):
    """The tensor's fp32 multiplier (as nvfp4_train.quant): its largest size x bound / (448 x 6), as a 1-element tensor."""
    lo, hi = torch.aminmax(t.reshape(-1))
    return (torch.maximum(hi, -lo).float() * bound / (F8_MAX * F4_MAX)).clamp_min(1e-30).reshape(1)


# ---------------------------------------------------------------- converters
@triton.jit
def _rowq(x_ptr, src_ptr, q_ptr, s_ptr, g_ptr, d_ptr, R, sx, rpg, seed_ptr, KP: tl.constexpr, BR: tl.constexpr,
          BK: tl.constexpr, SR: tl.constexpr, GATHER: tl.constexpr, DEQ: tl.constexpr):
    """Row form: blocks of 16 along each row (KP numbers, a multiple of 16). Row r reads x row src[r] (GATHER; -1: an
    empty row) or row r; multiplier g[r // rpg]. Same rounding as nvfp4_train._quant2's row form."""
    pr, pk = tl.program_id(0), tl.program_id(1)
    rows = pr * BR + tl.arange(0, BR)
    cols = pk * BK + tl.arange(0, BK)
    rok = rows < R
    if GATHER:
        src = tl.load(src_ptr + rows, mask=rok, other=-1)
        ok = rok & (src >= 0)
        src = tl.where(ok, src, 0).to(tl.int64)
    else:
        ok = rok
        src = rows.to(tl.int64)
    x = tl.load(x_ptr + src[:, None] * sx + cols[None, :], mask=ok[:, None] & (cols[None, :] < KP), other=0.0).to(tl.float32)
    g = tl.load(g_ptr + rows // rpg, mask=rok, other=1.0)
    xb = tl.reshape(x, (BR, BK // 16, 16))
    s8 = tl.minimum(tl.maximum(tl.math.div_rn(tl.math.div_rn(tl.max(tl.abs(xb), axis=2), 6.0), g[:, None]), 0.015625),
                    448.0).to(tl.float8e4nv)
    v = xb * tl.math.div_rn(tl.math.div_rn(1.0, g)[:, None], s8.to(tl.float32))[:, :, None]
    u = v
    if SR:
        u = tl.reshape(_MX._u01(tl.load(seed_ptr), rows[:, None] * KP + cols[None, :]), (BR, BK // 16, 16))
    code = tl.reshape(_MX._fp4(v, u, SR), (BR, BK))
    lo, hi = tl.split(tl.reshape(code, (BR, BK // 2, 2)))
    jc = pk * (BK // 2) + tl.arange(0, BK // 2)
    tl.store(q_ptr + rows[:, None].to(tl.int64) * (KP // 2) + jc[None, :], (lo | (hi << 4)).to(tl.uint8),
             mask=rok[:, None] & (jc[None, :] < KP // 2))
    sc = pk * (BK // 16) + tl.arange(0, BK // 16)
    tl.store(s_ptr + rows[:, None].to(tl.int64) * (KP // 16) + sc[None, :], s8.to(tl.uint8, bitcast=True),
             mask=rok[:, None] & (sc[None, :] < KP // 16))
    if DEQ:   # the numbers as the multiplies read them, 32-bit (as nvfp4_train._quant: value x (scale x multiplier))
        c = code & 7
        val = tl.where(c < 2, c * 0.5, tl.where(c < 4, 1.0 + (c - 2) * 0.5, tl.where(c < 6, c - 2.0, 4.0 + (c - 6) * 2.0)))
        val = tl.where(code >= 8, -val, val)
        val = tl.reshape(tl.reshape(val, (BR, BK // 16, 16)) * (s8.to(tl.float32) * g[:, None])[:, :, None], (BR, BK))
        tl.store(d_ptr + rows[:, None].to(tl.int64) * KP + cols[None, :], val, mask=rok[:, None] & (cols[None, :] < KP))


def rowq(x, g, sr=False, src=None, rpg=None, rows=None, deq=None):
    """x (.., KP) -> codes (R, KP/2) uint8, scales (R, KP/16) uint8 (e4m3 bits), blocks of 16 along each row. g: the
    multiplier(s) (1 element, or one per rpg rows). src (R,) int32: row r reads x row src[r] (-1: empty row).
    deq: a 32-bit tensor of R x KP numbers to receive the decoded values."""
    KP = x.shape[-1]
    assert KP % 16 == 0
    x2 = x.reshape(-1, KP)
    R = rows if rows is not None else (src.shape[0] if src is not None else x2.shape[0])
    q = torch.empty(R, KP // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(R, KP // 16, dtype=torch.uint8, device=x.device)
    BR, BK = 32, 64
    _rowq[(triton.cdiv(R, BR), triton.cdiv(KP, BK))](
        x2, src if src is not None else q, q, s, g, deq if deq is not None else q, R, x2.stride(0), rpg or max(R, 1),
        _NV.seed_tensor(x.device), KP=KP, BR=BR, BK=BK, SR=sr, GATHER=src is not None, DEQ=deq is not None, num_warps=4)
    if sr:
        _NV.seed_tensor(x.device).add_(1)   # (the seed lives in GPU memory: CUDA graphs, see nvfp4_train)
    return q, s


@triton.jit
def _colq(x_ptr, src_ptr, qt_ptr, st_ptr, h_ptr, g_ptr, MP, C, sx, seed_ptr, post, BC: tl.constexpr, SR: tl.constexpr,
          RHT: tl.constexpr, GATHER: tl.constexpr):
    """Transposed form: row c of the output = column c of x over the MP rows, blocks of 16 along the rows (this tile's
    16 rows), optionally mixed by the 16-point random-sign Hadamard first (x post), as nvfp4_train._quant2's
    transposed form. Plain scales (C, MP/16)."""
    pm, pc = tl.program_id(0), tl.program_id(1)
    rows = pm * 16 + tl.arange(0, 16)
    cols = pc * BC + tl.arange(0, BC)
    if GATHER:
        src = tl.load(src_ptr + rows, mask=rows < MP, other=-1)
        ok = src >= 0
        src = tl.where(ok, src, 0).to(tl.int64)
    else:
        ok = rows < MP
        src = rows.to(tl.int64)
    x = tl.load(x_ptr + src[:, None] * sx + cols[None, :], mask=ok[:, None] & (cols[None, :] < C), other=0.0)
    gt = tl.load(g_ptr)
    if RHT:
        r16 = tl.arange(0, 16)
        y = tl.dot(tl.load(h_ptr + r16[:, None] * 16 + r16[None, :]), x.to(tl.bfloat16)) * post
    else:
        y = x.to(tl.float32)
    yt = tl.trans(y)                                                                        # (BC, 16)
    s8t = tl.minimum(tl.maximum(tl.math.div_rn(tl.math.div_rn(tl.max(tl.abs(yt), axis=1), 6.0), gt), 0.015625),
                     448.0).to(tl.float8e4nv)
    vt = yt * tl.math.div_rn(tl.math.div_rn(1.0, gt), s8t.to(tl.float32))[:, None]
    ut = vt
    if SR:
        ut = _MX._u01(tl.load(seed_ptr) ^ 0x5BD1E995, cols[:, None] * MP + rows[None, :])
    codet = _MX._fp4(vt, ut, SR)
    lot, hit = tl.split(tl.reshape(codet, (BC, 8, 2)))
    jt = pm * 8 + tl.arange(0, 8)
    tl.store(qt_ptr + cols[:, None].to(tl.int64) * (MP // 2) + jt[None, :], (lot | (hit << 4)).to(tl.uint8),
             mask=cols[:, None] < C)
    tl.store(st_ptr + cols.to(tl.int64) * (MP // 16) + pm, s8t.to(tl.uint8, bitcast=True), mask=cols < C)


def colq(x, g, MP, sr=False, rht=True, post=1.0, src=None):
    """x (rows, C) -> transposed codes (C, MP/2), scales (C, MP/16): blocks of 16 along the MP rows (row r: x row
    src[r], -1 empty, or row r), Hadamard-mixed (rht) x post. g: the multiplier for the mixed values (bound 16 x post)."""
    C = x.shape[1]
    assert MP % 16 == 0
    qt = torch.empty(C, MP // 2, dtype=torch.uint8, device=x.device)
    st = torch.empty(C, MP // 16, dtype=torch.uint8, device=x.device)
    BC = 64
    _colq[(MP // 16, triton.cdiv(C, BC))](x, src if src is not None else qt, qt, st, _NV.hadamard16(x.device), g, MP, C,
                                         x.stride(0), _NV.seed_tensor(x.device), post, BC=BC, SR=sr, RHT=rht,
                                         GATHER=src is not None, num_warps=4)
    if sr:
        _NV.seed_tensor(x.device).add_(1)
    return qt, st


def decode(q, s, g):
    """Codes (R, K/2) + plain scales (R, K/16) + multiplier(s) -> fp32 values (R, K) (checks and the reference)."""
    code = torch.stack([q & 15, q >> 4], -1).reshape(q.shape[0], -1).long()
    v = CODE.to(q.device)[code]
    sc = s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    return v * (sc * (g.reshape(-1, 1).float() if g.numel() > 1 else g.float()))   # (the order nvfp4_train uses)


def unswizzle(s, R, K):
    """cuBLAS's swizzled scales (nvfp4_train's layout) -> plain (R, K/16): checks against today's converters."""
    r = torch.arange(R, device=s.device).view(-1, 1)
    c = torch.arange(K // 16, device=s.device).view(1, -1)
    ncb = -(-(K // 16) // 4)
    ri = r % 128
    return s.reshape(-1)[((r // 128) * ncb + c // 4) * 512 + (ri % 32) * 16 + (ri // 32) * 4 + c % 4]


# ---------------------------------------------------------------- the rows: slots sorted by expert, runs padded to 16
def route(sel, E):
    """sel (N, k): each word's chosen experts. Returns counts (E,), slot_of_row (MP,) int32 (-1: an empty row),
    row_of_slot (N k,), seg (2, E) int32 (each expert's first row, its run length incl. the empty rows), expert_of_row
    (MP,) (E for rows past every run), MP."""
    N, k = sel.shape
    M = N * k
    MP = ceil16(M + 15 * E)
    dev = sel.device
    ids = sel.reshape(-1)
    counts = torch.zeros(E, dtype=torch.long, device=dev).scatter_add_(0, ids, torch.ones_like(ids))
    pc = (counts + 15) // 16 * 16
    pstart = torch.cumsum(pc, 0) - pc
    order = ids.to(torch.uint8).argsort(stable=True)
    e_sorted = ids[order]
    prow = pstart[e_sorted] + (torch.arange(M, device=dev) - (torch.cumsum(counts, 0) - counts)[e_sorted])
    slot_of_row = torch.full((MP,), -1, dtype=torch.int32, device=dev).scatter_(0, prow, order.to(torch.int32))
    row_of_slot = torch.empty(M, dtype=torch.long, device=dev).scatter_(0, order, prow)
    seg = torch.stack([pstart, pc]).to(torch.int32).contiguous()
    expert_of_row = torch.full((MP,), E, dtype=torch.long, device=dev).scatter_(0, prow, e_sorted)
    return counts, slot_of_row, row_of_slot, seg, expert_of_row, MP


# ---------------------------------------------------------------- the multiplies
# Row multiply: every row r of expert e's run times expert e's matrix B_e (NB rows of K numbers): out[r, n] =
# sum_K A[row(r)] B_e[n] (both NVFP4, x their multipliers). A's row: the word (slot // k, GATHER) or r itself; A's
# scales plain (rows, K/16) or cuBLAS's swizzled layout (SWZ: nvfp4_train.quant2's row form, NCB scale-column blocks).
# EPI 0: out (words, NOUT) 32-bit, zeroed: each row's result added at its word (atomic; with k = 2 the two adds give
#        the same sum in either order).
# EPI 1 (up rows + SwiGLU): B_e rows [0, HALF) are the gate rows, [HALF, 2 HALF) the up rows (F + empty each);
#        pg, pu = the two sums + bias; out = a = silu(pg) pu gw[slot] (MP, HALF) bf16, aux = (pg | pu) (MP, 2 HALF) bf16;
#        DENSE: a also at dense[word, e F + j] (today's per-word layout, zeroed); amax[0] = the largest |a| (atomic).
# EPI 2 (down columns, backward): the sum is dA (the gradient of a); with aux = (pg | pu) and gw: out = (dpg | dpu)
#        (MP, 2 HALF) bf16, part[r, pn] = this tile's share of gw's gradient (sum_j dA h); DENSE: dpg at
#        dense[word, e F + j] and dpu at dense[word, E F + e F + j]; amax[0] = the largest |dpg|, |dpu|.
@triton.jit
def _gmm_rows(a_ptr, as_ptr, ag_ptr, src_ptr, b_ptr, bs_ptr, bg_ptr, seg_ptr, out_ptr, aux_ptr, bias_ptr, gw_ptr,
              part_ptr, dense_ptr, amax_ptr, NOUT, NT, NCB, KCH: tl.constexpr, K: tl.constexpr, NB: tl.constexpr,
              HALF: tl.constexpr, F: tl.constexpr, E: tl.constexpr, EPI: tl.constexpr, GATHER: tl.constexpr,
              SWZ: tl.constexpr, DENSE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0)
    t = tl.program_id(1)
    e = 0
    first = 0
    cum = 0
    for i in tl.static_range(E):   # the tile schedule: expert i's run takes ceil(run / BM) tiles
        here = t >= cum
        e = tl.where(here, i, e)
        first = tl.where(here, cum, first)
        cum += (tl.load(seg_ptr + E + i) + BM - 1) // BM
    if t >= cum:
        return
    r0 = tl.load(seg_ptr + e)
    rm = r0 + (t - first) * BM + tl.arange(0, BM)
    inrun = rm < r0 + tl.load(seg_ptr + E + e)
    slot = tl.load(src_ptr + rm, mask=inrun, other=-1)
    has = slot >= 0
    word = tl.where(has, slot // KCH, 0).to(tl.int64)
    if GATHER:
        arow = word
    else:
        arow = rm.to(tl.int64)
    rn = pn * BN + tl.arange(0, BN)
    brow = (e * NB + rn).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BK):
        rk2 = k0 // 2 + tl.arange(0, BK // 2)
        rg = k0 // 16 + tl.arange(0, BK // 16)
        mk2 = rk2 < K // 2
        mg = rg < K // 16
        a = tl.load(a_ptr + arow[:, None] * (K // 2) + rk2[None, :], mask=has[:, None] & mk2[None, :], other=0)
        if SWZ:
            ri = arow[:, None] % 128
            soff = ((arow[:, None] // 128) * NCB + rg[None, :] // 4) * 512 + (ri % 32) * 16 + (ri // 32) * 4 + rg[None, :] % 4
            sa = tl.load(as_ptr + soff, mask=has[:, None] & mg[None, :], other=0)
        else:
            sa = tl.load(as_ptr + arow[:, None] * (K // 16) + rg[None, :], mask=has[:, None] & mg[None, :], other=0)
        b = tl.load(b_ptr + brow[:, None] * (K // 2) + rk2[None, :], mask=(rn[:, None] < NB) & mk2[None, :], other=0)
        sb = tl.load(bs_ptr + brow[:, None] * (K // 16) + rg[None, :], mask=(rn[:, None] < NB) & mg[None, :], other=0)
        sa8 = sa.to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa8, "e2m1", b.T, sb.to(tl.float8e4nv, bitcast=True), "e2m1", acc)
        if EPI == 1:   # the up rows, HALF further down
            b2 = tl.load(b_ptr + (brow + HALF)[:, None] * (K // 2) + rk2[None, :], mask=(rn[:, None] < HALF) & mk2[None, :], other=0)
            sb2 = tl.load(bs_ptr + (brow + HALF)[:, None] * (K // 16) + rg[None, :], mask=(rn[:, None] < HALF) & mg[None, :], other=0)
            acc2 = tl.dot_scaled(a, sa8, "e2m1", b2.T, sb2.to(tl.float8e4nv, bitcast=True), "e2m1", acc2)
    scale = tl.load(ag_ptr) * tl.load(bg_ptr)
    if EPI == 0:
        tl.atomic_add(out_ptr + word[:, None] * NOUT + rn[None, :], acc * scale, mask=has[:, None] & (rn[None, :] < NOUT))
    else:
        mj = inrun[:, None] & (rn[None, :] < HALF)
        md = has[:, None] & (rn[None, :] < F)
        rm64 = rm.to(tl.int64)[:, None]
        gw = tl.load(gw_ptr + tl.where(has, slot, 0), mask=has, other=0.0)
        if EPI == 1:
            pg = acc * scale + tl.load(bias_ptr + e * 2 * HALF + rn, mask=rn < HALF, other=0.0)[None, :]
            pu = acc2 * scale + tl.load(bias_ptr + e * 2 * HALF + HALF + rn, mask=rn < HALF, other=0.0)[None, :]
            pg = tl.where(has[:, None], pg, 0.0)
            pu = tl.where(has[:, None], pu, 0.0)
            h = (pg * tl.sigmoid(pg) * pu * gw[:, None]).to(tl.bfloat16)
            tl.store(out_ptr + rm64 * HALF + rn[None, :], h, mask=mj)
            tl.store(aux_ptr + rm64 * (2 * HALF) + rn[None, :], pg.to(tl.bfloat16), mask=mj)
            tl.store(aux_ptr + rm64 * (2 * HALF) + HALF + rn[None, :], pu.to(tl.bfloat16), mask=mj)
            if DENSE:
                tl.store(dense_ptr + word[:, None] * (E * F) + e * F + rn[None, :], h, mask=md)
            hm = tl.where(mj, tl.abs(h.to(tl.float32)), 0.0)
            tl.atomic_max(amax_ptr, tl.max(tl.max(hm, axis=1), axis=0))
        else:
            da = tl.where(has[:, None], acc * scale, 0.0)
            pg = tl.load(aux_ptr + rm64 * (2 * HALF) + rn[None, :], mask=mj, other=0.0).to(tl.float32)
            pu = tl.load(aux_ptr + rm64 * (2 * HALF) + HALF + rn[None, :], mask=mj, other=0.0).to(tl.float32)
            s = tl.sigmoid(pg)
            dh = da * gw[:, None]
            tl.store(part_ptr + rm.to(tl.int64) * NT + pn, tl.sum(da * (pg * s * pu), axis=1), mask=inrun)
            dpg = (dh * pu * (s * (1 + pg * (1 - s)))).to(tl.bfloat16)
            dpu = (dh * pg * s).to(tl.bfloat16)
            tl.store(out_ptr + rm64 * (2 * HALF) + rn[None, :], dpg, mask=mj)
            tl.store(out_ptr + rm64 * (2 * HALF) + HALF + rn[None, :], dpu, mask=mj)
            if DENSE:
                tl.store(dense_ptr + word[:, None] * (2 * E * F) + e * F + rn[None, :], dpg, mask=md)
                tl.store(dense_ptr + word[:, None] * (2 * E * F) + E * F + e * F + rn[None, :], dpu, mask=md)
            hm = tl.where(mj, tl.maximum(tl.abs(dpg.to(tl.float32)), tl.abs(dpu.to(tl.float32))), 0.0)
            tl.atomic_max(amax_ptr, tl.max(tl.max(hm, axis=1), axis=0))


def gmm_rows(a, as_, ag, slot_of_row, b, bs, bg, seg, k, epi, gather, MP, NOUT=None, nwords=None, bias=None,
             gw=None, aux=None, swz=False, dense_rows=None, F=None, BM=None, BN=64, BK=128, num_warps=4,
             num_stages=None):
    """See _gmm_rows. a (rows, K/2) codes, as_ (rows, K/16) or swizzled (swz); b (E, NB, K/2), bs (E, NB, K/16); ag, bg
    1-element. dense_rows: with EPI 1 / 2, also write today's per-word layout with that many rows (>= words; zeroed).
    Returns EPI 0: out (nwords, NOUT); EPI 1: (a, pre, amax, dense); EPI 2: (d(pre), gw's gradient per row, amax, dense).
    With dense_rows, rows past every expert's run are left unwritten in a, pre and d(pre) (nothing reads them then).
    Tile sizes: the fastest of 72 timed at the combined run's shapes (work/scratch/tools/tune_fast4_gpu.py, 1 Dec):
    EPI 1 BM 128 + 2 stages (141 -> 130 us), EPI 2 2 stages (288 -> 211 us), EPI 0 as it was."""
    E, NB, K = b.shape[0], b.shape[1], b.shape[2] * 2
    BM = BM or (128 if epi == 1 else 64)
    num_stages = num_stages or (3 if epi == 0 else 2)
    HALF = NB // 2 if epi == 1 else NB
    F = F or HALF
    dev = a.device
    NT = 1
    part = dense = amax = None
    if epi == 0:
        out = torch.zeros(nwords, NOUT, device=dev)
        grid_n = triton.cdiv(NOUT, BN)
    else:
        amax = torch.zeros(1, device=dev)
        fresh = torch.empty if dense_rows else torch.zeros   # (each expert's own words: colq reads every row)
        out = fresh(MP, HALF if epi == 1 else 2 * HALF, device=dev, dtype=torch.bfloat16)
        if epi == 1:
            aux = torch.empty(MP, 2 * HALF, device=dev, dtype=torch.bfloat16)
        grid_n = triton.cdiv(HALF, BN)
        if epi == 2:
            NT = grid_n
            part = torch.empty(MP, NT, device=dev)
        if dense_rows:
            dense = torch.zeros(dense_rows, (1 if epi == 1 else 2) * E * F, device=dev, dtype=torch.bfloat16)
    ncb = -(-(K // 16) // 4)
    _gmm_rows[(grid_n, triton.cdiv(MP, BM) + E)](
        a, as_, ag, slot_of_row, b, bs, bg, seg, out, aux if aux is not None else out, bias if bias is not None else out,
        gw if gw is not None else out, part if part is not None else out, dense if dense is not None else out,
        amax if amax is not None else out, NOUT or 0, NT, ncb, KCH=k, K=K, NB=NB, HALF=HALF, F=F, E=E, EPI=epi,
        GATHER=gather, SWZ=swz, DENSE=dense is not None, BM=BM, BN=BN, BK=BK, num_warps=num_warps, num_stages=num_stages)
    if epi == 0:
        return out
    return (out, aux, amax, dense) if epi == 1 else (out, part.sum(1), amax, dense)


# Weight multiply: for each expert e, C_e = A^T[:, run_e] B^T[:, run_e]^T, the sum over e's own rows (words); A^T
# (C1, MP/2) and B^T (C2, MP/2) are transposed forms (colq). MAP 0: the down columns' gradient, (C1, E F): column
# e F + n2 (n2 < F). MAP 1: the up rows' gradient, (2 E F, C2): row e F + n1 (gate, n1 < F) or E F + e F + n1 - HALF
# (up, HALF <= n1 < HALF + F).
@triton.jit
def _gmm_w(a_ptr, as_ptr, ag_ptr, b_ptr, bs_ptr, bg_ptr, seg_ptr, out_ptr, MP, C1, C2, E: tl.constexpr,
           F: tl.constexpr, HALF: tl.constexpr, MAP: tl.constexpr, BN1: tl.constexpr, BN2: tl.constexpr,
           BK: tl.constexpr):
    e = tl.program_id(0)
    n1 = tl.program_id(1) * BN1 + tl.arange(0, BN1)
    n2 = tl.program_id(2) * BN2 + tl.arange(0, BN2)
    l0 = tl.load(seg_ptr + e)
    L = tl.load(seg_ptr + E + e)
    acc = tl.zeros((BN1, BN2), dtype=tl.float32)
    for k0 in range(0, L, BK):
        kk2 = k0 // 2 + tl.arange(0, BK // 2)
        kg = k0 // 16 + tl.arange(0, BK // 16)
        m2 = kk2 < L // 2
        mg = kg < L // 16
        a = tl.load(a_ptr + n1[:, None].to(tl.int64) * (MP // 2) + l0 // 2 + kk2[None, :], mask=(n1[:, None] < C1) & m2[None, :], other=0)
        sa = tl.load(as_ptr + n1[:, None].to(tl.int64) * (MP // 16) + l0 // 16 + kg[None, :], mask=(n1[:, None] < C1) & mg[None, :], other=0)
        b = tl.load(b_ptr + n2[:, None].to(tl.int64) * (MP // 2) + l0 // 2 + kk2[None, :], mask=(n2[:, None] < C2) & m2[None, :], other=0)
        sb = tl.load(bs_ptr + n2[:, None].to(tl.int64) * (MP // 16) + l0 // 16 + kg[None, :], mask=(n2[:, None] < C2) & mg[None, :], other=0)
        acc = tl.dot_scaled(a, sa.to(tl.float8e4nv, bitcast=True), "e2m1", b.T, sb.to(tl.float8e4nv, bitcast=True), "e2m1", acc)
    val = (acc * (tl.load(ag_ptr) * tl.load(bg_ptr))).to(tl.bfloat16)
    if MAP == 0:
        tl.store(out_ptr + n1[:, None].to(tl.int64) * (E * F) + e * F + n2[None, :], val, mask=(n1[:, None] < C1) & (n2[None, :] < F))
    else:
        row = tl.where(n1 < HALF, e * F + n1, E * F + e * F + n1 - HALF)
        okr = (n1 < F) | ((n1 >= HALF) & (n1 < HALF + F))
        tl.store(out_ptr + row[:, None].to(tl.int64) * C2 + n2[None, :], val, mask=okr[:, None] & (n2[None, :] < C2))


def gmm_w(at, ats, atg, bt, bts, btg, seg, MP, F, mapping, BN1=64, BN2=64, BK=128):
    """See _gmm_w: the experts' weight gradients from transposed forms over each expert's own rows."""
    E = seg.shape[1]
    C1, C2 = at.shape[0], bt.shape[0]
    HALF = ceil16(F)
    out = torch.empty((C1, E * F) if mapping == 0 else (2 * E * F, C2), device=at.device, dtype=torch.bfloat16)
    _gmm_w[(E, triton.cdiv(C1, BN1), triton.cdiv(C2, BN2))](at, ats, atg, bt, bts, btg, seg, out, MP, C1, C2, E=E, F=F,
                                                            HALF=HALF, MAP=mapping, BN1=BN1, BN2=BN2, BK=BK, num_warps=4)
    return out


# ---------------------------------------------------------------- the weights' 4-bit copies (once per update)
def _conv(t, g, deq=None):   # t (P, E, rows, K): rows of K numbers, one multiplier per P
    q, s = rowq(t.contiguous(), g, rpg=t.shape[1] * t.shape[2], deq=deq)
    return q.view(*t.shape[:-1], -1), s.view(*t.shape[:-1], -1)


def _multipliers(T):   # (P, R, C) -> one multiplier per matrix (P,), as nvfp4_train.quant, in one pass
    lo, hi = torch.aminmax(T.reshape(T.shape[0], -1), dim=1)
    return (torch.maximum(hi, -lo) / (F8_MAX * F4_MAX)).clamp_min(1e-30)


def up_copies(wup, E):
    """The stored up rows (.., 2 E F, W) -> 4-bit copies with one multiplier per matrix (largest size / 2688, as
    today): (uq, us, ug) per expert (.., E, 2 HALF, W) [gate 156 + 4 empty | up 156 + 4 empty], blocks along W (as
    today: the same numbers as nvfp4_train.quant); (utq, uts, utg) turned round per expert (.., E, W, 2 HALF), blocks
    along the expert's own 2 x 160 (new). Also the up rows as the multiplies read them (decoded, .., 2 E F, W)."""
    lead = wup.shape[:-2]
    EF, W = wup.shape[-2] // 2, wup.shape[-1]
    up = wup.reshape(-1, 2 * EF, W).float()
    P, F = up.shape[0], EF // E
    HALF = ceil16(F)
    g = _multipliers(up)
    R = up.new_zeros(P, E, 2 * HALF, W)
    R[:, :, :F] = up[:, :EF].reshape(P, E, F, W)
    R[:, :, HALF:HALF + F] = up[:, EF:].reshape(P, E, F, W)
    deq = torch.empty_like(R)
    uq, us = _conv(R, g, deq)
    utq, uts = _conv(R.transpose(-1, -2), g)
    deq = torch.cat([deq[:, :, :F].reshape(P, EF, W), deq[:, :, HALF:HALF + F].reshape(P, EF, W)], 1)
    view = lambda t: t.reshape(tuple(lead) + tuple(t.shape[1:]))   # noqa: E731
    return (view(uq), view(us), view(g), view(utq), view(uts), view(g)), deq.reshape(wup.shape)


def down_copies(wdown, E):
    """The stored down columns (.., W, E F) -> (dq, ds, dg) per expert (.., E, W, HALF), blocks along the expert's own
    156 + 4 empty (new); (dtq, dts, dtg) turned round per expert (.., E, HALF, W), blocks along W (as today). Also the
    down columns as the multiplies read them (decoded, .., W, E F)."""
    lead = wdown.shape[:-2]
    W, EF = wdown.shape[-2], wdown.shape[-1]
    dn = wdown.reshape(-1, W, EF).float()
    P, F = dn.shape[0], EF // E
    HALF = ceil16(F)
    g = _multipliers(dn)
    D = dn.new_zeros(P, E, W, HALF)
    D[..., :F] = dn.reshape(P, W, E, F).permute(0, 2, 1, 3)
    deq = torch.empty_like(D)
    dq, ds = _conv(D, g, deq)
    dtq, dts = _conv(D.transpose(-1, -2), g)
    deq = deq[..., :F].permute(0, 2, 1, 3).reshape(wdown.shape)
    view = lambda t: t.reshape(tuple(lead) + tuple(t.shape[1:]))   # noqa: E731
    return (view(dq), view(ds), view(g), view(dtq), view(dts), view(g)), deq


def weight_copies(wup, wdown, E):
    """Both matrices' copies (checks): (up copies, down copies, the down columns decoded)."""
    u, _ = up_copies(wup, E)
    d, deq = down_copies(wdown, E)
    return u, d, deq


# ---------------------------------------------------------------- the experts, both passes
def _bias_rows(bup, E, F, HALF):
    """The up rows' bias (2 E F,) -> per expert (E, 2 HALF) [gate 156 + 4 zeros | up 156 + 4 zeros] in 32-bit."""
    b = bup.new_zeros(E, 2 * HALF, dtype=torch.float32)
    if bup.numel():
        b[:, :F] = bup[:E * F].float().view(E, F)
        b[:, HALF:HALF + F] = bup[E * F:].float().view(E, F)
    return b


def _pad128(t):   # rows filled up to a multiple of 128 with zeros (cuBLAS's layout, as nvfp4_train._fwd4)
    fill = -t.shape[0] % 128
    return torch.cat([t, t.new_zeros(fill, t.shape[1])]) if fill else t


def _g(amax, bound=1.0):   # a multiplier from a largest size (1-element)
    return (amax * bound / (F8_MAX * F4_MAX)).clamp_min(1e-30)


@torch.library.custom_op("nvx::fwd", mutates_args=())
def _fwd(x: torch.Tensor, bup: torch.Tensor, gw: torch.Tensor, sel: torch.Tensor, uq: torch.Tensor, us: torch.Tensor,
         ug: torch.Tensor, dq: torch.Tensor, ds: torch.Tensor, dg: torch.Tensor, F: int, dense: bool
         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Guess pass: x (N, W) 16-bit, sel (N, k) the chosen experts, gw (N k,) their weights -> y (N, W) 32-bit (the k
    experts' results added, no down bias), and what the correct pass reads. dense (the owner's choice): the weight
    gradients' blocks of 16 words as today (16 neighbouring words of the batch, zeros for words that did not choose
    the expert; today's converter and cuBLAS); otherwise each expert's own words."""
    N, W = x.shape
    k = sel.shape[1]
    E, HALF = uq.shape[0], uq.shape[1] // 2
    counts, slot_of_row, row_of_slot, seg, eor, MP = route(sel, E)
    bias = _bias_rows(bup, E, F, HALF)
    if dense:   # x's row form (table row 1, as today) and its mixed turned-round form (row 7, as today): one read
        xq, xs, xg, xtq, xts, xtg = _NV.quant2(_pad128(x), rht=True, post=1 / 16)
        a, pre, amax, a_dense = gmm_rows(xq, xs, xg, slot_of_row, uq, us, ug, seg, k, 1, True, MP, bias=bias, gw=gw,
                                         swz=True, dense_rows=xq.shape[0], F=F)            # row 2 + SwiGLU + weight
    else:
        xg = multiplier(x)
        xq, xs = rowq(x, xg)
        a, pre, amax, _ = gmm_rows(xq, xs, xg, slot_of_row, uq, us, ug, seg, k, 1, True, MP, bias=bias, gw=gw, F=F)
    ga = _g(amax)
    aq, as_ = rowq(a, ga)                                                    # row 3: h, the expert's own 156 + 4
    y = gmm_rows(aq, as_, ga, slot_of_row, dq, ds, dg, seg, k, 0, False, MP, NOUT=W, nwords=N)   # row 4
    if dense:   # h in today's per-word layout, mixed and turned round (row 7, as today)
        atq, ats, atg = _NV.quant2(a_dense, rht=True, post=1 / 16, g=torch.cat([ga, ga]))[3:]
        xtg, atg = xtg.clone(), atg.clone()
    else:
        src = torch.where(slot_of_row >= 0, slot_of_row // k, -1).to(torch.int32)
        xtq, xts = colq(x, xg, MP, post=1 / 16, src=src)                     # row 7: x over each expert's own words
        atq, ats = colq(a, ga, MP, post=1 / 16)                              # row 7: h over each expert's own words
        xtg, atg = xg.reshape(()).clone(), ga.reshape(()).clone()
    return y, pre, slot_of_row, row_of_slot, seg, eor, counts, xtq, xts, xtg, atq, ats, atg


@_fwd.register_fake
def _(x, bup, gw, sel, uq, us, ug, dq, ds, dg, F, dense):
    N, W = x.shape
    k = sel.shape[1]
    E, HALF = uq.shape[0], uq.shape[1] // 2
    MP = ceil16(N * k + 15 * E)
    NP = -(-N // 128) * 128
    u8 = lambda *s: x.new_empty(*s, dtype=torch.uint8)   # noqa: E731
    f0 = lambda: x.new_empty((), dtype=torch.float32)   # noqa: E731
    if dense:
        xt = (u8(W, NP // 2), u8(_NV.scale_size(W, NP)), f0())
        at = (u8(E * F, NP // 2), u8(_NV.scale_size(E * F, NP)), f0())
    else:
        xt = (u8(W, MP // 2), u8(W, MP // 16), f0())
        at = (u8(HALF, MP // 2), u8(HALF, MP // 16), f0())
    return (x.new_empty(N, W, dtype=torch.float32), x.new_empty(MP, 2 * HALF, dtype=torch.bfloat16),
            x.new_empty(MP, dtype=torch.int32), x.new_empty(N * k, dtype=torch.long), x.new_empty(2, E, dtype=torch.int32),
            x.new_empty(MP, dtype=torch.long), x.new_empty(E, dtype=torch.long), *xt, *at)


@torch.library.custom_op("nvx::bwd", mutates_args=())
def _bwd(dy: torch.Tensor, pre: torch.Tensor, gw: torch.Tensor, slot_of_row: torch.Tensor, row_of_slot: torch.Tensor,
         seg: torch.Tensor, eor: torch.Tensor, xtq: torch.Tensor, xts: torch.Tensor, xtg: torch.Tensor,
         atq: torch.Tensor, ats: torch.Tensor, atg: torch.Tensor, utq: torch.Tensor, uts: torch.Tensor,
         utg: torch.Tensor, dtq: torch.Tensor, dts: torch.Tensor, dtg: torch.Tensor, F: int, dense: bool
         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Correct pass: dy (N, W) 16-bit -> dx (N, W) 32-bit, the up rows' gradient (2 E F, W) and the down columns'
    (W, E F) in 16-bit, the up bias's (2 E F,) and the gate weights' (N k,) in 32-bit."""
    N, W = dy.shape
    M = row_of_slot.shape[0]
    k = M // N
    MP = slot_of_row.shape[0]
    E, HALF = utq.shape[0], pre.shape[1] // 2
    if dense:   # dy's row form (row 5, random rounding) and its mixed turned-round form (row 7): one read, as today
        dyq, dys, dyg, dytq, dyts, dytg = _NV.quant2(_pad128(dy), sr=True, rht=True)
        dpre, dgw_row, amax, dup = gmm_rows(dyq, dys, dyg, slot_of_row, dtq, dts, dtg, seg, k, 2, True, MP, gw=gw,
                                            aux=pre, swz=True, dense_rows=dyq.shape[0], F=F)
    else:
        dyg = multiplier(dy)
        dyq, dys = rowq(dy, dyg, sr=True)                                    # row 5: dy along W, random (as today)
        dpre, dgw_row, amax, _ = gmm_rows(dyq, dys, dyg, slot_of_row, dtq, dts, dtg, seg, k, 2, True, MP, gw=gw,
                                          aux=pre, F=F)
    gdp = _g(amax)
    dpq, dps = rowq(dpre, gdp, sr=True)                                      # row 6: the expert's own 2 x 160
    dx = gmm_rows(dpq, dps, gdp, slot_of_row, utq, uts, utg, seg, k, 0, False, MP, NOUT=W, nwords=N)
    if dense:                                                                # row 7 as today (cuBLAS)
        dwd = _NV._mm4(dytq, dyts, dytg, atq, ats, atg)
        duq, dus, dug = _NV.quant2(dup, sr=True, rht=True, g=torch.cat([gdp, gdp * 16]))[3:]
        dwu = _NV._mm4(duq, dus, dug, xtq, xts, xtg)
    else:
        src = torch.where(slot_of_row >= 0, slot_of_row // k, -1).to(torch.int32)
        dytg = dyg * 16
        dytq, dyts = colq(dy, dytg, MP, sr=True, src=src)                    # row 7: dy over each expert's words
        dwd = gmm_w(dytq, dyts, dytg, atq, ats, atg, seg, MP, F, 0)
        dptg = gdp * 16
        dptq, dpts = colq(dpre, dptg, MP, sr=True)                           # row 7: d(pre) over each expert's words
        dwu = gmm_w(dptq, dpts, dptg, xtq, xts, xtg, seg, MP, F, 1)
    if dense:   # the up bias's gradient: today's per-word layout added over the words (zeros where not chosen)
        dbup = dup.sum(0, dtype=torch.float32)
    else:
        onehot = (eor[None, :] == torch.arange(E, device=eor.device)[:, None]).to(torch.bfloat16)   # (E, MP)
        db = torch.mm(onehot, dpre, out_dtype=torch.float32)                                         # each expert's rows
        dbup = torch.cat([db[:, :F].reshape(-1), db[:, HALF:HALF + F].reshape(-1)])
    return dx, dwu, dwd, dbup, dgw_row[row_of_slot]


@_bwd.register_fake
def _(dy, pre, gw, slot_of_row, row_of_slot, seg, eor, xtq, xts, xtg, atq, ats, atg, utq, uts, utg, dtq, dts, dtg, F, dense):
    N, W = dy.shape
    E = utq.shape[0]
    return (dy.new_empty(N, W, dtype=torch.float32), dy.new_empty(2 * E * F, W, dtype=torch.bfloat16),
            dy.new_empty(W, E * F, dtype=torch.bfloat16), dy.new_empty(2 * E * F, dtype=torch.float32),
            dy.new_empty(row_of_slot.shape[0], dtype=torch.float32))


class _Fast4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wup, wdown, bup, gw, sel, uq, us, ug, utq, uts, utg, dq, ds, dg, dtq, dts, dtg, dense):
        (y, pre, slot_of_row, row_of_slot, seg, eor, counts, xtq, xts, xtg, atq, ats, atg) = torch.ops.nvx.fwd(
            x, bup if bup is not None else x.new_empty(0), gw, sel, uq, us, ug, dq, ds, dg, wdown.shape[1] // uq.shape[0],
            dense)
        ctx.save_for_backward(wup, wdown, pre, gw, slot_of_row, row_of_slot, seg, eor, xtq, xts, xtg, atq, ats, atg,
                              utq, uts, utg, dtq, dts, dtg)
        ctx.has_b, ctx.xdtype, ctx.F, ctx.dense = bup is not None, x.dtype, wdown.shape[1] // uq.shape[0], dense
        ctx.mark_non_differentiable(counts)
        return y, counts

    @staticmethod
    def backward(ctx, dy, _dcounts):
        (wup, wdown, pre, gw, slot_of_row, row_of_slot, seg, eor, xtq, xts, xtg, atq, ats, atg,
         utq, uts, utg, dtq, dts, dtg) = ctx.saved_tensors
        dx, dwu, dwd, dbup, dgw = torch.ops.nvx.bwd(dy.to(torch.bfloat16).contiguous(), pre, gw, slot_of_row,
                                                    row_of_slot, seg, eor, xtq, xts, xtg, atq, ats, atg, utq, uts,
                                                    utg, dtq, dts, dtg, ctx.F, ctx.dense)
        return (dx.to(ctx.xdtype), dwu.to(wup.dtype), dwd.to(wdown.dtype), dbup if ctx.has_b else None, dgw,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None)


def experts(x, Wup, bup, Wdown, sel, gw, dense=True):
    """The experts' feed-forward (no down bias): x (N, W) 16-bit; Wup = (up rows (2 E F, W), uq, us, ug, utq, uts,
    utg), Wdown = (down columns (W, E F), dq, ds, dg, dtq, dts, dtg) (weight_copies, one loop's: ug etc. 1-element);
    sel (N, k) the chosen experts, gw (N k,) 32-bit their weights. Returns y (N, W) 32-bit and each expert's count.
    The up rows and down columns carry the gradients (straight-through, as nvfp4_train.linear). dense (the owner's
    choice, 1 Dec): the weight gradients with today's blocks of 16 neighbouring words (see _fwd). dense=False puts
    each expert's own words together instead: 44% less GPU time per call than today against 15%, but the up rows'
    gradient 28.0% off the exact sum against 27.6% (work/scratch/tools/check_fast4_gpu.py, row7_blocks_gpu.py)."""
    one = lambda t: t.reshape(-1) if t.dim() == 0 else t   # noqa: E731  (multipliers as 1-element tensors)
    return _Fast4.apply(x.contiguous(), Wup[0], Wdown[0], bup, gw.contiguous(), sel.contiguous(),
                        *(one(t) for t in Wup[1:]), *(one(t) for t in Wdown[1:]), dense)


if __name__ == "__main__":   # converter checks (GPU): byte for byte against today's converters
    torch.manual_seed(0)
    dev = "cuda"
    ok = True
    for name, x in (("random, 512 wide", torch.randn(1024, 512, device=dev, dtype=torch.bfloat16)),
                    ("x 0.02, 1248 wide", torch.randn(256, 1248, device=dev, dtype=torch.bfloat16) * 0.02)):
        R, K = x.shape
        g = multiplier(x)
        q, s = rowq(x, g)
        q0, s0, g0 = _NV.quant(x)                                   # today's (stage 1, cuBLAS layout)
        same = torch.equal(q, q0) and torch.equal(s, unswizzle(s0, R, K)) and torch.equal(g.reshape(()), g0)
        ok &= same
        print(f"row form vs nvfp4_train.quant, {name}: codes, scales, multiplier identical: {same}", flush=True)
        _, _, _, qt0, st0, gt0 = _NV.quant2(x, rht=True, post=1 / 16)      # today's mixed transposed form
        gt = multiplier(x, 16 / 16)
        qt, st = colq(x, gt, R, rht=True, post=1 / 16)
        same = torch.equal(qt, qt0) and torch.equal(st, unswizzle(st0, K, R)) and torch.equal(gt.reshape(()), gt0)
        ok &= same
        print(f"mixed transposed form vs nvfp4_train.quant2, {name}: identical: {same}", flush=True)
    x = torch.full((64, 512), 0.3, device=dev, dtype=torch.bfloat16)   # random rounding: right on average
    x[:, ::16] = 6.0
    g = multiplier(x)
    m = torch.stack([decode(*rowq(x, g, sr=True), g)[:, 1:16].mean() for _ in range(50)]).mean()
    print(f"random rounding: 0.3 stored as {float(m):.4f} on average", flush=True)
    ok &= abs(float(m) - 0.3) < 0.003
    print("ALL OK" if ok else "MISMATCH", flush=True)
