"""NVFP4 for training on this laptop (1 Dec; owner: "find a way to train MXFP4 here" -> MXFP4's real multiply needs
FBGEMM GenAI, which has no Windows package; NVFP4's runs through torch's own scaled_mm, so NVFP4 it is).

NVFP4 = every number 4 bits (FP4: sign + one of 0, 0.5, 1, 1.5, 2, 3, 4, 6), each run of 16 numbers along a row with
one 8-bit multiplier (e4m3), and one 32-bit multiplier for the whole matrix: 4.5 bits per number.

Stage 1 (the helper's recipe): only the forward multiply runs in FP4, both sides converted. The two backward
multiplies stay 16-bit, straight-through: input gradient from the de-converted weight, weight gradient from the
original input. Rounding to nearest (ties to even), as torchao's reference converter, which quant() matches bit for bit.

    quant(x)                       x (B, M, K) or (M, K) -> packed fp4 (.., M, K/2) uint8, swizzled scales, per-matrix fp32
    linear(x, W, bias)             W a tensor: F.linear. W = (w, wq, ws, wg): FP4 forward, 16-bit backward.
                                   W = (w, wq, ws, wg, wtq, wts, wtg): stage 2, both backward multiplies in NVFP4 too.
    python -P research/nvfp4_train.py      self-check against torchao and 16-bit, and timing (GPU)"""
import importlib.util
import os
import torch
import torch.nn.functional as F
import triton
_tcc = os.path.join(os.path.dirname(importlib.util.find_spec("triton").origin), "runtime", "tcc", "tcc.exe")
if os.name == "nt" and os.path.exists(_tcc):   # Triton's own C compiler (see research/lab.py, 1 Dec)
    os.environ.setdefault("CC", _tcc)
import triton.language as tl

F8_MAX, F4_MAX, E4M3_EPS = 448.0, 6.0, 0.015625   # = torchao's F8E4M3_MAX, F4_E2M1_MAX, E4M3_EPS
_INV2688 = tl.constexpr((torch.tensor(1.0) / torch.tensor(F8_MAX * F4_MAX)).item())   # 32-bit 1 / (448 x 6)
FP4X2, F8 = torch.float4_e2m1fn_x2, torch.float8_e4m3fn
BW, SWZ = F.ScalingType.BlockWise1x16, F.SwizzleType.SWIZZLE_32_4_4
TW, NOSWZ = F.ScalingType.TensorWise, F.SwizzleType.NO_SWIZZLE


@triton.jit
def _quant(x_ptr, q_ptr, s_ptr, d_ptr, g_ptr, M, K, NCB, SZ, BM: tl.constexpr, BK: tl.constexpr, DEQ: tl.constexpr):
    pm, pk, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = pm * BM + tl.arange(0, BM)
    cols = pk * BK + tl.arange(0, BK)
    inside = (rows[:, None] < M) & (cols[None, :] < K)
    x = tl.load(x_ptr + b * M * K + rows[:, None] * K + cols[None, :], mask=inside, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + b)
    xb = tl.reshape(x, (BM, BK // 16, 16))
    bs = tl.math.div_rn(tl.max(tl.abs(xb), axis=2), 6.0)                     # block max / 6
    s8 = tl.minimum(tl.maximum(tl.math.div_rn(bs, g), 0.015625), 448.0).to(tl.float8e4nv)
    s32 = s8.to(tl.float32)
    v = xb * tl.math.div_rn(tl.math.div_rn(1.0, g), s32)[:, :, None]
    a = tl.minimum(tl.abs(v), 6.0)
    c = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
         + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32))   # nearest, ties to even
    neg = tl.cast(v, tl.int32, bitcast=True) < 0
    code = tl.reshape(c + 8 * neg.to(tl.int32), (BM, BK))
    lo, hi = tl.split(tl.reshape(code, (BM, BK // 2, 2)))
    qc = pk * (BK // 2) + tl.arange(0, BK // 2)
    tl.store(q_ptr + b * M * (K // 2) + rows[:, None] * (K // 2) + qc[None, :], (lo | (hi << 4)).to(tl.uint8),
             mask=(rows[:, None] < M) & (qc[None, :] < K // 2))
    sc = pk * (BK // 16) + tl.arange(0, BK // 16)                            # cuBLAS's 32x4x4 scale layout
    ri = rows[:, None] % 128
    off = ((rows[:, None] // 128) * NCB + sc[None, :] // 4) * 512 + (ri % 32) * 16 + (ri // 32) * 4 + sc[None, :] % 4
    tl.store(s_ptr + b * SZ + off, s8.to(tl.uint8, bitcast=True), mask=(rows[:, None] < M) & (sc[None, :] < K // 16))
    if DEQ:   # the de-converted numbers (fp32): the weight the backward pass and the straight-through copy use
        val = tl.where(c < 2, c * 0.5, tl.where(c < 4, 1.0 + (c - 2) * 0.5, tl.where(c < 6, c - 2.0, 4.0 + (c - 6) * 2.0)))
        val = tl.where(neg, -val, val) * (s32 * g)[:, :, None]
        tl.store(d_ptr + b * M * K + rows[:, None] * K + cols[None, :], tl.reshape(val, (BM, BK)), mask=inside)


def scale_size(M, K):
    return (-(-M // 128) * 128) * (-(-(K // 16) // 4) * 4)


def quant(x, deq=None):
    """x (B, M, K) or (M, K), K a multiple of 16. Each matrix gets its own fp32 multiplier (its largest size / 2688).
    Returns packed (.., M, K/2) uint8, scales (.., padded M * padded K/16) uint8 (e4m3 bits), multipliers (B,) fp32.
    deq: an fp32 tensor shaped like x to receive the de-converted numbers."""
    one = x.dim() == 2
    x3 = (x.unsqueeze(0) if one else x).contiguous()
    B, M, K = x3.shape
    assert K % 16 == 0
    lo, hi = torch.aminmax(x3.view(B, -1), dim=1)   # one read, no |x| copy (x3.abs().amax() wrote one)
    g = (torch.maximum(hi, -lo).float() / (F8_MAX * F4_MAX)).clamp_min(1e-30)   # torchao's per_tensor_amax_to_scale
    q = torch.empty(B, M, K // 2, dtype=torch.uint8, device=x.device)
    SZ = scale_size(M, K)
    pad = M % 128 or (K // 16) % 4
    s = (torch.zeros if pad else torch.empty)(B, SZ, dtype=torch.uint8, device=x.device)
    BM, BK = 64, 64
    _quant[(triton.cdiv(M, BM), triton.cdiv(K, BK), B)](x3, q, s, x3 if deq is None else deq, g, M, K,
                                                       -(-(K // 16) // 4), SZ, BM=BM, BK=BK, DEQ=deq is not None)
    return (q[0], s[0], g[0]) if one else (q, s, g)


def _fp4_mm(x, wq, ws, wg):   # x (M, K) 16-bit; wq (N, K/2), ws scales, wg () -> (M, N) bf16
    M = x.shape[0]
    fill = -M % 128   # ponytail: rows filled up to 128 for any odd row count (scoring); measure if it ever matters
    if fill:
        x = torch.cat([x, x.new_zeros(fill, x.shape[1])])
    xq, xs, xg = quant(x)
    # both multipliers inside the one call (the matrix-wide one as a second, TensorWise scale): a separate
    # "out * (xg * wg)" pass took longer than the FP4 multiply itself (0.30 ms against 0.12 at 16384 x 1536)
    out = F.scaled_mm(xq.view(FP4X2), wq.view(FP4X2).t(), [xs.view(F8), xg], [BW, TW], [ws.view(F8), wg], [BW, TW],
                      swizzle_a=[SWZ, NOSWZ], swizzle_b=[SWZ, NOSWZ], output_dtype=torch.bfloat16)
    return out[:M] if fill else out


@torch.library.custom_op("nvfp4::linear", mutates_args=())
def _linear(x: torch.Tensor, w: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, wg: torch.Tensor) -> torch.Tensor:
    return _fp4_mm(x, wq, ws, wg)


@_linear.register_fake
def _(x, w, wq, ws, wg):
    return x.new_empty(x.shape[0], w.shape[0], dtype=torch.bfloat16)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _backward(ctx, grad):   # straight-through, 16-bit: as F.linear's backward with the de-converted weight
    x, w = ctx.saved_tensors
    grad = grad.to(torch.bfloat16)
    return grad @ w.to(torch.bfloat16), (grad.t() @ x).to(w.dtype), None, None, None


_linear.register_autograd(_backward, setup_context=_setup)


# ---- stage 2 (1 Dec, owner: "okay try NVFP4"): both backward multiplies in NVFP4 too, the same recipe as the MXFP4
# model (mxfp4_train stage 2), on NVFP4's blocks of 16: input gradient dx = dy W from dy (random rounding, blocks of
# 16 along its rows) and a transposed 4-bit copy of W made once per update; weight gradient dW = dy^T x from both
# transposed (blocks of 16 along the positions), mixed first by a 16-point random-sign Hadamard transform (as in
# NVIDIA's NVFP4 recipe), dy rounded at random, x to nearest. One read of a tensor writes both forms (quant2).
# The matrix-wide multiplier of a mixed form uses a bound (16 x max for the unscaled +-1 transform; x 1/16 on the x
# side), so it needs no second pass over the data.
import sys as _sys   # noqa: E402
if os.path.dirname(os.path.abspath(__file__)) not in _sys.path:   # run as a script with -P: find mxfp4_train next door
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mxfp4_train as _MX   # noqa: E402  (the rounding and random-number pieces: the same rounding as MXFP4)
from triton.language.extra.cuda import libdevice as _ld   # noqa: E402  (float -> int, round half to even)


@triton.jit
def _rne3(c):
    """A block scale already clamped to [1/64, 448] -> (its e4m3 byte, that e4m3 value in fp32): rounded to nearest,
    ties to even, at 3 mantissa bits, on the bit pattern. The same two numbers as .to(tl.float8e4nv) and back (2 Dec:
    checked on every fp32 in the range, work/scratch/tools/check_quant2_fast_gpu.py), in 7 instructions."""
    b = c.to(tl.int32, bitcast=True)
    r = (b + 0x7FFFF + ((b >> 20) & 1)) >> 20
    return r - 960, (r << 20).to(tl.float32, bitcast=True)


@triton.jit
def _fp4(v, u, SR: tl.constexpr):
    """= mxfp4_train._fp4 (scaled values -> FP4 codes 0..15, sign in bit 3) in fewer instructions (2 Dec: the same
    code on all 2^32 bit patterns, nearest and random). With (grid step, first code) = (0.5, 0) below 2, (1, 2) below
    4, (2, 4) up to 6: nearest = round-half-even(a / step) + first code; random = min(floor(a / step + u), 4 | 4 | 3)
    + first code (the min: u can round up to exactly 1, and the old chain capped that the same way)."""
    a = tl.minimum(tl.abs(v), 6.0)
    lt2 = a < 2.0
    lt4 = a < 4.0
    inv = tl.where(lt2, 2.0, tl.where(lt4, 1.0, 0.5))
    off = tl.where(lt2, 0, tl.where(lt4, 2, 4))
    if SR:
        c = tl.minimum((a * inv + u).to(tl.int32), tl.where(lt4, 4, 3)) + off
    else:
        c = _ld.float2int_rn(a * inv) + off
    return c + ((v.to(tl.int32, bitcast=True) >> 28) & 8)


@triton.jit
def _max8(t, N: tl.constexpr):
    """(N, 8) -> (N, 1): the largest of each row, as tl.max. Written with splits (and _rep8 with joins): a reduce / a
    plain broadcast puts the registers in a differently named layout, and the compiler then moves the tensor-core
    result through shared memory twice and computes the column scale twice (2 Dec: 595 -> 544 instructions per
    thread, the transposed form alone 14.1 -> 13.3 us at 8192 x 512)."""
    a, b = tl.split(tl.reshape(t, (N, 4, 2)))
    a, b = tl.split(tl.reshape(tl.maximum(a, b), (N, 2, 2)))
    a, b = tl.split(tl.reshape(tl.maximum(a, b), (N, 1, 2)))
    return tl.maximum(a, b)


@triton.jit
def _rep8(t, N: tl.constexpr):
    """(N, 1) -> (N, 8): each row's value 8 times (register copies; see _max8)."""
    t = tl.reshape(tl.join(t, t), (N, 2))
    t = tl.reshape(tl.join(t, t), (N, 4))
    return tl.reshape(tl.join(t, t), (N, 8))


@triton.jit
def _quant2(x_ptr, q_ptr, s_ptr, qt_ptr, st_ptr, h_ptr, a_ptr, g_ptr, M, K, NCB, NCBT, seed_ptr, post, gmul,
            BK: tl.constexpr, SR: tl.constexpr, RHT: tl.constexpr, MASK: tl.constexpr, GIN: tl.constexpr,
            GT: tl.constexpr):
    """One 16-row by BK-column tile of x, both forms (2 Dec, rewritten for speed: the same bytes as before in about
    half the instructions with nearest rounding, three quarters with random rounding, whose two random-number hashes
    per number stay; work/scratch/tools/check_quant2_fast_gpu.py compares it with the 1 Dec kernel).
    Row form: a thread owns whole blocks of 16 (two 8-wide loads), so block maximum, scale, codes and the 8 packed
    bytes never leave it. Transposed form: H x on the tensor cores exactly as before (the same instruction on the
    same operands: its rounding is the card's), then split into even / odd rows, which lands the result in
    one-thread-per-column registers; column maximum, scale, codes and packing stay there too.
    GIN: the two multipliers come in (g_ptr[0], g_ptr[1]); otherwise they are made here from the largest size
    (a_ptr), as quant2 made them before with four small GPU calls, and the first program writes them out."""
    pk, pm = tl.program_id(0), tl.program_id(1)   # (the launch grid runs along a tile row of x first, as x lies in memory)
    if GIN:
        g = tl.load(g_ptr)
        gt = tl.load(g_ptr + 1)
    else:
        amax = tl.load(a_ptr)
        amax = tl.where(amax != amax, float("inf"), amax)   # (a NaN largest size counts as infinite, as absmax's)
        g = tl.maximum(amax * _INV2688, 1e-30)             # torchao's per_tensor_amax_to_scale, the way torch
        gt = tl.maximum((amax * gmul) * _INV2688, 1e-30)   # divides by a number: times its 32-bit reciprocal
        if (pm == 0) & (pk == 0):
            tl.store(g_ptr, g)
            tl.store(g_ptr + GT, gt)
    rg = tl.math.div_rn(1.0, g)
    rgt = tl.math.div_rn(1.0, gt)
    seed = tl.load(seed_ptr)   # (random rounding: the seed lives in GPU memory, stepped after every use)
    rows = pm * 16 + tl.arange(0, 16)
    e8 = tl.arange(0, 8)
    two = tl.arange(0, 2)
    # ---- row form (blocks of 16 along K): as quant()
    sc = pk * (BK // 16) + tl.arange(0, BK // 16)                               # this tile's blocks
    idx = rows[:, None, None] * K + sc[None, :, None] * 16 + e8[None, None, :]  # first half of every block
    if MASK:
        m2 = (rows[:, None] < M) & (sc[None, :] < K // 16)
        m3 = m2[:, :, None] & (e8[None, None, :] < 8)
        xa = tl.load(x_ptr + idx, mask=m3, other=0.0).to(tl.float32)
        xb = tl.load(x_ptr + idx + 8, mask=m3, other=0.0).to(tl.float32)
    else:
        xa = tl.load(x_ptr + idx).to(tl.float32)
        xb = tl.load(x_ptr + idx + 8).to(tl.float32)
    bmax = tl.maximum(tl.max(tl.abs(xa), axis=2), tl.max(tl.abs(xb), axis=2))
    s8, s32 = _rne3(tl.minimum(tl.maximum(tl.math.div_rn(tl.math.div_rn(bmax, 6.0), g), 0.015625), 448.0))
    r = tl.math.div_rn(rg, s32)[:, :, None]
    va = xa * r
    vb = xb * r
    ua = va
    ub = vb
    if SR:
        ua = _MX._u01(seed, idx)
        ub = _MX._u01(seed, idx + 8)
    sh = (4 * e8)[None, None, :]
    w = tl.join(tl.sum(_fp4(va, ua, SR) << sh, axis=2), tl.sum(_fp4(vb, ub, SR) << sh, axis=2))   # 2 words = 8 bytes per block
    qi = (rows[:, None] * (K // 8) + sc[None, :] * 2)[:, :, None] + two[None, None, :]
    ri = rows[:, None] % 128
    off = ((rows[:, None] // 128) * NCB + sc[None, :] // 4) * 512 + (ri % 32) * 16 + (ri // 32) * 4 + sc[None, :] % 4
    q32 = q_ptr.to(tl.pointer_type(tl.int32))
    if MASK:
        tl.store(q32 + qi, w, mask=m2[:, :, None] & (two[None, None, :] < 2))
        tl.store(s_ptr + off, s8.to(tl.uint8), mask=m2)
    else:
        tl.store(q32 + qi, w)
        tl.store(s_ptr + off, s8.to(tl.uint8))
    # ---- transposed form (row k of the output = column k of x; blocks of 16 along M = this tile's 16 rows)
    cols = pk * BK + tl.arange(0, BK)
    if MASK:
        x = tl.load(x_ptr + rows[:, None] * K + cols[None, :], mask=(rows[:, None] < M) & (cols[None, :] < K), other=0.0)
    else:
        x = tl.load(x_ptr + rows[:, None] * K + cols[None, :])
    if RHT:
        r16 = tl.arange(0, 16)
        y = tl.dot(tl.load(h_ptr + r16[:, None] * 16 + r16[None, :]), x.to(tl.bfloat16)) * post
    else:
        y = x.to(tl.float32)
    ye, yo = tl.split(tl.reshape(tl.trans(y), (BK, 8, 2)))                      # (BK, 8): rows 0, 2, .. / 1, 3, ..
    s8t, s32t = _rne3(tl.minimum(tl.maximum(tl.math.div_rn(tl.math.div_rn(
        _max8(tl.maximum(tl.abs(ye), tl.abs(yo)), BK), 6.0), gt), 0.015625), 448.0))
    rt = _rep8(tl.math.div_rn(rgt, s32t), BK)
    ve = ye * rt
    vo = yo * rt
    ue = ve
    uo = vo
    if SR:
        ie = cols[:, None] * M + (pm * 16 + 2 * e8)[None, :]
        ue = _MX._u01(seed ^ 0x5BD1E995, ie)
        uo = _MX._u01(seed ^ 0x5BD1E995, ie + 1)
    b = (_fp4(ve, ue, SR) | (_fp4(vo, uo, SR) << 4)).to(tl.uint8)               # (BK, 8): a column's 8 bytes
    rk = cols % 128
    offt = (((cols // 128) * NCBT + pm // 4) * 512 + (rk % 32) * 16 + (rk // 32) * 4 + pm % 4)[:, None]
    qp = qt_ptr + cols[:, None] * (M // 2) + (pm * 8 + e8)[None, :]
    if MASK:
        tl.store(qp, b, mask=cols[:, None] < K)
        tl.store(st_ptr + offt, s8t.to(tl.uint8), mask=cols[:, None] < K)
    else:
        tl.store(qp, b)
        tl.store(st_ptr + offt, s8t.to(tl.uint8))


_H16 = {}
_SEED_T = {}   # device -> the random-rounding seed, a 1-element int64 GPU tensor (1 Dec, for CUDA graphs: a recorded
#               GPU program replays its arguments unchanged, so a seed passed from the processor would repeat every
#               step; one kept in GPU memory and stepped on the GPU after every use keeps changing)


def _dev(dev):
    dev = torch.device(dev)
    return torch.device(dev.type, torch.cuda.current_device()) if dev.type == "cuda" and dev.index is None else dev


def seed_tensor(dev):
    dev = _dev(dev)
    if dev not in _SEED_T:
        _SEED_T[dev] = torch.tensor([_MX._seed()], dtype=torch.int64, device=dev)
    return _SEED_T[dev]


def prepare(dev):
    """Make the tables the converters read (the mixing table, the seed) before any CUDA-graph recording starts, so
    they never live in a recording's own memory (30 Nov: a mixing table made during recording broke it)."""
    hadamard16(dev)
    seed_tensor(dev)


def hadamard16(dev):
    """One 16-position block's mixing, unnormalised: diag(random signs) x Hadamard(16), +-1 (exact in 16-bit);
    h^T h = 16 I, so one side of the weight gradient carries 1/16. Fixed signs (seed 7)."""
    dev = _dev(dev)
    if dev not in _H16:
        h = torch.ones(1, 1)
        for _ in range(4):
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
        d = torch.randint(0, 2, (16,), generator=torch.Generator().manual_seed(7)).float() * 2 - 1
        _H16[dev] = (d[:, None] * h).to(dev, torch.bfloat16).contiguous()
    return _H16[dev]


@triton.jit
def _absmax(x_ptr, n, out_ptr, NB, BLOCK: tl.constexpr):
    offs = (NB - 1 - tl.program_id(0)).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)   # from the end of x backwards
    v = tl.abs(tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float32))
    bad = tl.sum((v != v).to(tl.int32), axis=0) > 0
    tl.atomic_max(out_ptr, tl.where(bad, float("inf"), tl.max(v, axis=0)))


def absmax(x):
    """The largest |x| (1-element, 32-bit) in one pass: the same number as torch.aminmax's, faster on wide tensors
    (1 Dec, work/scratch/tools/tune_quant2_gpu.py: 8192 x 2496 122 -> 98 us, 8192 x 1248 64 -> 47 us). A NaN gives
    infinity, so the converted numbers turn into NaN downstream (aminmax gave NaN): a bad tensor stays loud.
    Read from the end backwards (2 Dec): the tensor was written just before, front to back, and the card's cache
    (about 32 MB) still holds its end. Inside one update (time_update_gpu.py --profile) the 384 passes took 7.8 to
    9.2 ms forwards and 6.4 to 7.2 backwards; a pass over the 39 MB tensor (8192 x 2496) 88 -> 54 us. (Replayed
    alone on one cold tensor it is the other way round, 80 against 99 us: time this inside an update.) Blocks of
    4096 for tensors over 16 MB (alone: 8192 x 1248 16 -> 13 us, x 1536 21 -> 16)."""
    n = x.numel()
    block, warps = (16384, 8) if n <= 8 * 2 ** 20 else (4096, 4)
    out = torch.zeros(1, device=x.device)
    nb = triton.cdiv(n, block)
    _absmax[(nb,)](x, n, out, nb, BLOCK=block, num_warps=warps)
    return out


def quant2(x, sr=False, rht=False, post=1.0, g=None):
    """x (M, K) 16-bit, M and K multiples of 16 -> row form (q (M, K/2), s, g) as quant(x) (bit for bit when rounded to
    nearest) and transposed form (qt (K, M/2), st, gt) as quant(x^T), optionally Hadamard-mixed along M, from one read.
    g: the two multipliers if already known (2 elements, as computed here; 1 Dec, research/nvfp4_experts.py)."""
    x = x.contiguous()
    M, K = x.shape
    assert M % 16 == 0 and K % 16 == 0
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=x.device)
    qt = torch.empty(K, M // 2, dtype=torch.uint8, device=x.device)
    s = (torch.zeros if (M % 128 or (K // 16) % 4) else torch.empty)(scale_size(M, K), dtype=torch.uint8, device=x.device)
    st = (torch.zeros if (K % 128 or (M // 16) % 4) else torch.empty)(scale_size(K, M), dtype=torch.uint8, device=x.device)
    # the two multipliers: given, or made inside the converter from the largest size (2 Dec: four small GPU calls
    # less per conversion); the second one sits 16 bytes in (the compiler wants returned tensors 16-byte aligned)
    gin, GT = g is not None, 1 if g is not None else 4
    amax = g if gin else absmax(x)
    if not gin:
        g = torch.empty(8, device=x.device)
    # tile width and warps: timed inside one update (2 Dec, time_update_gpu.py --profile: 64 x 2 warps 20.9 ms per
    # update, 128 x 4 everywhere 21.6); a width that is not a multiple of 64 takes masked 128-wide tiles
    BK, warps = (64, 2) if K % 64 == 0 else (128, 4)
    _quant2[(triton.cdiv(K, BK), M // 16)](x, q, s, qt, st, hadamard16(x.device), amax, g, M, K, -(-(K // 16) // 4),
                                           -(-(M // 16) // 4), seed_tensor(x.device), post, (16.0 if rht else 1.0) * post,
                                           BK=BK, SR=sr, RHT=rht, MASK=bool(K % BK), GIN=gin, GT=GT, num_warps=warps)
    if sr:
        seed_tensor(x.device).add_(1)   # the next random rounding draws new numbers (on the GPU: recordable)
    return q, s, g[0], qt, st, g[GT]


def _mm4(aq, as_, ag, bq, bs, bg):   # A (M, K/2), B (N, K/2) NVFP4 along K -> A B^T (M, N) bf16
    return F.scaled_mm(aq.view(FP4X2), bq.view(FP4X2).t(), [as_.view(F8), ag], [BW, TW], [bs.view(F8), bg], [BW, TW],
                       swizzle_a=[SWZ, NOSWZ], swizzle_b=[SWZ, NOSWZ], output_dtype=torch.bfloat16)


@torch.library.custom_op("nvfp4::fwd4", mutates_args=())
def _fwd4(x: torch.Tensor, w: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, wg: torch.Tensor, wtq: torch.Tensor,
          wts: torch.Tensor, wtg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Guess pass of stage 2: x converted once into both forms (rows filled up to a multiple of 128: zeros); the row
    form multiplies now; the transposed form (Hadamard-mixed, x 1/16) is kept for the weight gradient."""
    M = x.shape[0]
    fill = -M % 128
    if fill:
        x = torch.cat([x, x.new_zeros(fill, x.shape[1])])
    xq, xs, xg, xtq, xts, xtg = quant2(x, rht=True, post=1 / 16)
    out = _mm4(xq, xs, xg, wq, ws, wg)
    # (xtg sits 16 bytes into quant2's little tensor: the compiler wants every returned tensor 16-byte aligned; until
    # 2 Dec it sat 4 bytes in and was copied out here)
    return (out[:M] if fill else out), xtq, xts, xtg


@_fwd4.register_fake
def _(x, w, wq, ws, wg, wtq, wts, wtg):
    M, K = x.shape
    MP = -(-M // 128) * 128
    return (x.new_empty(M, w.shape[0], dtype=torch.bfloat16), x.new_empty(K, MP // 2, dtype=torch.uint8),
            x.new_empty(scale_size(K, MP), dtype=torch.uint8), x.new_empty((), dtype=torch.float32))


@torch.library.custom_op("nvfp4::bwd4", mutates_args=())
def _bwd4(dy: torch.Tensor, wtq: torch.Tensor, wts: torch.Tensor, wtg: torch.Tensor, xtq: torch.Tensor,
          xts: torch.Tensor, xtg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Correct pass of stage 2: dy converted once into both forms (random rounding; the transposed one mixed)."""
    M = dy.shape[0]
    fill = xtq.shape[1] * 2 - M
    if fill:
        dy = torch.cat([dy, dy.new_zeros(fill, dy.shape[1])])
    dq, ds, dg, dtq, dts, dtg = quant2(dy, sr=True, rht=True)
    dx = _mm4(dq, ds, dg, wtq, wts, wtg)
    return (dx[:M] if fill else dx), _mm4(dtq, dts, dtg, xtq, xts, xtg)


@_bwd4.register_fake
def _(dy, wtq, wts, wtg, xtq, xts, xtg):
    return dy.new_empty(dy.shape[0], wtq.shape[0], dtype=torch.bfloat16), dy.new_empty(dy.shape[1], xtq.shape[0], dtype=torch.bfloat16)


def _setup4(ctx, inputs, output):
    ctx.save_for_backward(inputs[1], inputs[5], inputs[6], inputs[7], output[1], output[2], output[3])


def _backward4(ctx, grad, _a, _b, _c):
    w, wtq, wts, wtg, xtq, xts, xtg = ctx.saved_tensors
    dx, dw = _bwd4(grad.to(torch.bfloat16).contiguous(), wtq, wts, wtg, xtq, xts, xtg)
    return dx, dw.to(w.dtype), None, None, None, None, None, None


_fwd4.register_autograd(_backward4, setup_context=_setup4)


def linear(x, W, bias=None):
    if not isinstance(W, tuple):
        return F.linear(x, W, bias)
    w = W[0]
    x2 = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
    out = (_linear(x2, *W) if len(W) == 4 else _fwd4(x2, *W)[0]).view(*x.shape[:-1], w.shape[0])   # 7: stage 2
    # bias in 16-bit, as F.linear under autocast: a 32-bit bias made the output 32-bit, and everything after it
    # (attention, SiLU, the next multiply's input) ran in 32-bit: +45 ms per update (1 Dec profile)
    return out if bias is None else out + bias.to(out.dtype)


if __name__ == "__main__":
    import time
    from torchao.prototype.mx_formats.nvfp4_tensor import nvfp4_quantize, per_tensor_amax_to_scale
    from torchao.prototype.mx_formats.utils import to_blocked
    torch.manual_seed(0)
    dev = "cuda"

    def ref(x):   # torchao's reference converter, swizzled as cuBLAS reads it
        s, q = nvfp4_quantize(x, 16, per_tensor_amax_to_scale(x.abs().amax()))
        return q.view(torch.uint8), to_blocked(s.view(x.shape[0], -1)).view(torch.uint8)

    cases = {"random": torch.randn(256, 512, device=dev, dtype=torch.bfloat16),
             "1248 wide (padded scales)": torch.randn(200, 1248, device=dev, dtype=torch.bfloat16) * 0.02,
             "tiny negatives": -torch.rand(128, 64, device=dev, dtype=torch.bfloat16) * 1e-6 + torch.randn(128, 64, device=dev, dtype=torch.bfloat16)}
    z = torch.randn(128, 512, device=dev, dtype=torch.bfloat16)
    z[3, 16:32] = 0
    cases["one zero block"] = z
    o = torch.randn(128, 512, device=dev, dtype=torch.bfloat16)
    o[5, 7] = 3e4
    cases["one huge outlier"] = o
    for name, x in cases.items():
        q, s, g = quant(x)
        rq, rs = ref(x)
        same = torch.equal(q, rq) and torch.equal(s[:rs.numel()], rs) and not s[rs.numel():].any()
        print(f"  converter vs torchao, {name}: {'bit for bit' if same else 'DIFFERENT'}")
        assert same
    # forward: FP4 multiply = de-converted x times de-converted W (float error only); backward = straight-through
    x = torch.randn(4096, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(1536, 512, device=dev) * 0.03).requires_grad_()
    dw = torch.empty_like(w)
    wq, ws, wg = quant(w.detach(), deq=dw)
    dx = torch.empty(x.shape, device=dev)
    quant(x.detach(), deq=dx)
    out = linear(x, (w, wq, ws, wg))
    want = dx @ dw.t()
    err = float((out.float() - want).norm() / want.norm())
    print(f"  FP4 forward vs de-converted reference: relative error {err:.2e}")
    assert err < 1e-2
    gout = torch.randn_like(out)
    out.backward(gout)
    gx_want, gw_want = gout @ w.detach().bfloat16(), (gout.t() @ x.detach()).float()
    ex = float((x.grad.float() - gx_want.float()).norm() / gx_want.float().norm())
    ew = float((w.grad - gw_want).norm() / gw_want.norm())
    print(f"  backward vs straight-through reference: input {ex:.2e}, weight {ew:.2e}")
    assert ex < 1e-2 and ew < 1e-2
    exact = x.detach().float() @ w.detach().t()
    print(f"  FP4 forward vs exact 32-bit: relative error {float((out.float() - exact).norm() / exact.norm()):.3f}")
    # compile: the op inside a compiled function, forward and backward
    f = torch.compile(lambda x, W: linear(x, W).float().square().mean())
    x.grad = w.grad = None
    f(x, (w, wq, ws, wg)).backward()
    assert x.grad is not None and w.grad is not None and torch.isfinite(w.grad).all()
    print("  compiled forward and backward: OK")
    assert linear(x, (w, wq, ws, wg), torch.zeros(1536, device=dev)).dtype == torch.bfloat16   # a 32-bit bias stays 16-bit out
    print("  32-bit bias: output stays 16-bit, as F.linear under autocast")
    # ---- stage 2 ----
    for M_, K_ in ((4096, 1248), (16384, 512), (384, 2496)):
        xx = torch.randn(M_, K_, device=dev, dtype=torch.bfloat16)
        a2 = quant2(xx)
        a1 = (*quant(xx), *quant(xx.t().contiguous()))
        same = all(torch.equal(u, v) for u, v in zip(a1, a2))
        print(f"  both-forms converter {M_}x{K_} = quant(x) and quant(x^T): {'bit for bit' if same else 'DIFFERENT'}")
        assert same

    def deq(q, s, g, R, C):   # NVFP4 back to fp32 (unswizzled scales)
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=q.device)
        v = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).flatten(1)
        r = torch.arange(R, device=q.device)[:, None]
        c = torch.arange(C // 16, device=q.device)[None, :]
        ri = r % 128
        off = ((r // 128) * (-(-(C // 16) // 4)) + c // 4) * 512 + (ri % 32) * 16 + (ri // 32) * 4 + c % 4
        sc = s.view(F8).float()[off]
        return v * sc.repeat_interleave(16, 1) * g
    xr = torch.randn(64, 512, device=dev) * torch.logspace(-3, 1, 512, device=dev)
    xb16 = xr.bfloat16()
    d_rn = deq(*quant2(xb16)[:3], 64, 512)
    avg = sum(deq(*quant2(xb16, sr=True)[:3], 64, 512) for _ in range(256)) / 256
    b_rn, b_sr = float((d_rn - xb16.float()).norm() / xb16.float().norm()), float((avg - xb16.float()).norm() / xb16.float().norm())
    print(f"  random rounding unbiased: error of the average of 256 = {b_sr:.4f} vs nearest {b_rn:.4f}")
    assert b_sr < b_rn / 4
    hm = hadamard16(dev).float()
    xh = torch.randn(512, 64, device=dev, dtype=torch.bfloat16)
    q2 = quant2(xh, rht=True, post=1 / 16)
    ref_t = (hm @ xh.float().view(32, 16, 64)).reshape(512, 64).t() / 16      # mixed along M, then transposed
    e_h = float((deq(*q2[3:], 64, 512) - ref_t).norm() / ref_t.norm())
    print(f"  Hadamard-mixed transposed form vs the mixed values: {e_h:.3f} (4-bit rounding size)")
    assert e_h < 0.2
    M, N, K = 16384, 2496, 1248
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev) * 0.03
    dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 1e-3
    dy[:, 7] *= 50
    W7 = (w, *quant(w), *quant(w.t().contiguous()))
    xtq_, xts_, xtg_ = _fwd4(x, *W7)[1:]
    dx_ref, dw_ref = dy.float() @ w, dy.float().t() @ x.float()
    outs = [_bwd4(dy, *W7[4:], xtq_, xts_, xtg_) for _ in range(8)]
    e_dx = float((outs[0][0].float() - dx_ref).norm() / dx_ref.norm())
    e_dw = float((outs[0][1].float() - dw_ref).norm() / dw_ref.norm())
    e_dw8 = float((sum(o[1].float() for o in outs) / 8 - dw_ref).norm() / dw_ref.norm())
    print(f"  input gradient vs exact: {e_dx:.3f} | weight gradient vs exact: {e_dw:.3f} (average of 8: {e_dw8:.3f})")
    assert e_dx < 0.3 and e_dw < 0.3 and e_dw8 < e_dw
    x = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(1536, 512, device=dev) * 0.03).requires_grad_()
    W = (w, *quant(w.detach()), *quant(w.detach().t().contiguous()))
    f = torch.compile(lambda x, W: linear(x, W).float().square().mean())
    f(x, W).backward()
    assert x.grad is not None and w.grad is not None and torch.isfinite(w.grad).all() and torch.isfinite(x.grad).all()
    xo = torch.randn(37, 512, device=dev, dtype=torch.bfloat16)
    assert linear(xo, W).shape == (37, 1536)
    print("  stage 2 compiled forward and backward, 37 rows: OK")
    # odd row counts (scoring)
    xo = torch.randn(37, 512, device=dev, dtype=torch.bfloat16)
    eo = float((linear(xo, (w, wq, ws, wg)).float() - linear(torch.cat([xo, xo.new_zeros(91, 512)]), (w, wq, ws, wg))[:37].float()).abs().max())
    print(f"  37 rows: max difference to the same rows padded by hand {eo:.1e}")
    assert eo == 0

    def bench(fn, n=50):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t) / n

    import mxfp4_train as MX
    print("  ms, 16384 tokens, one layer's multiply forward + both backward: 16-bit | NVFP4 stage 2 | MXFP4 stage 2")
    tot = [0.0, 0.0, 0.0]
    for N, K in ((1536, 512), (512, 512), (2496, 512), (512, 1248)):
        xa = torch.randn(16384, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
        wb = (torch.randn(N, K, device=dev) * 0.03).bfloat16().requires_grad_()
        g = torch.randn(16384, N, device=dev, dtype=torch.bfloat16)
        Wn = (wb, *quant(wb.detach().float()), *quant(wb.detach().float().t().contiguous()))
        Wm = (wb, *MX.quant(wb.detach()), *MX.quant(wb.detach().t().contiguous()))
        ts = [bench(lambda: F.linear(xa, wb).backward(g)), bench(lambda: linear(xa, Wn).backward(g)), bench(lambda: MX.linear(xa, Wm).backward(g))]
        tot = [a + b for a, b in zip(tot, ts)]
        print(f"    {N}x{K}: {ts[0]:.3f} | {ts[1]:.3f} | {ts[2]:.3f}")
    print(f"    all four: {tot[0]:.3f} | {tot[1]:.3f} ({tot[0] / tot[1]:.2f}x) | {tot[2]:.3f} ({tot[0] / tot[2]:.2f}x)")
    print("  time per forward multiply (ms), tokens 16384:")
    for N, K in ((1536, 512), (512, 512), (2496, 512), (512, 1248)):
        xa = torch.randn(16384, K, device=dev, dtype=torch.bfloat16)
        wb = torch.randn(N, K, device=dev) * 0.03
        Q = quant(wb)
        wbb = wb.bfloat16()
        t16 = bench(lambda: F.linear(xa, wbb))
        tq = bench(lambda: quant(xa))
        t4 = bench(lambda: _fp4_mm(xa, *Q))
        print(f"    {N}x{K}: 16-bit {t16:.3f} | FP4 incl. converting x {t4:.3f} (converting alone {tq:.3f})")
    print("ALL OK")
