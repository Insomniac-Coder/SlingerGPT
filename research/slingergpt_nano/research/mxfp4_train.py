"""MXFP4 for training on this laptop (1 Dec; owner: "why are you using NVFP4 when I said you use MXFP4", then "Yes go
ahead" to MXFP4 training on Triton's own multiply). PyTorch's MXFP4 multiply is refused on this GPU even on Linux with
FBGEMM GenAI ("only supported in CUDA for B200/B300"); Triton's tl.dot_scaled runs it (work/scratch/tools/
mxfp4_triton_gpu.py: about 3x a 16-bit multiply, right answer).

MXFP4 (OCP MX v1.0) = every number 4 bits (FP4: sign + one of 0, 0.5, 1, 1.5, 2, 3, 4, 6), each run of 32 numbers along a
row with one 8-bit power-of-two multiplier (e8m0): 4.25 bits per number. No whole-matrix multiplier.
Multiplier rule = torchao's to_mx, FLOOR: 2^(floor(log2(block max)) - 2); numbers rounded to nearest (ties to even) and
capped at 6. quant() matches torchao bit for bit. Rows are filled up with zeros to a multiple of 128 numbers (1248 ->
1280): dot_scaled does not compile for 32-wide steps, and zero blocks add exactly nothing.

Stage 1, as NVFP4 (the helper's recipe): forward multiply in MXFP4 (both sides), backward 16-bit straight-through
(input gradient from the de-converted weight, weight gradient from the original input).

Stage 2 (1 Dec, owner: "Yes now" to the backward multiplies in 4-bit too): W = (w, wq, ws, wtq, wts). Both backward
multiplies in MXFP4 (NVIDIA's NVFP4 pretraining recipe carried over to MXFP4):
  input gradient  dx = dy W:     dy in blocks of 32 along its rows, rounded at random (unbiased); W from a second
                                 4-bit copy cut the other way (W transposed, blocks along the output side), made once
                                 per update in the rounding step (round to nearest, as the forward copy).
  weight gradient dW = dy^T x:   blocks along the text positions. Both sides first mixed by the same random-sign 32-point
                                 Hadamard transform along the positions (Q^T Q = I, so dW is unchanged before rounding;
                                 large values are spread out); dy rounded at random, x to nearest.
  Random rounding uses multipliers that never cut the block's largest value (2^ceil(log2(max/6))), so it is unbiased.

    quant(x)            x (B, M, K) or (M, K) -> packed (.., M, Kp/2) uint8, multipliers (.., M, Kp/32) uint8 (e8m0)
    quant_t(x)          x (M, K) -> its transpose's form: packed (K, Mp/2), multipliers (K, Mp/32); optional Hadamard
                        mixing along M and random rounding
    linear(x, W, bias)  W a tensor: F.linear. W = (w, wq, ws): MXFP4 forward, 16-bit backward (stage 1).
                        W = (w, wq, ws, wtq, wts): MXFP4 forward and backward (stage 2).
    python -P research/mxfp4_train.py     self-check against torchao and 16-bit, and timing (GPU)"""
import importlib.util
import os
import torch
import torch.nn.functional as F
import triton
_tcc = os.path.join(os.path.dirname(importlib.util.find_spec("triton").origin), "runtime", "tcc", "tcc.exe")
if os.name == "nt" and os.path.exists(_tcc):   # Triton's own C compiler (see research/lab.py, 1 Dec)
    os.environ.setdefault("CC", _tcc)
import triton.language as tl


def padded(K):
    return -(-K // 128) * 128


@triton.jit
def _exp(amax, SR: tl.constexpr):
    """The block multiplier's power of two (unbiased). Nearest rounding: torchao FLOOR, floor(log2 max) - 2 (the
    largest value may be cut to 6). Random rounding: ceil(log2(max / 6)), nothing cut."""
    if SR:
        rb = tl.cast(tl.math.div_rn(amax, 6.0), tl.int32, bitcast=True)
        e = ((rb >> 23) & 0xFF) - 127 + ((rb & 0x7FFFFF) != 0).to(tl.int32)
    else:
        e = ((tl.cast(amax, tl.int32, bitcast=True) >> 23) & 0xFF) - 127 - 2
    return e


@triton.jit
def _code(a, rnd, SR: tl.constexpr):
    """|v| (capped at 6) -> FP4 code 0..7: nearest with ties to even, or at random between the two neighbours with
    the chance that makes the expected value exact (rnd uniform in [0, 1))."""
    if SR:
        idx = tl.where(a < 2.0, (a * 2.0).to(tl.int32), tl.where(a < 4.0, 4 + (a - 2.0).to(tl.int32), tl.where(a < 6.0, 6, 7)))
        lo = tl.where(idx < 4, idx * 0.5, tl.where(idx < 6, idx - 2.0, tl.where(idx == 6, 4.0, 6.0)))
        hi = tl.where(idx < 4, lo + 0.5, tl.where(idx < 6, lo + 1.0, 6.0))
        p = tl.where(hi > lo, (a - lo) / (hi - lo), 0.0)
        c = idx + (rnd < p).to(tl.int32)
    else:
        c = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
             + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32))
    return c


@triton.jit
def _bytes16(seed, offs):
    """16 random bytes per offset (one Philox draw), as (..., 16) floats in (0, 1): (byte + 0.5) / 256."""
    r0, r1, r2, r3 = tl.randint4x(seed, offs)
    r = tl.join(tl.join(r0, r1), tl.join(r2, r3))                                          # (..., 2, 2)
    b = tl.join(tl.join(r & 255, (r >> 8) & 255), tl.join((r >> 16) & 255, (r >> 24) & 255))
    return (b.to(tl.float32) + 0.5) * (1.0 / 256)


@triton.jit(do_not_specialize=["seed"])
def _quant(x_ptr, q_ptr, s_ptr, d_ptr, M, K, KP, seed, BM: tl.constexpr, BK: tl.constexpr, DEQ: tl.constexpr,
           SR: tl.constexpr):
    pm, pk, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = pm * BM + tl.arange(0, BM)
    cols = pk * BK + tl.arange(0, BK)
    inside = (rows[:, None] < M) & (cols[None, :] < K)
    x = tl.load(x_ptr + b * M * K + rows[:, None] * K + cols[None, :], mask=inside, other=0.0).to(tl.float32)
    xb = tl.reshape(x, (BM, BK // 32, 32))
    amax = tl.max(tl.abs(xb), axis=2)                                                   # (BM, BK/32)
    biased = tl.minimum(tl.maximum(_exp(amax, SR), -127), 128) + 127
    scale = tl.maximum(tl.cast(biased << 23, tl.float32, bitcast=True), 1.1754943508222875e-38)
    v = tl.math.div_rn(xb, scale[:, :, None])
    a = tl.minimum(tl.abs(v), 6.0)
    rnd = a
    if SR:
        o16 = b * M * (K // 16) + rows[:, None] * (K // 16) + (pk * (BK // 16) + tl.arange(0, BK // 16))[None, :]
        rnd = tl.reshape(_bytes16(seed, o16), (BM, BK // 32, 32))
    c = _code(a, rnd, SR)
    neg = tl.cast(v, tl.int32, bitcast=True) < 0
    code = tl.reshape(c + 8 * neg.to(tl.int32), (BM, BK))
    lo, hi = tl.split(tl.reshape(code, (BM, BK // 2, 2)))
    qc = pk * (BK // 2) + tl.arange(0, BK // 2)
    tl.store(q_ptr + b * M * (KP // 2) + rows[:, None] * (KP // 2) + qc[None, :], (lo | (hi << 4)).to(tl.uint8),
             mask=(rows[:, None] < M) & (qc[None, :] < KP // 2))
    sc = pk * (BK // 32) + tl.arange(0, BK // 32)
    tl.store(s_ptr + b * M * (KP // 32) + rows[:, None] * (KP // 32) + sc[None, :], biased.to(tl.uint8),
             mask=(rows[:, None] < M) & (sc[None, :] < KP // 32))
    if DEQ:   # the de-converted numbers (fp32): the weight the backward pass and the straight-through copy use
        val = tl.where(c < 2, c * 0.5, tl.where(c < 4, 1.0 + (c - 2) * 0.5, tl.where(c < 6, c - 2.0, 4.0 + (c - 6) * 2.0)))
        val = tl.where(neg, -val, val) * scale[:, :, None]
        tl.store(d_ptr + b * M * K + rows[:, None] * K + cols[None, :], tl.reshape(val, (BM, BK)), mask=inside)


_SEED = [12345]


def _seed():   # a fresh seed for every random rounding (processor-side counter: no GPU wait)
    _SEED[0] = (_SEED[0] * 1103515245 + 12345) % 2147483647
    return _SEED[0]


def quant(x, deq=None, sr=False):
    """x (B, M, K) or (M, K), K a multiple of 32. Returns packed (.., M, Kp/2) uint8 and e8m0 multipliers
    (.., M, Kp/32) uint8, Kp = K filled up to a multiple of 128 (zeros). deq: fp32 like x, gets the de-converted x.
    sr: random rounding (unbiased) with multipliers that cut nothing."""
    one = x.dim() == 2
    x3 = (x.unsqueeze(0) if one else x).contiguous()
    B, M, K = x3.shape
    assert K % 32 == 0
    KP = padded(K)
    q = torch.empty(B, M, KP // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(B, M, KP // 32, dtype=torch.uint8, device=x.device)
    BM, BK = 32, 128
    _quant[(triton.cdiv(M, BM), KP // BK, B)](x3, q, s, x3 if deq is None else deq, M, K, KP, _seed() if sr else 0,
                                              BM=BM, BK=BK, DEQ=deq is not None, SR=sr, num_warps=4)
    return (q[0], s[0]) if one else (q, s)


@triton.jit(do_not_specialize=["seed"])
def _quant_t(x_ptr, q_ptr, s_ptr, h_ptr, M, K, MP, seed, post, BK: tl.constexpr, RHT: tl.constexpr, SR: tl.constexpr):
    """x (M, K) -> x transposed in MXFP4: row k of the output = column k of x, blocks of 32 along M. One program: 32
    rows of x (one block) by BK columns. RHT: the 32 rows first mixed by h (32 x 32 of +-1 = diag(signs) Hadamard,
    exact in 16-bit) and multiplied by post (1 or 1/32, a power of two: exact)."""
    pm, pk = tl.program_id(0), tl.program_id(1)
    rows = pm * 32 + tl.arange(0, 32)
    cols = pk * BK + tl.arange(0, BK)
    x = tl.load(x_ptr + rows[:, None] * K + cols[None, :], mask=(rows[:, None] < M) & (cols[None, :] < K), other=0.0)
    if RHT:
        r32 = tl.arange(0, 32)
        x = tl.dot(tl.load(h_ptr + r32[:, None] * 32 + r32[None, :]), x.to(tl.bfloat16)) * post
    x = x.to(tl.float32)
    xt = tl.trans(x)                                                                        # (BK, 32)
    amax = tl.max(tl.abs(xt), axis=1)
    biased = tl.minimum(tl.maximum(_exp(amax, SR), -127), 128) + 127
    scale = tl.maximum(tl.cast(biased << 23, tl.float32, bitcast=True), 1.1754943508222875e-38)
    v = tl.math.div_rn(xt, scale[:, None])
    a = tl.minimum(tl.abs(v), 6.0)
    rnd = a
    if SR:
        o16 = cols[:, None] * (MP // 16) + (pm * 2 + tl.arange(0, 2))[None, :]
        rnd = tl.reshape(_bytes16(seed, o16), (BK, 32))
    code = _code(a, rnd, SR) + 8 * (tl.cast(v, tl.int32, bitcast=True) < 0).to(tl.int32)
    lo, hi = tl.split(tl.reshape(code, (BK, 16, 2)))
    j = pm * 16 + tl.arange(0, 16)
    tl.store(q_ptr + cols[:, None] * (MP // 2) + j[None, :], (lo | (hi << 4)).to(tl.uint8), mask=cols[:, None] < K)
    tl.store(s_ptr + cols * (MP // 32) + pm, biased.to(tl.uint8), mask=cols < K)


@triton.jit
def _u01(seed, offs):
    """Uniform (0, 1) per element from (seed, index): murmur3's finaliser, 24 bits. Cheap, and every element gets its
    own number (random rounding needs independent draws, not a perfect generator)."""
    h = offs.to(tl.uint32) * 0x9E3779B1 + seed.to(tl.uint32)
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    return (h >> 8).to(tl.float32) * (1.0 / 16777216) + (0.5 / 16777216)


@triton.jit
def _fp4(v, u, SR: tl.constexpr):
    """Scaled values -> FP4 codes 0..15 (sign in bit 3). Nearest: ties to even (= torchao). Random: floor(a/d + u) d
    with d the grid step at |v| (0.5 below 2, 1 below 4, 2 up to 6): unbiased, capped at 6."""
    a = tl.minimum(tl.abs(v), 6.0)
    if SR:
        inv = tl.where(a < 2.0, 2.0, tl.where(a < 4.0, 1.0, 0.5))
        q = tl.minimum(tl.floor(a * inv + u) / inv, 6.0)
        c = tl.where(q < 2.0, q * 2.0, tl.where(q < 4.0, q + 2.0, tl.where(q < 6.0, 6.0, 7.0))).to(tl.int32)
    else:
        c = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
             + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32))
    return c + 8 * (tl.cast(v, tl.int32, bitcast=True) < 0).to(tl.int32)


@triton.jit(do_not_specialize=["seed"])
def _quant2(x_ptr, q_ptr, s_ptr, qt_ptr, st_ptr, h_ptr, M, K, MP, KP, seed, post, BK: tl.constexpr, SR: tl.constexpr,
            RHT: tl.constexpr):
    """One read of a 32-row by BK-column tile of x (M, K), both 4-bit forms written: the row form (blocks of 32 along
    K, as quant) and the transposed form (blocks of 32 along M, as quant_t, optionally Hadamard-mixed)."""
    pm, pk = tl.program_id(0), tl.program_id(1)
    rows = pm * 32 + tl.arange(0, 32)
    cols = pk * BK + tl.arange(0, BK)
    x = tl.load(x_ptr + rows[:, None] * K + cols[None, :], mask=(rows[:, None] < M) & (cols[None, :] < K), other=0.0)
    # row form
    xb = tl.reshape(x.to(tl.float32), (32, BK // 32, 32))
    biased = tl.minimum(tl.maximum(_exp(tl.max(tl.abs(xb), axis=2), SR), -127), 128) + 127
    rinv = tl.cast((254 - tl.maximum(biased, 1)) << 23, tl.float32, bitcast=True)   # 1 / scale, exact (power of 2)
    u = xb
    if SR:
        u = tl.reshape(_u01(seed, rows[:, None] * KP + cols[None, :]), (32, BK // 32, 32))
    code = tl.reshape(_fp4(xb * rinv[:, :, None], u, SR), (32, BK))
    lo, hi = tl.split(tl.reshape(code, (32, BK // 2, 2)))
    j = pk * (BK // 2) + tl.arange(0, BK // 2)
    tl.store(q_ptr + rows[:, None] * (KP // 2) + j[None, :], (lo | (hi << 4)).to(tl.uint8), mask=rows[:, None] < M)
    js = pk * (BK // 32) + tl.arange(0, BK // 32)
    tl.store(s_ptr + rows[:, None] * (KP // 32) + js[None, :], biased.to(tl.uint8), mask=rows[:, None] < M)
    # transposed form
    if RHT:
        r32 = tl.arange(0, 32)
        y = tl.dot(tl.load(h_ptr + r32[:, None] * 32 + r32[None, :]), x.to(tl.bfloat16)) * post
    else:
        y = x.to(tl.float32)
    yt = tl.trans(y)                                                                        # (BK, 32)
    bt = tl.minimum(tl.maximum(_exp(tl.max(tl.abs(yt), axis=1), SR), -127), 128) + 127
    tinv = tl.cast((254 - tl.maximum(bt, 1)) << 23, tl.float32, bitcast=True)
    ut = yt
    if SR:
        ut = _u01(seed ^ 0x5BD1E995, cols[:, None] * MP + rows[None, :])
    codet = _fp4(yt * tinv[:, None], ut, SR)
    lot, hit = tl.split(tl.reshape(codet, (BK, 16, 2)))
    jt = pm * 16 + tl.arange(0, 16)
    tl.store(qt_ptr + cols[:, None] * (MP // 2) + jt[None, :], (lot | (hit << 4)).to(tl.uint8), mask=cols[:, None] < K)
    tl.store(st_ptr + cols * (MP // 32) + pm, bt.to(tl.uint8), mask=cols < K)


def quant2(x, sr=False, rht=False, post=1.0):
    """x (M, K) 16-bit -> (q (M, Kp/2), s (M, Kp/32)) as quant(x) and (qt (K, Mp/2), st (K, Mp/32)) as quant_t(x),
    from one read of x (rounded nearest: bit for bit the same as quant / quant_t)."""
    x = x.contiguous()
    M, K = x.shape
    MP, KP = padded(M), padded(K)
    q = torch.empty(M, KP // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(M, KP // 32, dtype=torch.uint8, device=x.device)
    qt = torch.empty(K, MP // 2, dtype=torch.uint8, device=x.device)
    st = torch.empty(K, MP // 32, dtype=torch.uint8, device=x.device)
    BK = 128
    _quant2[(MP // 32, KP // BK)](x, q, s, qt, st, hadamard(x.device), M, K, MP, KP, _seed() if sr else 0, post,
                                  BK=BK, SR=sr, RHT=rht, num_warps=4)
    return q, s, qt, st


_H = {}


def hadamard(dev):
    """One 32-row block's mixing, unnormalised: diag(random signs) x Hadamard(32), entries +-1 (exact in 16-bit);
    (h^T h = 32 I, so one side of the weight gradient carries 1/32). Fixed signs (seed 7)."""
    if dev not in _H:
        h = torch.ones(1, 1)
        for _ in range(5):
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
        d = torch.randint(0, 2, (32,), generator=torch.Generator().manual_seed(7)).float() * 2 - 1
        _H[dev] = (d[:, None] * h).to(dev, torch.bfloat16).contiguous()
    return _H[dev]


def quant_t(x, rht=False, sr=False, post=1.0):
    """x (M, K) 16-bit -> (K, Mp/2) packed, (K, Mp/32) e8m0: the transpose of x in MXFP4, blocks of 32 along M.
    rht: mixed by hadamard() and multiplied by post (use 1/32 on exactly one side of a product)."""
    x = x.contiguous()
    M, K = x.shape
    MP = padded(M)
    q = torch.empty(K, MP // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(K, MP // 32, dtype=torch.uint8, device=x.device)
    BK = 64
    _quant_t[(MP // 32, triton.cdiv(K, BK))](x, q, s, hadamard(x.device), M, K, MP, _seed() if sr else 0, post,
                                              BK=BK, RHT=rht, SR=sr, num_warps=4)
    return q, s


@triton.autotune(configs=[triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=st)
                          for bm, bn, bk, w, st in ((128, 128, 128, 4, 3), (128, 128, 64, 4, 3), (128, 64, 128, 4, 3),
                                                    (64, 128, 128, 4, 3), (128, 256, 128, 8, 3), (256, 128, 128, 8, 2),
                                                    (256, 128, 128, 8, 3), (128, 128, 256, 8, 2), (64, 64, 256, 4, 3),
                                                    (128, 64, 128, 4, 2), (64, 128, 256, 4, 2))],
                 key=["M", "N", "KP"])   # 1 Dec: layouts from work/scratch/tools/mxfp4_gemm_tune_gpu.py (+7% per layer)
@triton.jit
def _mm(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, bias_ptr, M, N, KP, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        HAS_BIAS: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, KP, BK):
        kb = k0 // 2 + tl.arange(0, BK // 2)
        ks = k0 // 32 + tl.arange(0, BK // 32)
        a = tl.load(a_ptr + rm[:, None] * (KP // 2) + kb[None, :], mask=rm[:, None] < M, other=0)
        b = tl.load(b_ptr + rn[None, :] * (KP // 2) + kb[:, None], mask=rn[None, :] < N, other=0)
        sa = tl.load(as_ptr + rm[:, None] * (KP // 32) + ks[None, :], mask=rm[:, None] < M, other=127)
        sb = tl.load(bs_ptr + rn[:, None] * (KP // 32) + ks[None, :], mask=rn[:, None] < N, other=127)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    if HAS_BIAS:   # the layer's bias added before the 16-bit result is written (C's 16-bit multiply does the same)
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def _mm_q(aq, as_, bq, bs, bias=None):   # A (M, Kp/2) and B (N, Kp/2) in MXFP4 along Kp -> A B^T (+ bias) (M, N) bf16
    M, N, KP = aq.shape[0], bq.shape[0], aq.shape[1] * 2
    assert bq.shape[1] * 2 == KP
    out = torch.empty(M, N, device=aq.device, dtype=torch.bfloat16)
    _mm[lambda m: (triton.cdiv(M, m["BM"]), triton.cdiv(N, m["BN"]))](aq, as_, bq, bs, out, out if bias is None else bias,
                                                                      M, N, KP, HAS_BIAS=bias is not None)
    return out


def _mx_mm(x, wq, ws):   # x (M, K) 16-bit; wq (N, Kp/2), ws (N, Kp/32) -> (M, N) bf16
    return _mm_q(*quant(x), wq, ws)


@torch.library.custom_op("mxfp4::linear", mutates_args=())
def _linear(x: torch.Tensor, w: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    return _mx_mm(x, wq, ws)


@_linear.register_fake
def _(x, w, wq, ws):
    return x.new_empty(x.shape[0], w.shape[0], dtype=torch.bfloat16)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _backward(ctx, grad):   # straight-through, 16-bit: as F.linear's backward with the de-converted weight
    x, w = ctx.saved_tensors
    grad = grad.to(torch.bfloat16)
    return grad @ w.to(torch.bfloat16), (grad.t() @ x).to(w.dtype), None, None


_linear.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op("mxfp4::dgrad", mutates_args=())
def _dgrad(dy: torch.Tensor, wtq: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
    """dx = dy W in MXFP4: dy (M, N) at random in blocks along N; W from its transposed copy (K, Np/2)."""
    return _mm_q(*quant(dy, sr=True), wtq, wts)


@_dgrad.register_fake
def _(dy, wtq, wts):
    return dy.new_empty(dy.shape[0], wtq.shape[0], dtype=torch.bfloat16)


@torch.library.custom_op("mxfp4::wgrad", mutates_args=())
def _wgrad(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """dW = dy^T x in MXFP4: both along the M positions, Hadamard-mixed; dy at random, x to nearest."""
    return _mm_q(*quant_t(dy, rht=True, sr=True), *quant_t(x, rht=True, post=1 / 32))


@_wgrad.register_fake
def _(dy, x):
    return dy.new_empty(dy.shape[1], x.shape[1], dtype=torch.bfloat16)


@torch.library.custom_op("mxfp4::fwd4", mutates_args=())
def _fwd4(x: torch.Tensor, w: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, wtq: torch.Tensor,
          wts: torch.Tensor, bias: torch.Tensor | None = None, swr: torch.Tensor | None = None,
          swc: torch.Tensor | None = None, swv: torch.Tensor | None = None
          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Guess pass of stage 2: x converted once into both forms; the row form multiplies now, the transposed
    (Hadamard-mixed, x 1/32) form is kept for the weight gradient instead of the 16-bit x.
    Super weights (1 Dec): swr, swc, swv = rows, columns and exact values of the weights kept out of the 4-bit copy;
    their part, x[:, c] w added to output r, is added exactly. The 16-bit x of their columns is returned (kept for
    their exact gradient)."""
    xq, xs, xtq, xts = quant2(x, rht=True, post=1 / 32)
    out = _mm_q(xq, xs, wq, ws, bias)
    if swr is None:
        return out, xtq, xts, x.new_empty(x.shape[0], 0)
    xsw = x[:, swc]
    out.index_add_(1, swr, (xsw.float() * swv).to(out.dtype))
    return out, xtq, xts, xsw


@_fwd4.register_fake
def _(x, w, wq, ws, wtq, wts, bias=None, swr=None, swc=None, swv=None):
    M, K, MP = x.shape[0], x.shape[1], padded(x.shape[0])
    return (x.new_empty(M, w.shape[0], dtype=torch.bfloat16), x.new_empty(K, MP // 2, dtype=torch.uint8),
            x.new_empty(K, MP // 32, dtype=torch.uint8), x.new_empty(M, 0 if swc is None else swc.shape[0]))


@torch.library.custom_op("mxfp4::bwd4", mutates_args=())
def _bwd4(dy: torch.Tensor, wtq: torch.Tensor, wts: torch.Tensor, xtq: torch.Tensor,
          xts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Correct pass of stage 2: dy converted once into both forms (random rounding; the transposed one mixed)."""
    dq, ds, dtq, dts = quant2(dy, sr=True, rht=True)
    return _mm_q(dq, ds, wtq, wts), _mm_q(dtq, dts, xtq, xts)


@_bwd4.register_fake
def _(dy, wtq, wts, xtq, xts):
    return dy.new_empty(dy.shape[0], wtq.shape[0], dtype=torch.bfloat16), dy.new_empty(dy.shape[1], xtq.shape[0], dtype=torch.bfloat16)


def _setup4(ctx, inputs, output):
    ctx.has_sw = inputs[7] is not None
    sw = (inputs[7], inputs[8], inputs[9], output[3]) if ctx.has_sw else ()
    ctx.save_for_backward(inputs[1], inputs[4], inputs[5], output[1], output[2], *sw)
    ctx.bias_dtype = None if inputs[6] is None else inputs[6].dtype


def _backward4(ctx, grad, _gq, _gs, _gx):   # both backward multiplies in MXFP4 (stage 2); bias gradient = sum of dy
    w, wtq, wts, xtq, xts, *sw = ctx.saved_tensors
    g = grad.to(torch.bfloat16).contiguous()
    dx, dw = _bwd4(g, wtq, wts, xtq, xts)
    if ctx.has_sw:   # super weights: their part of dx exactly, and their own gradient exactly (in place of the 4-bit one)
        swr, swc, swv, xsw = sw
        gr = g[:, swr].float()
        dx = dx.index_add(1, swc, (gr * swv).to(dx.dtype))
        dw = dw.index_put((swr, swc), (gr * xsw.float()).sum(0).to(dw.dtype))
    db = None if ctx.bias_dtype is None else grad.float().sum(0).to(ctx.bias_dtype)
    return dx, dw.to(w.dtype), None, None, None, None, db, None, None, None


_fwd4.register_autograd(_backward4, setup_context=_setup4)


# ---- super weights, the fast way (1 Dec, owner: timing of pure 4-bit vs 0.1% super weights "once the optimisation and
# run is done"): the kept weights' part is computed inside the 4-bit multiply. Their source columns are first gathered
# once into a compact (M, kept) 16-bit array, in the order the multiply reads them (v1 gathered them inside the multiply
# from scattered places and was 15x slower than the multiply). For each output tile, the kept weights whose output
# column falls in it come 32 at a time: their gathered columns (contiguous, BM x 32) times a 32 x BN matrix holding each
# weight's value in its output column, on the tensor units, added to the tile before it is written. Their exact
# gradient is one sum over two gathered arrays. The lists, sorted both ways with pointers per 64 columns, are packed
# once per update by sw_pack().
@triton.autotune(configs=[triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=st)
                          for bm, bn, bk, w, st in ((128, 128, 128, 4, 3), (128, 128, 64, 4, 3), (128, 64, 128, 4, 3),
                                                    (64, 128, 128, 4, 3), (128, 256, 128, 8, 3), (256, 128, 128, 8, 2),
                                                    (128, 128, 256, 8, 2), (64, 64, 256, 4, 3), (128, 64, 128, 4, 2))],
                 key=["M", "N", "KP"])
@triton.jit
def _mm_sw(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, bias_ptr, g_ptr, swi_ptr, swf_ptr, M, N, KP, NSW, NG, OFF_OC, OFF_PTR,
           OFF_V, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, HAS_BIAS: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, KP, BK):
        kb = k0 // 2 + tl.arange(0, BK // 2)
        ks = k0 // 32 + tl.arange(0, BK // 32)
        a = tl.load(a_ptr + rm[:, None] * (KP // 2) + kb[None, :], mask=rm[:, None] < M, other=0)
        b = tl.load(b_ptr + rn[None, :] * (KP // 2) + kb[:, None], mask=rn[None, :] < N, other=0)
        sa = tl.load(as_ptr + rm[:, None] * (KP // 32) + ks[None, :], mask=rm[:, None] < M, other=127)
        sb = tl.load(bs_ptr + rn[:, None] * (KP // 32) + ks[None, :], mask=rn[:, None] < N, other=127)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    lo = tl.load(swi_ptr + OFF_PTR + (pn * BN) // 64)
    hi = tl.load(swi_ptr + OFF_PTR + tl.minimum((pn * BN + BN + 63) // 64, NG))
    rows_ok = rm[:, None] < M
    for s0 in range(lo, hi, 32):
        ss = s0 + tl.arange(0, 32)
        ok = ss < hi
        oc = tl.load(swi_ptr + OFF_OC + ss, mask=ok, other=-1)
        vv = tl.load(swf_ptr + OFF_V + ss, mask=ok, other=0.0)
        xg = tl.load(g_ptr + rm[:, None] * NSW + ss[None, :], mask=rows_ok & ok[None, :], other=0.0)          # (BM, 32)
        sel = tl.where(rn[None, :] == oc[:, None], vv[:, None], 0.0)                                       # (32, BN)
        acc = tl.dot(xg.to(tl.bfloat16), sel.to(tl.bfloat16), acc)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _colsum(a_ptr, b_ptr, out_ptr, M, K, BM: tl.constexpr, BK: tl.constexpr):
    """out[k] += sum over rows m of a[m, k] b[m, k] (16-bit inputs, 32-bit sums; one tile of rows per program)."""
    pm, pk = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rk = pk * BK + tl.arange(0, BK)
    ok = (rm[:, None] < M) & (rk[None, :] < K)
    a = tl.load(a_ptr + rm[:, None] * K + rk[None, :], mask=ok, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + rm[:, None] * K + rk[None, :], mask=ok, other=0.0).to(tl.float32)
    tl.atomic_add(out_ptr + rk, tl.sum(a * b, axis=0), mask=rk < K)


def sw_pack(r, c, v, n_out, k_in):
    """The kept weights of one matrix (rows r, columns c, values v) packed for _mm_sw: int32 [r | c | by row: r, c,
    index | by column: c, r, index | pointers per 64 output columns (guess pass) | per 64 input columns (input
    gradient)], fp32 [values by row | values by column]. r, c, v: (K,) for one matrix, or (P, K) for P at once (the
    rounding step packs a matrix's 4 copies in one go: 48 separate packs cost 37-52 ms per update, 1 Dec)."""
    one = r.dim() == 1
    if one:
        r, c, v = r[None], c[None], v[None]
    P, K = r.shape
    of, od = torch.argsort(r, dim=1), torch.argsort(c, dim=1)
    ngf, ngd = -(-n_out // 64), -(-k_in // 64)
    ones = torch.ones_like(r)
    pf = torch.zeros(P, ngf + 1, dtype=torch.long, device=r.device)
    pf[:, 1:] = torch.cumsum(torch.zeros(P, ngf, dtype=torch.long, device=r.device).scatter_add_(1, r // 64, ones), 1)
    pd = torch.zeros(P, ngd + 1, dtype=torch.long, device=r.device)
    pd[:, 1:] = torch.cumsum(torch.zeros(P, ngd, dtype=torch.long, device=r.device).scatter_add_(1, c // 64, ones), 1)
    s = torch.arange(K, device=r.device).expand(P, K)
    g = torch.gather
    swi = torch.cat([r, c, g(r, 1, of), g(c, 1, of), g(s, 1, of), g(c, 1, od), g(r, 1, od), g(s, 1, od), pf, pd], 1).to(torch.int32)
    swf = torch.cat([g(v, 1, of), g(v, 1, od)], 1).float()
    return (swi[0], swf[0]) if one else (swi, swf)


def sw_pack_len(K, n_out, k_in):
    return 8 * K + (-(-n_out // 64)) + (-(-k_in // 64)) + 2


def _mm_swq(aq, as_, bq, bs, G, swi, swf, mode, n_out, k_in, bias=None):
    """mode 1: guess pass (output columns = the weights' rows; G = x's kept columns, by row order); mode 2: input
    gradient (output columns = their columns; G = dy's kept columns, by column order)."""
    M, N, KP = aq.shape[0], bq.shape[0], aq.shape[1] * 2
    K = swf.shape[0] // 2
    ngf, ngd = -(-n_out // 64), -(-k_in // 64)
    oc, ptr, ov, ng = (2 * K, 8 * K, 0, ngf) if mode == 1 else (5 * K, 8 * K + ngf + 1, K, ngd)
    out = torch.empty(M, N, device=aq.device, dtype=torch.bfloat16)
    _mm_sw[lambda m: (triton.cdiv(M, m["BM"]), triton.cdiv(N, m["BN"]))](
        aq, as_, bq, bs, out, out if bias is None else bias, G, swi, swf, M, N, KP, G.stride(0), ng, oc, ptr, ov,
        HAS_BIAS=bias is not None)
    return out


@torch.library.custom_op("mxfp4::fwd4s", mutates_args=())
def _fwd4s(x: torch.Tensor, w: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, wtq: torch.Tensor, wts: torch.Tensor,
           swi: torch.Tensor, swf: torch.Tensor, bias: torch.Tensor | None = None
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stage 2 guess pass with the kept (super) weights added inside the 4-bit multiply; returns x's kept columns."""
    K = swf.shape[0] // 2
    xq, xs, xtq, xts = quant2(x, rht=True, post=1 / 32)
    xg = x.index_select(1, swi[3 * K:4 * K].long())          # x[:, c] in the guess pass's order (by row)
    out = _mm_swq(xq, xs, wq, ws, xg, swi, swf, 1, w.shape[0], w.shape[1], bias)
    return out, xtq, xts, x.index_select(1, swi[5 * K:6 * K].long())   # kept for the gradient: by column order


@_fwd4s.register_fake
def _(x, w, wq, ws, wtq, wts, swi, swf, bias=None):
    M, K, MP = x.shape[0], x.shape[1], padded(x.shape[0])
    return (x.new_empty(M, w.shape[0], dtype=torch.bfloat16), x.new_empty(K, MP // 2, dtype=torch.uint8),
            x.new_empty(K, MP // 32, dtype=torch.uint8), x.new_empty(M, swf.shape[0] // 2, dtype=torch.bfloat16))


@torch.library.custom_op("mxfp4::bwd4s", mutates_args=())
def _bwd4s(dy: torch.Tensor, wtq: torch.Tensor, wts: torch.Tensor, xtq: torch.Tensor, xts: torch.Tensor,
           swi: torch.Tensor, swf: torch.Tensor, xg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 2 correct pass with the kept weights: their part of dx inside the 4-bit multiply; their exact gradient
    sum over positions of dy[:, r] x[:, c], written over the 4-bit estimate."""
    K = swf.shape[0] // 2
    dq, ds, dtq, dts = quant2(dy, sr=True, rht=True)
    cd, rd = swi[5 * K:6 * K].long(), swi[6 * K:7 * K].long()
    dg = dy.index_select(1, rd)                              # dy[:, r] in the input-gradient pass's order (by column)
    dx = _mm_swq(dq, ds, wtq, wts, dg, swi, swf, 2, dy.shape[1], wtq.shape[0])
    dw = _mm_q(dtq, dts, xtq, xts)
    gsw = torch.zeros(K, device=dy.device, dtype=torch.float32)
    _colsum[(triton.cdiv(dg.shape[0], 256), triton.cdiv(K, 64))](dg, xg, gsw, dg.shape[0], K, BM=256, BK=64, num_warps=4)
    dw.index_put_((rd, cd), gsw.to(dw.dtype))                # their exact gradient over the 4-bit estimate
    return dx, dw


@_bwd4s.register_fake
def _(dy, wtq, wts, xtq, xts, swi, swf, xsw):
    return dy.new_empty(dy.shape[0], wtq.shape[0], dtype=torch.bfloat16), dy.new_empty(dy.shape[1], xtq.shape[0], dtype=torch.bfloat16)


def _setup4s(ctx, inputs, output):
    ctx.save_for_backward(inputs[1], inputs[4], inputs[5], output[1], output[2], inputs[6], inputs[7], output[3])
    ctx.bias_dtype = None if inputs[8] is None else inputs[8].dtype


def _backward4s(ctx, grad, _gq, _gs, _gx):
    w, wtq, wts, xtq, xts, swi, swf, xsw = ctx.saved_tensors
    dx, dw = _bwd4s(grad.to(torch.bfloat16).contiguous(), wtq, wts, xtq, xts, swi, swf, xsw)
    db = None if ctx.bias_dtype is None else grad.float().sum(0).to(ctx.bias_dtype)
    return dx, dw.to(w.dtype), None, None, None, None, None, None, db


_fwd4s.register_autograd(_backward4s, setup_context=_setup4s)


def linear(x, W, bias=None):
    if not isinstance(W, tuple):
        return F.linear(x, W, bias)
    w = W[0]
    x2 = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
    if len(W) == 7:   # stage 2 with the kept (super) weights inside the multiply (the fast way)
        return _fwd4s(x2, *W, bias)[0].view(*x.shape[:-1], w.shape[0])
    if len(W) in (5, 8):   # stage 2: the bias goes inside the multiply; 8: with super weights kept exact (slow way)
        return _fwd4(x2, *W[:5], bias, *W[5:])[0].view(*x.shape[:-1], w.shape[0])
    out = _linear(x2, *W).view(*x.shape[:-1], w.shape[0])
    # bias in 16-bit, as F.linear under autocast (a 32-bit bias made everything after it 32-bit: NVFP4, 1 Dec)
    return out if bias is None else out + bias.to(out.dtype)


if __name__ == "__main__":
    import time
    from torchao.prototype.mx_formats.mx_tensor import MXTensor
    torch.manual_seed(0)
    dev = "cuda"

    def ref(x):   # torchao's converter, rows filled up with zero bytes / multiplier 0 as quant() does
        t = MXTensor.to_mx(x, torch.float4_e2m1fn_x2, 32)
        K, KP = x.shape[1], padded(x.shape[1])
        q = torch.zeros(x.shape[0], KP // 2, dtype=torch.uint8, device=x.device)
        s = torch.zeros(x.shape[0], KP // 32, dtype=torch.uint8, device=x.device)
        q[:, :K // 2] = t.qdata.view(torch.uint8)
        s[:, :K // 32] = t.scale.view(torch.uint8).view(x.shape[0], -1)
        return q, s, t.dequantize(torch.float32)

    cases = {"random": torch.randn(256, 512, device=dev, dtype=torch.bfloat16),
             "1248 wide (filled to 1280)": torch.randn(200, 1248, device=dev, dtype=torch.bfloat16) * 0.02,
             "32-bit weights": torch.randn(96, 512, device=dev) * 0.03,
             "tiny negatives": -torch.rand(128, 64, device=dev, dtype=torch.bfloat16) * 1e-6 + torch.randn(128, 64, device=dev, dtype=torch.bfloat16)}
    z = torch.randn(128, 512, device=dev, dtype=torch.bfloat16)
    z[3, 32:64] = 0
    cases["one zero block"] = z
    o = torch.randn(128, 512, device=dev, dtype=torch.bfloat16)
    o[5, 7] = 3e4
    cases["one huge outlier"] = o
    for name, x in cases.items():
        d = torch.empty(x.shape, device=dev)
        q, s = quant(x, deq=d)
        rq, rs, rd = ref(x)
        same = torch.equal(q, rq) and torch.equal(s, rs) and torch.equal(d, rd)
        print(f"  converter vs torchao, {name}: {'bit for bit (numbers, multipliers, de-converted)' if same else 'DIFFERENT'}")
        assert same
    for M, N, K in ((4096, 1536, 512), (37, 512, 1248), (300, 2496, 512)):   # forward = de-converted x times W
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=dev) * 0.03
        dw, dx = torch.empty_like(w), torch.empty(x.shape, device=dev)
        wq, ws = quant(w, deq=dw)
        quant(x, deq=dx)
        out = linear(x, (w, wq, ws))
        want = dx @ dw.t()
        err = float((out.float() - want).norm() / want.norm())
        print(f"  MXFP4 forward {M}x{K} by {N}: relative error vs de-converted reference {err:.2e}")
        assert err < 1e-2
    x = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(1536, 512, device=dev) * 0.03).requires_grad_()
    dw = torch.empty_like(w)
    wq, ws = quant(w.detach(), deq=dw)
    out = linear(x, (w, wq, ws))
    gout = torch.randn_like(out)
    out.backward(gout)
    gx_want, gw_want = gout @ w.detach().bfloat16(), (gout.t() @ x.detach()).float()
    ex = float((x.grad.float() - gx_want.float()).norm() / gx_want.float().norm())
    ew = float((w.grad - gw_want).norm() / gw_want.norm())
    print(f"  backward vs straight-through reference: input {ex:.2e}, weight {ew:.2e}")
    assert ex < 1e-2 and ew < 1e-2
    exact = x.detach().float() @ w.detach().t()
    print(f"  MXFP4 forward vs exact 32-bit: relative error {float((out.detach().float() - exact).norm() / exact.norm()):.3f}")
    f = torch.compile(lambda x, W: linear(x, W).float().square().mean())
    x.grad = w.grad = None
    f(x, (w, wq, ws)).backward()
    assert x.grad is not None and w.grad is not None and torch.isfinite(w.grad).all()
    print("  compiled forward and backward: OK")
    assert linear(x, (w, wq, ws), torch.zeros(1536, device=dev)).dtype == torch.bfloat16
    print("  32-bit bias: output stays 16-bit, as F.linear under autocast")

    # ---- stage 2: the backward multiplies in MXFP4 ----
    x = torch.randn(4096, 1248, device=dev, dtype=torch.bfloat16)
    q1, s1 = quant_t(x)
    q2, s2 = quant(x.t().contiguous())
    same = torch.equal(q1, q2) and torch.equal(s1, s2)
    print(f"  transposed converter = converting the transpose: {'bit for bit' if same else 'DIFFERENT'}")
    assert same
    for M_, K_ in ((4096, 1248), (16384, 512), (300, 2496)):
        xx = torch.randn(M_, K_, device=dev, dtype=torch.bfloat16)
        a2 = quant2(xx, rht=True, post=1 / 32)
        a1 = (*quant(xx), *quant_t(xx, rht=True, post=1 / 32))
        same = all(torch.equal(u, v) for u, v in zip(a1, a2))
        print(f"  fused converter {M_}x{K_} = quant + quant_t: {'bit for bit' if same else 'DIFFERENT'}")
        assert same
    xs = torch.randn(64, 512, device=dev) * torch.logspace(-3, 1, 512, device=dev)   # widely spread sizes
    d1, d2 = torch.empty_like(xs), torch.empty_like(xs)
    quant(xs, deq=d1)
    avg = torch.zeros_like(xs)
    for _ in range(256):
        quant(xs, deq=d2, sr=True)
        avg += d2 / 256
    b_rn, b_sr = float((d1 - xs).norm() / xs.norm()), float((avg - xs).norm() / xs.norm())
    print(f"  random rounding unbiased: error of the average of 256 = {b_sr:.4f} vs nearest rounding {b_rn:.4f}")
    assert b_sr < b_rn / 4
    xb16 = xs.bfloat16()

    def deq(q, s_):   # packed (R, KP/2) + e8m0 (R, KP/32) -> fp32 (R, KP)
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=q.device)
        v = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).flatten(1)
        return v * torch.exp2(s_.float() - 127).repeat_interleave(32, 1)
    avg2 = sum(deq(*quant2(xb16, sr=True)[:2])[:, :512] for _ in range(256)) / 256
    b_sr2 = float((avg2 - xb16.float()).norm() / xb16.float().norm())
    print(f"  fused converter's random rounding unbiased: error of the average of 256 = {b_sr2:.4f}")
    assert b_sr2 < b_rn / 4
    M, N, K = 16384, 2496, 1248
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev) * 0.03
    dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 1e-3
    dy[:, 7] *= 50   # an outlier column, as real gradients have
    wtq, wts = quant(w.t().contiguous())
    dx_ref, dw_ref = dy.float() @ w, dy.float().t() @ x.float()
    xtq_, xts_ = quant_t(x, rht=True, post=1 / 32)
    outs = [_bwd4(dy, wtq, wts, xtq_, xts_) for _ in range(8)]   # the fused correct pass, as training runs it
    e_dx = float((outs[0][0].float() - dx_ref).norm() / dx_ref.norm())
    dws = [o[1].float() for o in outs]
    e_dw = float((dws[0] - dw_ref).norm() / dw_ref.norm())
    e_dw8 = float((sum(dws) / 8 - dw_ref).norm() / dw_ref.norm())
    e_dw_plain = float((_mm_q(*quant_t(dy, sr=True), *quant_t(x)).float() - dw_ref).norm() / dw_ref.norm())
    print(f"  input gradient vs exact: {e_dx:.3f} | weight gradient vs exact: {e_dw:.3f} (average of 8: {e_dw8:.3f}; "
          f"without the Hadamard mixing {e_dw_plain:.3f})")
    assert e_dx < 0.3 and e_dw < 0.3 and e_dw8 < e_dw
    x = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(1536, 512, device=dev) * 0.03).requires_grad_()
    W = (w, *quant(w.detach()), *quant(w.detach().t().contiguous()))
    f = torch.compile(lambda x, W: linear(x, W).float().square().mean())
    f(x, W).backward()
    assert x.grad is not None and w.grad is not None and torch.isfinite(w.grad).all() and torch.isfinite(x.grad).all()
    print("  stage 2 compiled forward and backward: OK")
    bias = (torch.randn(1536, device=dev) * 0.1).requires_grad_()
    xb = x.detach().clone().requires_grad_()
    ob = linear(xb, W, bias)
    on = linear(x.detach(), W) + bias.detach().to(torch.bfloat16)
    eb = float((ob.float() - on.float()).norm() / on.float().norm())
    gb = torch.randn_like(ob)
    ob.backward(gb)
    eg = float((bias.grad - gb.float().sum(0)).norm() / gb.float().sum(0).norm())
    print(f"  bias inside the multiply: output vs bias added after {eb:.1e}; bias gradient error {eg:.1e}; dtype {ob.dtype}")
    assert eb < 1e-2 and eg < 1e-5 and ob.dtype == torch.bfloat16
    # super weights: the largest 0.1% kept exact, out of the 4-bit copies; reference = the same maths in 16-bit
    wsrc = torch.randn(1536, 512, device=dev) * 0.03
    wsrc.view(-1)[torch.randperm(wsrc.numel(), device=dev)[:20]] *= 40   # a few big outliers
    K_ = round(1e-3 * wsrc.numel())
    idx = wsrc.abs().flatten().topk(K_).indices
    swr, swc, swv = idx // 512, idx % 512, wsrc.flatten()[idx].float()
    w2 = wsrc.clone()
    w2.view(-1)[idx] = 0
    d2 = torch.empty_like(w2)
    q2, s2 = quant(w2, deq=d2)
    weff = d2.clone()
    weff.view(-1)[idx] = swv
    ww = weff.clone().requires_grad_()
    xs_ = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    Wsw = (ww, q2, s2, *quant(w2.t().contiguous()), swr, swc, swv)
    osw = linear(xs_, Wsw)
    dxq = torch.empty(xs_.shape, device=dev)
    quant(xs_.detach(), deq=dxq)
    want = dxq @ d2.t() + xs_.detach().float()[:, swc] * swv @ torch.zeros(K_, 1536, device=dev).index_put_((torch.arange(K_, device=dev), swr), torch.ones(K_, device=dev))
    e1 = float((osw.float() - want).norm() / want.norm())
    gs = torch.randn_like(osw)
    osw.backward(gs)
    exact_sw = (gs.float()[:, swr] * xs_.detach().float()[:, swc]).sum(0)
    e2 = float((ww.grad.flatten()[idx].float() - exact_sw).norm() / exact_sw.norm())
    dx_ref = gs.float() @ weff
    e3 = float((xs_.grad.float() - dx_ref).norm() / dx_ref.norm())
    print(f"  super weights exact (0.1%): forward vs reference {e1:.1e}; their gradient vs exact {e2:.1e}; input gradient vs 16-bit {e3:.3f}")
    assert e1 < 1e-2 and e2 < 1e-2 and e3 < 0.3
    # the fast way must give the same results as the slow way (same 4-bit copies, same kept weights)
    swi_, swf_ = sw_pack(swr, swc, swv, 1536, 512)
    W7 = (ww, q2, s2, *quant(w2.t().contiguous()), swi_, swf_)
    for nm in ("slow", "fast"):
        xx_ = xs_.detach().clone().requires_grad_()
        wx_ = weff.clone().requires_grad_()
        Wx = (wx_, *Wsw[1:]) if nm == "slow" else (wx_, *W7[1:])
        _SEED[0] = 777   # the same random rounding in both
        ox_ = linear(xx_, Wx)
        ox_.backward(gs)
        if nm == "slow":
            o_s, gx_s, gw_s = ox_.float(), xx_.grad.float(), wx_.grad.float()
        else:
            o_f, gx_f, gw_f = ox_.float(), xx_.grad.float(), wx_.grad.float()
    rel = lambda a, b: float((a - b).norm() / b.norm())
    print(f"  super weights, fast vs slow way: output {rel(o_f, o_s):.1e} | input gradient {rel(gx_f, gx_s):.1e} | "
          f"weight gradient {rel(gw_f, gw_s):.1e} (kept ones {rel(gw_f.flatten()[idx], gw_s.flatten()[idx]):.1e})")
    assert rel(o_f, o_s) < 1e-2 and rel(gx_f, gx_s) < 1e-2 and rel(gw_f, gw_s) < 1e-2

    def bench(fn, n=50):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t) / n

    print("  ms, 16384 tokens, one layer's multiply forward + both backward: 16-bit | stage 1 | stage 2 | stage 2 + 0.1% kept exact (fast)")
    tot = [0.0, 0.0, 0.0]
    for N, K in ((1536, 512), (512, 512), (2496, 512), (512, 1248)):
        xa = torch.randn(16384, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
        wb = (torch.randn(N, K, device=dev) * 0.03).bfloat16().requires_grad_()
        g = torch.randn(16384, N, device=dev, dtype=torch.bfloat16)
        W1 = (wb, *quant(wb.detach()))
        W2 = (*W1, *quant(wb.detach().t().contiguous()))
        ki = wb.detach().float().abs().flatten().topk(round(1e-3 * wb.numel())).indices
        w0 = wb.detach().float().clone()
        w0.view(-1)[ki] = 0
        W3 = (wb, *quant(w0), *quant(w0.t().contiguous()), *sw_pack(ki // K, ki % K, wb.detach().float().flatten()[ki], N, K))
        ts = [bench(lambda: F.linear(xa, wb).backward(g)), bench(lambda: linear(xa, W1).backward(g)),
              bench(lambda: linear(xa, W2).backward(g)), bench(lambda: linear(xa, W3).backward(g))]
        tot = [a + b for a, b in zip(tot + [0.0], ts)] if len(tot) == 3 else [a + b for a, b in zip(tot, ts)]
        print(f"    {N}x{K}: {ts[0]:.3f} | {ts[1]:.3f} | {ts[2]:.3f} | {ts[3]:.3f}")
    print(f"    all four: {tot[0]:.3f} | {tot[1]:.3f} ({tot[0] / tot[1]:.2f}x) | {tot[2]:.3f} ({tot[0] / tot[2]:.2f}x) | "
          f"{tot[3]:.3f} ({tot[0] / tot[3]:.2f}x)")
    print("ALL OK")
