"""8-bit attention, both passes (1 Dec night, owner's task list: "The build the 8 bit attention and do 2 seed tests
again, check things don't get worse"; earlier: "if this works well then we will try the other 8 bit change", i.e. the
correct pass in 8-bit too). The first version (work/scratch/debug_nan_20261201/attn8_triton_v1_16bit_bwd.py) kept
the correct pass in 16-bit and was slower than FlexAttention (1.46 vs 0.98 ms per layer); 80% of attention time is
the correct pass, so that is where 8-bit pays.

What is 8-bit (FP8 e4m3, max 448), everything else 32-bit (sums, softmax, exp):
  q, k, v          one scale per (row, head, 64 positions): block max / 448 (as the imitation, research/attn8.py)
  P (guess pass)   the unnormalised exp(s - running max) <= 1, as P x 448 (FlashAttention-3's fixed scale)
  dO               one scale per (row, head, 64 positions), as q, k, v
  P (correct)      recomputed from the 8-bit q, k, as P x 448
  dS               P (dP - rowsum(dO O)), one scale per row of the tile (row max / 448), the rows being the side the
                   following multiply keeps (key rows for dK, query rows for dQ), so the scale comes out of the sum
Multiplies: S = q k^T, O = P v; correct pass dV = P^T dO, dP = dO v^T, dK = dS^T q, dQ = dS k: all FP8 x FP8 -> fp32.
Local layers: blk.window > 0 looks back only `window` positions (q - k < window, k <= q); the key tiles outside the
window are skipped, as FlexAttention's block mask does. Global layers: window 0 (plain causal).
Head size 64, as many key heads as query heads; lengths not a multiple of 64 are filled up with zeros (the causal
mask never lets a real position see them).
    attend8(blk, q, k, v, mask)    arch.ATTN8 hook (research/arch.attend)
    python -P research/attn8_triton.py     self-check against 16-bit attention and timing against FlexAttention"""
import importlib.util
import os
import torch
import triton
_tcc = os.path.join(os.path.dirname(importlib.util.find_spec("triton").origin), "runtime", "tcc", "tcc.exe")
if os.name == "nt" and os.path.exists(_tcc):   # Triton's own C compiler (see research/lab.py, 1 Dec)
    os.environ.setdefault("CC", _tcc)
import triton.language as tl

F8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634


@triton.jit
def _q8(X, Y, S, T, sxb, sxh, sxt, H: tl.constexpr, D: tl.constexpr):
    """(B, H, T, D) (any strides, last 1) -> FP8 (B, H, T, D) contiguous and one scale per (b, h, 64 positions)."""
    pt, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    t = pt * 64 + tl.arange(0, 64)
    d = tl.arange(0, D)
    x = tl.load(X + b.to(tl.int64) * sxb + h * sxh + t[:, None] * sxt + d[None, :]).to(tl.float32)
    s = tl.maximum(tl.max(tl.max(tl.abs(x), 1), 0) / 448.0, 1e-30)
    tl.store(Y + (bh.to(tl.int64) * T + t[:, None]) * D + d[None, :], (x / s).to(tl.float8e4nv))
    tl.store(S + bh * (T // 64) + pt, s)


@triton.jit
def _fwd(Q, K, V, SQ, SK, SV, O, L, SINK, T, W, qk_scale, H: tl.constexpr, BM: tl.constexpr, D: tl.constexpr):
    pm, bh = tl.program_id(0), tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    base, sb = bh.to(tl.int64) * T * D, bh * (T // 64)
    q = tl.load(Q + base + m[:, None] * D + d[None, :])
    sq = tl.load(SQ + sb + m // 64) * qk_scale
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    lo = tl.where(W > 0, tl.maximum(pm * BM - W + 1, 0) // 64 * 64, 0)   # no if: one type for lo
    for n0 in range(lo, (pm + 1) * BM, 64):
        n = n0 + tl.arange(0, 64)
        k = tl.load(K + base + n[:, None] * D + d[None, :])
        s = tl.dot(q, tl.trans(k)) * (sq[:, None] * tl.load(SK + sb + n0 // 64))        # log2 units
        ok = (m[:, None] >= n[None, :]) & ((m[:, None] - n[None, :] < W) | (W == 0))
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)   # a row with nothing visible yet: no NaN
        p = tl.exp2(s - m_use[:, None])
        alpha = tl.exp2(m_i - m_use)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + base + n[:, None] * D + d[None, :])
        acc = acc * alpha[:, None] + tl.dot((p * 448.0).to(tl.float8e4nv), v) * (tl.load(SV + sb + n0 // 64) / 448.0)
        m_i = m_new
    # (2 Dec) the learned sink: one more score per head (log2 units; -inf = no sink) whose value is zero, so it only
    # adds to the total. O and L then include it, and the correct pass needs no change for q, k, v (arch.attend: the
    # same as the plain result times sigmoid(lse - sink))
    s2 = tl.load(SINK + bh % H)
    m_new = tl.maximum(m_i, s2)
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.exp2(s2 - m_new)
    acc = acc * alpha[:, None]
    m_i = m_new
    tl.store(O + base + m[:, None] * D + d[None, :], (acc / l_i[:, None]).to(tl.bfloat16))
    tl.store(L + bh * T + m, m_i + tl.log2(l_i))


@triton.jit
def _bwd_pre(DO, O, DO8, SDO, DL, T, sdb, sdh, sdt, H: tl.constexpr, D: tl.constexpr):
    """dO (any strides) -> FP8 copy + scale per 64 positions; rowsum(dO O) (the softmax correction) in 32-bit."""
    pt, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    t = pt * 64 + tl.arange(0, 64)
    d = tl.arange(0, D)
    do = tl.load(DO + b.to(tl.int64) * sdb + h * sdh + t[:, None] * sdt + d[None, :]).to(tl.float32)
    row = (bh.to(tl.int64) * T + t[:, None]) * D + d[None, :]
    o = tl.load(O + row).to(tl.float32)
    tl.store(DL + bh * T + t, tl.sum(do * o, 1))
    s = tl.maximum(tl.max(tl.max(tl.abs(do), 1), 0) / 448.0, 1e-30)
    tl.store(DO8 + row, (do / s).to(tl.float8e4nv))
    tl.store(SDO + bh * (T // 64) + pt, s)


@triton.jit
def _bwd_kv(Q, K, V, SQ, SK, SV, DO, SDO, L, DL, DK, DV, T, W, qk_scale, sm_scale, D: tl.constexpr):
    pn, bh = tl.program_id(0), tl.program_id(1)
    n = pn * 64 + tl.arange(0, 64)
    d = tl.arange(0, D)
    base, sb = bh.to(tl.int64) * T * D, bh * (T // 64)
    k = tl.load(K + base + n[:, None] * D + d[None, :])
    v = tl.load(V + base + n[:, None] * D + d[None, :])
    sk = tl.load(SK + sb + pn) * qk_scale
    sv = tl.load(SV + sb + pn)
    dk = tl.zeros([64, D], tl.float32)
    dv = tl.zeros([64, D], tl.float32)
    hi = tl.where(W > 0, tl.minimum(T, (pn * 64 + 63 + W - 1) // 64 * 64 + 64), T)
    for m0 in range(pn * 64, hi, 64):
        m = m0 + tl.arange(0, 64)
        q = tl.load(Q + base + m[:, None] * D + d[None, :])
        sq = tl.load(SQ + sb + m0 // 64)
        pT = tl.exp2(tl.dot(k, tl.trans(q)) * (sk * sq) - tl.load(L + bh * T + m)[None, :])      # (64 keys, 64 queries)
        ok = (m[None, :] >= n[:, None]) & ((m[None, :] - n[:, None] < W) | (W == 0))
        pT = tl.where(ok, pT, 0.0)
        do = tl.load(DO + base + m[:, None] * D + d[None, :])
        sdo = tl.load(SDO + sb + m0 // 64)
        dv += tl.dot((pT * 448.0).to(tl.float8e4nv), do) * (sdo / 448.0)
        dsT = pT * (tl.dot(v, tl.trans(do)) * (sv * sdo) - tl.load(DL + bh * T + m)[None, :])
        rs = tl.maximum(tl.max(tl.abs(dsT), 1) / 448.0, 1e-30)                                    # per key row
        dk += tl.dot((dsT / rs[:, None]).to(tl.float8e4nv), q) * (rs[:, None] * sq)
    tl.store(DK + base + n[:, None] * D + d[None, :], (dk * sm_scale).to(tl.bfloat16))
    tl.store(DV + base + n[:, None] * D + d[None, :], dv.to(tl.bfloat16))


@triton.jit
def _bwd_q(Q, K, V, SQ, SK, SV, DO, SDO, L, DL, DQ, T, W, qk_scale, sm_scale, D: tl.constexpr):
    pm, bh = tl.program_id(0), tl.program_id(1)
    m = pm * 64 + tl.arange(0, 64)
    d = tl.arange(0, D)
    base, sb = bh.to(tl.int64) * T * D, bh * (T // 64)
    q = tl.load(Q + base + m[:, None] * D + d[None, :])
    sq = tl.load(SQ + sb + pm) * qk_scale
    do = tl.load(DO + base + m[:, None] * D + d[None, :])
    sdo = tl.load(SDO + sb + pm)
    lse = tl.load(L + bh * T + m)
    dl = tl.load(DL + bh * T + m)
    dq = tl.zeros([64, D], tl.float32)
    lo = tl.where(W > 0, tl.maximum(pm * 64 - W + 1, 0) // 64 * 64, 0)
    for n0 in range(lo, (pm + 1) * 64, 64):
        n = n0 + tl.arange(0, 64)
        k = tl.load(K + base + n[:, None] * D + d[None, :])
        sk = tl.load(SK + sb + n0 // 64)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * (sq * sk) - lse[:, None])
        ok = (m[:, None] >= n[None, :]) & ((m[:, None] - n[None, :] < W) | (W == 0))
        p = tl.where(ok, p, 0.0)
        v = tl.load(V + base + n[:, None] * D + d[None, :])
        ds = p * (tl.dot(do, tl.trans(v)) * (sdo * tl.load(SV + sb + n0 // 64)) - dl[:, None])
        rs = tl.maximum(tl.max(tl.abs(ds), 1) / 448.0, 1e-30)                                     # per query row
        dq += tl.dot((ds / rs[:, None]).to(tl.float8e4nv), k) * (rs[:, None] * sk)
    tl.store(DQ + base + m[:, None] * D + d[None, :], (dq * sm_scale).to(tl.bfloat16))


BM = 64


def _q8_call(t):
    if t.stride(-1) != 1:
        t = t.contiguous()
    B, H, T, D = t.shape
    y = torch.empty(B, H, T, D, device=t.device, dtype=F8)
    s = torch.empty(B, H, T // 64, device=t.device, dtype=torch.float32)
    _q8[(T // 64, B * H)](t, y, s, T, t.stride(0), t.stride(1), t.stride(2), H=H, D=D, num_warps=4)
    return y, s


@torch.library.custom_op("attn8::fwd", mutates_args=())
def _fwd_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, sink: torch.Tensor) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """sink: (heads,) the learned sink scores in ordinary units (arch.Block.sink), -inf for a layer without one."""
    B, H, T, D = q.shape
    (qq, sq), (kq, sk), (vq, sv) = _q8_call(q), _q8_call(k), _q8_call(v)
    o = torch.empty(B, H, T, D, device=q.device, dtype=torch.bfloat16)
    lse = torch.empty(B, H, T, device=q.device, dtype=torch.float32)
    s2 = (sink.float() * LOG2E).contiguous()   # log2 units, as the scores in the kernel
    _fwd[(T // BM, B * H)](qq, kq, vq, sq, sk, sv, o, lse, s2, T, window, D ** -0.5 * LOG2E, H=H, BM=BM, D=D,
                           num_warps=4, num_stages=2)
    return o, lse, qq, kq, vq, sq, sk, sv


@_fwd_op.register_fake
def _(q, k, v, window, sink):
    B, H, T, D = q.shape
    e8 = q.new_empty(B, H, T, D, dtype=F8)
    s = q.new_empty(B, H, T // 64, dtype=torch.float32)
    return q.new_empty(B, H, T, D, dtype=torch.bfloat16), q.new_empty(B, H, T, dtype=torch.float32), e8, e8.clone(), e8.clone(), s, s.clone(), s.clone()


@torch.library.custom_op("attn8::bwd", mutates_args=())
def _bwd_op(do: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, qq: torch.Tensor, kq: torch.Tensor, vq: torch.Tensor,
            sq: torch.Tensor, sk: torch.Tensor, sv: torch.Tensor, sink: torch.Tensor, window: int
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = qq.shape
    if do.stride(-1) != 1:
        do = do.contiguous()
    do8 = torch.empty(B, H, T, D, device=do.device, dtype=F8)
    sdo = torch.empty(B, H, T // 64, device=do.device, dtype=torch.float32)
    dl = torch.empty(B, H, T, device=do.device, dtype=torch.float32)
    _bwd_pre[(T // 64, B * H)](do, o, do8, sdo, dl, T, do.stride(0), do.stride(1), do.stride(2), H=H, D=D, num_warps=4)
    dq, dk, dv = (torch.empty(B, H, T, D, device=do.device, dtype=torch.bfloat16) for _ in range(3))
    a = (qq, kq, vq, sq, sk, sv, do8, sdo, lse, dl)
    qk = D ** -0.5 * LOG2E   # scores in log2 units, as the guess pass (lse is stored in log2 units)
    _bwd_kv[(T // 64, B * H)](*a, dk, dv, T, window, qk, D ** -0.5, D=D, num_warps=4, num_stages=2)
    _bwd_q[(T // 64, B * H)](*a, dq, T, window, qk, D ** -0.5, D=D, num_warps=4, num_stages=2)
    # the sink's gradient (2 Dec): its share of each row, P_sink = exp(sink - lse), takes -P_sink x rowsum(dO O) (its
    # value is zero), summed over the batch and the positions; 0 for -inf (no sink). Rows filled up to 64 have dO = 0.
    dsink = -(torch.exp2((sink.float() * LOG2E).view(1, -1, 1) - lse) * dl).sum((0, 2))
    return dq, dk, dv, dsink


@_bwd_op.register_fake
def _(do, o, lse, qq, kq, vq, sq, sk, sv, sink, window):
    return (*(do.new_empty(qq.shape, dtype=torch.bfloat16) for _ in range(3)), sink.new_empty(sink.shape, dtype=torch.float32))


def _setup(ctx, inputs, output):
    o, lse, qq, kq, vq, sq, sk, sv = output
    ctx.save_for_backward(o, lse, qq, kq, vq, sq, sk, sv, inputs[4])
    ctx.dtypes = tuple(t.dtype for t in inputs[:3]) + (inputs[4].dtype,)
    ctx.window = inputs[3]


def _backward(ctx, do, *_):
    dq, dk, dv, dsink = _bwd_op(do, *ctx.saved_tensors, ctx.window)
    return (*(g.to(t) for g, t in zip((dq, dk, dv), ctx.dtypes)), None, dsink.to(ctx.dtypes[3]))


_fwd_op.register_autograd(_backward, setup_context=_setup)


def attention8(q, k, v, window=0, sink=None):
    """Causal 8-bit attention, (B, H, T, 64) -> (B, H, T, 64) bf16; window > 0: each position sees the last `window`;
    sink (heads,): a learned "look at nothing" score per head (arch.Block.sink), or None."""
    T = q.shape[2]
    fill = -T % 64
    if fill:
        q, k, v = (torch.nn.functional.pad(t, (0, 0, 0, fill)) for t in (q, k, v))
    if sink is None:
        sink = torch.full((q.shape[1],), float("-inf"), device=q.device)
    o = _fwd_op(q, k, v, int(window), sink)[0]
    return o[:, :, :T] if fill else o


def attend8(blk, q, k, v, mask=None):
    assert k.shape[1] == q.shape[1] and q.shape[-1] == 64
    window = getattr(blk, "window", 0) or 0
    sink = getattr(blk, "sink", None)
    if not q.is_cuda:   # the processor (plan checks): no Triton there; the same attention in ordinary maths
        import arch
        return arch.masked_attention(q, k, v, window, sink)
    return attention8(q, k, v, window, sink).to(q.dtype)


if __name__ == "__main__":
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    torch.manual_seed(0)
    B, H, T, D = 8, 8, 1024, 64
    q, k, v = (torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    q[:, :, 5, 3] = 9.0   # an outlier
    g = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16)
    ok = True

    def run(fn):
        a, b, c = (t.detach().clone().requires_grad_() for t in (q, k, v))
        o = fn(a, b, c)
        o.backward(g)
        return o.float(), a.grad.float(), b.grad.float(), c.grad.float()

    rel = lambda x, y: float((x - y).norm() / y.norm())   # noqa: E731
    for W in (0, 256):
        i_ = torch.arange(T, device="cuda")
        allowed = (i_[None, :] <= i_[:, None]) & ((i_[:, None] - i_[None, :] < W) if W else True)
        exact = run(lambda a, b, c: F.scaled_dot_product_attention(a.float(), b.float(), c.float(), attn_mask=allowed))
        real = run(lambda a, b, c: attention8(a, b, c, W))
        errs = [rel(real[i], exact[i]) for i in range(4)]
        good = all(torch.isfinite(t).all() for t in real) and errs[0] < 0.05 and max(errs[1:]) < 0.15
        ok &= good
        print(f"  window {W or 'none (global)'}: error vs 32-bit attention: output {errs[0]:.4f}, dq {errs[1]:.4f}, "
              f"dk {errs[2]:.4f}, dv {errs[3]:.4f} {'ok' if good else 'TOO LARGE'}", flush=True)
    # (2 Dec) the learned sink against arch.masked_attention (the sink as one more score with value zero), 32-bit
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import arch
    sink0 = torch.randn(H, device="cuda") * 1.5

    def run_s(fn):
        a, b, c = (t.detach().clone().requires_grad_() for t in (q, k, v))
        s = sink0.clone().requires_grad_()
        o = fn(a, b, c, s)
        o.backward(g)
        return o.float(), a.grad.float(), b.grad.float(), c.grad.float(), s.grad.float()
    for W in (0, 512):
        exact = run_s(lambda a, b, c, s: arch.masked_attention(a.float(), b.float(), c.float(), W, s))
        real = run_s(lambda a, b, c, s: attention8(a, b, c, W, s))
        errs = [rel(real[i], exact[i]) for i in range(5)]
        good = all(torch.isfinite(t).all() for t in real) and errs[0] < 0.05 and max(errs[1:]) < 0.15
        ok &= good
        print(f"  with a sink, window {W or 'none (global)'}: output {errs[0]:.4f}, dq {errs[1]:.4f}, dk {errs[2]:.4f}, "
              f"dv {errs[3]:.4f}, sink gradient {errs[4]:.4f} {'ok' if good else 'TOO LARGE'}", flush=True)
    o37 = attention8(q[:, :, :37], k[:, :, :37], v[:, :, :37]).float()
    e37 = rel(o37, F.scaled_dot_product_attention(q[:, :, :37].float(), k[:, :, :37].float(), v[:, :, :37].float(), is_causal=True))
    ok &= e37 < 0.05
    print(f"  37 positions (filled to 64): vs 32-bit {e37:.4f}", flush=True)
    f = torch.compile(lambda a, b, c, s: attention8(a, b, c, 256, s).float().square().mean())
    a, b, c = (t.detach().clone().requires_grad_() for t in (q, k, v))
    s = sink0.clone().requires_grad_()
    f(a, b, c, s).backward()
    fin = all(t.grad is not None and torch.isfinite(t.grad).all() for t in (a, b, c, s))
    ok &= fin
    print(f"  compiled forward and backward: {'OK' if fin else 'NOT FINITE'}", flush=True)

    def gpu_ms(fn, n=20):
        for _ in range(3):
            fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / n
    fx = torch.compile(flex_attention)
    for W in (0, 512):
        bm = create_block_mask((lambda b_, h_, qi, ki: (qi >= ki) & (qi - ki < W)) if W else (lambda b_, h_, qi, ki: qi >= ki),
                               None, None, T, T, device="cuda")
        a, b, c = (t.detach().clone().requires_grad_() for t in (q, k, v))
        t_fx_f = gpu_ms(lambda: fx(a, b, c, block_mask=bm, kernel_options={"BACKEND": "TRITON"}))
        t_fx = gpu_ms(lambda: fx(a, b, c, block_mask=bm, kernel_options={"BACKEND": "TRITON"}).backward(g))
        t_8_f = gpu_ms(lambda: attention8(a, b, c, W))
        t_8 = gpu_ms(lambda: attention8(a, b, c, W).backward(g))
        s = sink0.clone().requires_grad_()
        t_8s = gpu_ms(lambda: attention8(a, b, c, W, s).backward(g))
        print(f"  ms per layer (8 x 1024, 8 heads), window {W or 'none'}: FlexAttention guess {t_fx_f:.3f}, both "
              f"{t_fx:.3f} | 8-bit guess {t_8_f:.3f}, both {t_8:.3f}, both with a sink {t_8s:.3f}", flush=True)
    print("ALL OK" if ok else "SOMETHING WRONG", flush=True)
