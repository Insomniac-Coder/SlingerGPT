"""8-bit attention, IMITATED for measuring its loss (1 Dec, owner: "Check the last 3 and let me know how much loss each
causes"). Not fast: the same rounding as an FP8 attention routine (FlashAttention-3's FP8 forward), done with ordinary
maths, so the loss it causes can be measured before a real routine is built.
  - q, k, v rounded to FP8 e4m3 with one scale per (row, head, 64 positions) (scale = block max / 448);
  - scores and softmax in 32-bit; the attention weights P rounded to FP8 as P x 448 (P <= 1, FlashAttention-3's
    fixed scale); P V summed in 32-bit;
  - the backward pass straight-through (16-bit maths on the rounded values), recomputed per layer (memory).
Plain causal layers only (no window, no sink, as many key heads as query heads).
    arch.ATTN8 = attn8.attend8   (research/arch.attend then calls it)"""
import torch
from torch.utils.checkpoint import checkpoint


def _fq8(t, block=64):
    b, h, T, d = t.shape
    tb = t.float().reshape(b, h, T // block, block, d)
    s = (tb.abs().amax((-1, -2), keepdim=True) / 448).clamp_min(1e-30)
    q = ((tb / s).to(torch.float8_e4m3fn).float() * s).reshape(b, h, T, d)
    return t + (q.to(t.dtype) - t).detach()


def _inner(q, k, v):
    T, d = q.shape[2], q.shape[3]
    s = (_fq8(q).float() @ _fq8(k).float().transpose(-1, -2)) * d ** -0.5
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    p = torch.softmax(s, -1)
    p = p + ((p * 448).to(torch.float8_e4m3fn).float() / 448 - p).detach()
    return (p @ _fq8(v).float()).to(q.dtype)


def attend8(blk, q, k, v, mask=None):
    assert not getattr(blk, "window", 0) and getattr(blk, "sink", None) is None and k.shape[1] == q.shape[1]
    assert q.shape[2] % 64 == 0
    if torch.is_grad_enabled() and q.requires_grad:
        return checkpoint(_inner, q, k, v, use_reentrant=False)
    return _inner(q, k, v)
