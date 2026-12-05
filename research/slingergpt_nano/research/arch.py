"""Model variants for the phase-2 tests (T2 speed/memory at 500M, T3 quality at 124M).

  modern=False  today's GPT-2 block: LayerNorm, GELU MLP, learned positions, biases (as gpt128.py)
  modern=True   RMSNorm, SwiGLU, RoPE, QK-norm (RMSNorm on each query and key head), no biases
  engram=(2, 6) Engram lookup memory before those blocks (DeepSeek, arXiv 2601.07372; simplified, see Engram)
Precision: set_precision(model, "bf16" | "fp8" | "nvfp4"). Optimiser: optimizers(model, "adamw" | "muon", lr).
"""
import contextlib
import math
from dataclasses import dataclass
import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import AuxRequest, create_block_mask, flex_attention
try:   # the experts' grouped multiply (research/grouped_mm.py, Triton): GPU only
    from grouped_mm import make_meta, swiglu_experts
except ImportError:
    make_meta = swiglu_experts = None

# This Windows PyTorch build has no flash attention; cuDNN's is 1.6x faster than the default memory-efficient
# kernel on this GPU with identical results (attn_bench.py). The others stay as fallbacks, in this order.
ATTENTION = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


@dataclass
class Cfg:
    layers: int = 12
    width: int = 768
    heads: int = 12
    ffn: int = 2048            # SwiGLU hidden size (modern); the GPT-2 block uses 4 x width
    vocab: int = 50304
    context: int = 1024
    modern: bool = True
    rope: bool = None           # the four parts of `modern`, switchable one at a time (None = follow `modern`)
    qknorm: bool = None
    swiglu: bool = None
    rms: bool = None            # RMSNorm and no biases
    engram: tuple = ()          # block indices that get an Engram memory in front of them
    engram_slots: int = 49157   # rows per hash table (a prime); 2 orders x 8 hashes x 2 layers x 49k x 64 = 100M
    engram_hashes: int = 8
    engram_dim: int = 64
    engram_lr: float = 5.0      # the Engram tables' learning rate as a multiple of the main one (Adam, no decay; 26 Nov, owner)
    engram_decay: bool = False  # True: the Engram tables get the same weight decay as the rest of the model (27 Nov, owner)
    pad: int = 50256            # token that stands in for "before the window" in the lookup memory (end-of-text)
    zero_init: bool = False     # each block's output matrices start at zero, so a fresh block changes nothing (speed-run)
    skips: bool = False         # every block also sees the raw token embedding and block 0's attention values (speed-run)
    untied: bool = False        # separate input and output tables instead of one shared table
    relu2: bool = False         # feed-forward = ReLU squared at 4 x width (speed-run); replaces GELU / SwiGLU
    ffn_scale: float = 1.0      # thinner (< 1) or wider feed-forward
    hourglass: int = 0          # k > 0: all blocks but the first and last work on one position per k tokens
    gate: float = 0.0           # > 0: only about this share of the tokens goes through the blocks between the first and last
    gate_mode: str = "probe"    # who picks them. "probe": a side-reader predicts each token's loss from its state after
                                #   block 0 and the predicted-hard ones pass; every token is judged on its own, so the
                                #   rule is the same in training and in use. "learned": a router trained end to end
                                #   takes the top share of each window (Mixture-of-Depths style; it sees the whole
                                #   window, so its held-out loss is slightly flattering). "random": a random share.
    gate_cap: float = 2.0       # one window may send at most this many times its budget through the middle blocks
    fp8: bool = False           # the blocks' matrix multiplies in 8-bit (torchao Float8Linear); weights stay 32-bit
    kv_heads: int = 0           # > 0: grouped-query attention, this many key/value heads shared by the query heads (24 Nov)
    attn_gate: bool = False     # a learned gate per head on each attention output, 2 x sigmoid(x W), W starting at zero (24 Nov)
    experts: int = 0            # > 0: the feed-forward part cut into this many equal experts, a picker per layer (24 Nov)
    expert_k: int = 4           # experts each piece uses
    shared_experts: int = 0     # (2 Dec, task 2) the first this-many experts are used by every piece at weight 1 (no
                                #   picker score, no balance); expert_k more are picked from the rest (DeepSeekMoE)
    router_lr: float = 1.0      # the pickers' AdamW rate as a multiple of the main rate (2 Dec, task 2; 1.0 = as before,
                                #   in the flat group). nls only (research/nls/mech/base.py optimizers)
    experts_masked: bool = False  # compute every expert and scale the unchosen by 0: the same maths, no sorting or
                                  # pausing (24 Nov: the laptop's grouped multiply paused 624 times per update)
    local_window: int = 0       # > 0: every layer not in global_layers looks back only this many pieces (24 Nov)
    global_layers: tuple = ()   # layer indices (from 0) that keep the full look-back when local_window > 0
    attn_sink: bool = False     # one learned 'look at nothing' score per head and layer (24 Nov)
    rope_base: float = 10000.0  # rotary base; GPT.set_rope_base() changes it mid-run (the 500M's 16,384 phase: 1,000,000)
    sample_grad: float = 0.0    # > 0: each weight matrix's gradient is estimated from this share of the token rows,
                                #   picked in proportion to their contribution and reweighted (unbiased)

    def __post_init__(self):
        for part in ("rope", "qknorm", "swiglu", "rms"):
            if getattr(self, part) is None:
                setattr(self, part, self.modern)


def rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class _SampledLinear(torch.autograd.Function):
    """A linear layer whose weight gradient is a reweighted sample of token rows. The signal passed to earlier
    layers is exact. Rows are drawn in proportion to |input row| x |gradient row| (the size of that row's
    contribution) and divided by their odds, so the estimate is right on average."""
    @staticmethod
    def forward(ctx, x, w, b, share):
        ctx.save_for_backward(x, w)
        ctx.share, ctx.has_bias = share, b is not None
        return F.linear(x, w, b)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gx = (g @ w.to(g.dtype)).to(x.dtype)
        x2, g2 = x.reshape(-1, x.shape[-1]).to(g.dtype), g.reshape(-1, g.shape[-1])
        size = x2.float().norm(dim=1) * g2.float().norm(dim=1) + 1e-20
        m = max(1, int(ctx.share * size.numel()))
        pick = torch.multinomial(size, m, replacement=True)
        scale = (size.sum() / (m * size[pick])).to(g.dtype)
        gw = ((g2[pick] * scale[:, None]).t() @ x2[pick]).to(w.dtype)
        return gx, gw, (g2.float().sum(0).to(w.dtype) if ctx.has_bias else None), None


class SampledLinear(nn.Linear):
    def __init__(self, i, o, bias, share):
        super().__init__(i, o, bias=bias)
        self.share = share

    def forward(self, x):
        if not self.training:
            return F.linear(x, self.weight, self.bias)
        return _SampledLinear.apply(x, self.weight, self.bias, self.share)


def split_gqa(qkv, w, kv, hd):
    """Grouped-query attention: the q part (width w) and the k, v parts (kv heads each), as (b, heads, t, hd)."""
    b, t, _ = qkv.shape
    q, k, v = qkv.split([w, kv * hd, kv * hd], -1)
    return (q.view(b, t, -1, hd).transpose(1, 2), k.view(b, t, kv, hd).transpose(1, 2), v.view(b, t, kv, hd).transpose(1, 2))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        w, self.c, self.hd = c.width, c, c.width // c.heads
        Norm, bias = (nn.RMSNorm, False) if c.rms else (nn.LayerNorm, True)
        self.n1, self.n2 = Norm(w), Norm(w)
        Linear = (lambda i, o, bias: SampledLinear(i, o, bias, c.sample_grad)) if c.sample_grad else nn.Linear
        self.kv = c.kv_heads or c.heads   # key/value heads (grouped-query attention when fewer than the query heads)
        assert c.heads % self.kv == 0 and not (self.kv != c.heads and c.skips)
        self.qkv = Linear(w, w + 2 * self.kv * self.hd, bias=bias)   # = 3 x width without grouped-query attention
        if c.attn_gate:   # starts at exactly 1 (W = 0), so a fresh gate changes nothing (GPT.__init__ zeroes W last)
            self.ogate = nn.Linear(w, c.heads, bias=False)
            nn.init.zeros_(self.ogate.weight)
        self.o = Linear(w, w, bias=bias)
        if c.qknorm:
            self.qn, self.kn = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)
        self.gated = c.swiglu and not c.relu2
        self.up = Linear(w, (2 if self.gated else 1) * c.ffn, bias=bias)   # SwiGLU: gate and up side by side
        self.down = Linear(c.ffn, w, bias=bias)
        self.window = 0   # set by GPT: > 0 for a local layer
        if c.attn_sink:
            self.sink = nn.Parameter(torch.zeros(c.heads))
        if c.experts:   # the picker (24 Nov): sigmoid scores; a bias, moved after each update, only for choosing (DeepSeek-V3)
            assert self.gated and c.ffn % c.experts == 0 and c.experts <= 256 and not (c.sample_grad or c.skips or c.fp8)
            self.router = nn.Linear(w, c.experts, bias=False)
            self.register_buffer("expert_bias", torch.zeros(c.experts))
            self.register_buffer("expert_load", torch.zeros(c.experts), persistent=False)
        if c.skips:
            self.a, self.b = nn.Parameter(torch.zeros(())), nn.Parameter(torch.tensor(0.5))

    def forward(self, x, cos, sin, x0=None, v0=None, mask=None):
        b, t, w = x.shape
        if x0 is not None:
            x = x + self.a * x0
        xn = self.n1(x)
        if self.kv == self.c.heads:
            q, k, v = self.qkv(xn).view(b, t, 3, -1, self.hd).transpose(1, 3).unbind(2)   # (b, heads, t, hd)
        else:
            q, k, v = split_gqa(self.qkv(xn), w, self.kv, self.hd)
        if v0 is not None:
            v = v + self.b * (v0 - v)
        if self.c.qknorm:
            q, k = self.qn(q), self.kn(k)
        if self.c.rope:
            q, k = rope(q, cos, sin), rope(k, cos, sin)
        a = attend(self, q, k, v, mask)
        if hasattr(self, "ogate"):
            a = a * (2 * torch.sigmoid(self.ogate(xn))).transpose(1, 2).unsqueeze(-1)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, w))
        if self.c.experts:
            x = x + experts_ffn(self, self.n2(x), self.up.weight, self.up.bias, self.down.weight, self.down.bias)
            return x
        h = self.up(self.n2(x))
        if self.gated:
            h = F.silu(h[..., : h.shape[-1] // 2]) * h[..., h.shape[-1] // 2:]
        else:
            h = F.relu(h).square() if self.c.relu2 else F.gelu(h)
        x = x + self.down(h)
        return (x, v) if self.c.skips else x


_MASKS = {}
# On the GPU the masks are made by a compiled create_block_mask: it works the rule out block by block. Uncompiled it
# first writes the rule as a full (pieces x pieces) table with 64-bit position tables beside it: several GB at 16,384
# pieces (24 Nov: that is the likely cause of the laptop hanging in the first 16,384-piece test).
_compiled_block_mask = torch.compile(create_block_mask)
# FlexAttention's standard routine at every length. Left to choose, PyTorch takes another one ("decoding") for texts
# shorter than 128 pieces, and the installed Triton cannot build that one ("Block pointers have been removed"; 25 Nov,
# the facts quiz's 30-piece texts once scoring ran compiled). From 128 pieces on the choice was the standard one anyway.
FLEX = {"BACKEND": "TRITON"}


def _make_mask(mask_mod, b, t, device):
    make = _compiled_block_mask if torch.device(device).type == "cuda" else create_block_mask
    return make(mask_mod, b, None, t, t, device=device)


@torch.compiler.disable   # built once per (length, look-back) outside compiled code, then reused
def block_mask(t, window, device):
    key = (t, window, str(device))
    if key not in _MASKS:
        def mask_mod(b, h, qi, kv):
            ok = kv <= qi
            if window:
                ok = ok & (qi - kv < window)
            return ok
        _MASKS[key] = _make_mask(mask_mod, None, t, device)
    return _MASKS[key]


@torch.compiler.disable   # built outside compiled code, as block_mask; it depends on the batch, so it is not kept
def document_mask(idx, window=0, eot=0):
    """block_mask for windows that hold several documents (the 500M's long-document phase): a piece also sees only
    its own document. A document ends with piece `eot`, which still belongs to the document it closes. On the CPU
    (checks) the same rule comes as a full (b, 1, t, t) table, for masked_attention."""
    b, t = idx.shape
    end = (idx == eot).int()
    doc = end.cumsum(1) - end                                    # (b, t): the document each piece is in
    if idx.device.type == "cpu":
        i, j = torch.arange(t).view(-1, 1), torch.arange(t).view(1, -1)
        ok = (j <= i) & (i - j < window) if window else (j <= i)
        return (ok & (doc[:, :, None] == doc[:, None, :]))[:, None]

    def mask_mod(bi, h, qi, kv):
        ok = (kv <= qi) & (doc[bi, qi] == doc[bi, kv])
        if window:
            ok = ok & (qi - kv < window)
        return ok
    return _make_mask(mask_mod, b, t, idx.device)


def masked_attention(q, k, v, window, sink, allowed=None):
    """The same maths as attend() written out with a full score table (slow; for the CPU and for checks).
    allowed (b, 1, t, t): which pieces each piece may look at, instead of all pieces up to `window` back."""
    t, d = q.shape[2], q.shape[3]
    s = (q @ k.transpose(-1, -2)).float() / math.sqrt(d)
    i = torch.arange(t, device=q.device).view(-1, 1)
    j = torch.arange(t, device=q.device).view(1, -1)
    ok = allowed if allowed is not None else (j <= i) & (i - j < window) if window else (j <= i)
    s = s.masked_fill(~ok, float("-inf"))
    if sink is not None:
        s = torch.cat([sink.float().view(1, -1, 1, 1).expand(s.shape[0], -1, t, 1), s], -1)
        v = torch.cat([v.new_zeros(v.shape[0], v.shape[1], 1, v.shape[3]), v], 2)
        wide = torch.promote_types(v.dtype, torch.float32)   # as attend(): with a sink, 32-bit until one final rounding
        return (torch.softmax(s, -1).to(wide) @ v.to(wide)).to(v.dtype)
    return (torch.softmax(s, -1).to(v.dtype) @ v)


def per_query_head(q, k, v):
    """Keys and values copied out to one head per query head (as they are if they already have one each)."""
    r = q.shape[1] // k.shape[1]
    return (k, v) if r == 1 else (k.repeat_interleave(r, 1), v.repeat_interleave(r, 1))


ATTN8 = None   # 1 Dec: research/attn8.attend8 to imitate 8-bit attention (loss check only); None: off
SHARE_KV = True   # cuDNN's attention with shared key/value heads (False: copied out to 6 heads, as before 25 Nov)
# cuDNN's attention does not repeat bit for bit: its gradient for the queries comes out a last bit different in single
# numbers now and then, on the same inputs (25 Nov; fixes.md section 31: 147 times in 39,000 repeats of single calls,
# in 17 of 26 layers, more often the longer the text; its output and the keys' and values' gradients always repeat;
# no cuDNN or PyTorch setting changes it). FlexAttention with the plain causal mask is the same maths, has no atomic
# adds and repeated every time. A model that builds its masks itself (loopslot5.Model._attention_masks) therefore
# hands the all-global layers the causal mask while training, which sends them to FlexAttention in attend();
# scoring (no gradient) stays on cuDNN. Cost per update with every layer global: -2.7% at 1,024 pieces, +0.7% at
# 2,048, +4.0% at 4,096, +14% at 16,384 (FlexAttention's backward pass is the slower one on long texts).


def _aligned(t):
    """t as cuDNN's attention can read it next to shared heads. Found 25 Nov (work/exp/p2/attn_probe.py): with shared
    heads every piece's numbers must start on a 16-byte boundary, or the routine stops with "CUDA error: misaligned
    address". v is a view into the joint q/k/v(/gate) result: with rows of 774 numbers (1,548 bytes) it failed, with
    768, 776 or 784 it ran (same bits as the copy to 6 heads), and with rows of 776 starting 4 bytes off it failed
    again. loopslot.run_block therefore fills that result's rows up to a multiple of 8 numbers; anything else that
    is not aligned is copied here (3 heads: half of what the copy to 6 heads moved). The check is on the head size and
    the strides: a view into such a joint result starts a whole number of heads into its row. (Asking a tensor for
    its offset would split the compiled forward pass in two at every layer.)"""
    step = 16 // t.element_size()
    return t if t.shape[-1] % step == 0 and all(s % step == 0 for s in t.stride()[:-1]) else t.contiguous()


def attend(blk, q, k, v, mask=None):
    """Causal attention (q, k, v: batch, heads, pieces, head size). Default: exactly the old fused routine. A local
    layer (blk.window > 0) looks back only `window` pieces. With a learned sink each head has one extra "look at
    nothing" score s with value zero; that is exactly the plain result times sigmoid(lse - s), lse being the log of
    the plain softmax total, which the attention routine returns (24 Nov: the same maths as an extra key, without
    the extra key, whose gradient queued up on one number per head).
    mask: the layer's block_mask or document_mask (given by the caller, or built here for a local layer or a sink).
    k and v may have fewer heads than q (Cfg.kv_heads; query head h reads key/value head h // (heads // kv_heads)).
    Both routines read the shared heads as they are (25 Nov; before, every layer first copied them out to one per
    query head, and the gradients were added back down afterwards)."""
    if ATTN8 is not None:
        return ATTN8(blk, q, k, v, mask)
    sink = getattr(blk, "sink", None)
    shared = k.shape[1] != q.shape[1]
    if mask is None and not blk.window and sink is None:
        with sdpa_kernel(ATTENTION, set_priority=True):
            if shared and SHARE_KV and q.is_cuda:   # cuDNN reads the shared heads itself: the same bits as with the copy
                return F.scaled_dot_product_attention(*map(_aligned, (q, k, v)), is_causal=True, enable_gqa=True)
            return F.scaled_dot_product_attention(q, *per_query_head(q, k, v), is_causal=True)
    table = mask if torch.is_tensor(mask) else None   # a document mask on the CPU
    if table is not None or (q.device.type == "cpu" and torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v))):
        return masked_attention(q, *per_query_head(q, k, v), blk.window, sink, table)   # FlexAttention has no backward on the CPU (CPU checks only)
    if mask is None:
        mask = block_mask(q.shape[2], blk.window, q.device)
    if sink is None:
        return flex_attention(q, k, v, block_mask=mask, kernel_options=FLEX, enable_gqa=shared)
    # return_aux, not the older return_lse: that one shows a one-time warning, and the "shown" flag it sets made
    # torch.compile build the whole forward pass a second time on its second call (24 Nov)
    a, aux = flex_attention(q, k, v, block_mask=mask, return_aux=AuxRequest(lse=True), kernel_options=FLEX, enable_gqa=shared)
    # the sink's factor goes on in 32-bit and the product is rounded to 16-bit once (owner, 24 Nov; before, the factor
    # itself was rounded to 16-bit first)
    return (a.float() * torch.sigmoid(aux.lse - sink.view(1, -1, 1).to(aux.lse.dtype)).unsqueeze(-1)).to(a.dtype)


def experts_ffn(blk, h, Wup, bup, Wdown, bdown):
    if blk.c.experts_masked:
        return experts_masked(blk, h, Wup, bup, Wdown, bdown)
    return experts_sparse(blk, h, Wup, bup, Wdown, bdown)


@contextlib.contextmanager
def _no_tf32():
    """32-bit matrix multiplies in full 32-bit inside this block (research/lab.py switches TF32 on for the whole program)."""
    was = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = was


# The picker's scores x @ w.T in true 32-bit (owner, 24 Nov). Registered as an operation so that the TF32 switch is
# turned off around the multiply when it RUNS, in compiled code too (compiled code would otherwise run the multiply
# with whatever the program-wide switch says, and a fused multiply-and-add written out in its place was slower: by
# 15 ms per update for the scores alone, 70 ms with the gradients too; test50m/audit/fixes.md, section 19).
# The gradients are the two usual matrix multiplies, as they always were.
@torch.library.custom_op("slinger::scores32", mutates_args=())
def _scores32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    with _no_tf32():
        return F.linear(x, w)


@_scores32.register_fake
def _(x, w):
    return x.new_empty(x.shape[0], w.shape[0])


def _scores32_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _scores32_backward(ctx, g):
    x, w = ctx.saved_tensors
    return g @ w, g.t() @ x


_scores32.register_autograd(_scores32_backward, setup_context=_scores32_setup)


def expert_choice(blk, x):
    """Each piece's expert_k experts (highest sigmoid score + balance bias) and their weights: the chosen scores
    (without the bias) normalised to sum 1 and scaled by expert_k (Inkling). Scores in 32-bit (as DeepSeek-V3):
    really 32-bit since 24 Nov (owner's word). Before, the program-wide TF32 switch made this multiply keep only
    about 10 bits of each number, so near-equal scores could be picked in the other order."""
    E, k = blk.c.experts, blk.c.expert_k
    S = getattr(blk.c, "shared_experts", 0)
    acc = torch.promote_types(x.dtype, torch.float32)
    with torch.autocast("cuda", enabled=False):
        s = torch.sigmoid(_scores32(x.to(acc), blk.router.weight.to(acc)))      # (N, E)
    if S:   # (2 Dec) experts 0..S-1 for every piece at weight 1; k picked from the others as below
        sel = (s[:, S:] + blk.expert_bias[S:]).topk(k, dim=-1).indices + S
        g = s.gather(1, sel)
        g = g / g.sum(-1, keepdim=True).clamp_min(1e-9) * k
        N = x.shape[0]
        return (torch.cat([torch.arange(S, device=x.device).expand(N, S), sel], 1),
                torch.cat([g.new_ones(N, S), g], 1), acc)
    sel = (s + blk.expert_bias).topk(k, dim=-1).indices                         # (N, k)
    g = s.gather(1, sel)
    return sel, g / g.sum(-1, keepdim=True).clamp_min(1e-9) * k, acc


def experts_masked(blk, h, Wup, bup, Wdown, bdown):
    """experts_sparse's maths computed densely: every expert works on every piece and is then scaled by its weight,
    0 for the experts a piece did not choose (so they add nothing and get no gradient from it). No sorting, no
    pausing, fully compilable; it does not save the 3/4 of the feed-forward maths that skipping would."""
    E = blk.c.experts
    b, t, w = h.shape
    x = h.reshape(-1, w)
    N, ffn = x.shape[0], Wdown.shape[1]
    sel, g, acc = expert_choice(blk, x)
    gates = torch.zeros(N, E, device=x.device, dtype=acc).scatter(1, sel, g)       # (N, E)
    if blk.training:
        with torch.no_grad():
            blk.expert_load += (gates > 0).sum(0).to(blk.expert_load.dtype)
    a = F.linear(x, Wup, bup)
    a = F.silu(a[..., :ffn]) * a[..., ffn:]
    a = (a.view(N, E, ffn // E) * gates.to(a.dtype).unsqueeze(-1)).view(N, ffn)
    return F.linear(a, Wdown, bdown).to(h.dtype).view(b, t, w)


def experts_sparse(blk, h, Wup, bup, Wdown, bdown):
    """The feed-forward part as c.experts equal experts (24 Nov). Expert e is rows e*f:(e+1)*f of each half of the
    SwiGLU up matrix and columns e*f:(e+1)*f of the down matrix, so the stored matrices keep their dense shapes (and
    the 4+11 rounding works on them unchanged). Each piece uses its expert_k chosen experts (expert_choice). No piece
    is dropped: the (piece, choice) rows are sorted by expert and each expert multiplies only its own rows; on the GPU
    in research/grouped_mm.py, with nothing waiting for the processor and every gradient read, not added into place.
    Every size here is fixed in advance, so torch.compile compiles this part with the rest (24 Nov).
    Each piece's k results are weighted before the down matrix, not after: sum_j g_j (h_j Wd) = sum_j (g_j h_j) Wd.
    The weight goes on in 32-bit and the product is rounded to 16-bit once, as the down multiply's input; so no
    (pieces x k, width) table of results has to be kept for the backward pass, and the gradient is read per piece."""
    E, k = blk.c.experts, blk.c.expert_k
    b, t, w = h.shape
    x = h.reshape(-1, w)
    N, f = x.shape[0], Wdown.shape[1] // E
    sel, g, acc = expert_choice(blk, x)
    k = sel.shape[1]   # (2 Dec) expert_k, plus the shared experts if any
    ids = sel.flatten()                                                          # expert of each (piece, choice)
    counts = torch.zeros(E, dtype=torch.long, device=x.device).scatter_add_(0, ids, torch.ones_like(ids))   # no pause (bincount pauses)
    if blk.training:
        with torch.no_grad():
            blk.expert_load += counts.to(blk.expert_load.dtype)
    order = ids.to(torch.uint8).argsort(stable=True)   # slots sorted by expert (8-bit keys: the same order, 1 sorting pass)
    Wu, Wd = Wup.view(2, E, f, w), Wdown.view(w, E, f)
    bu = None if bup is None else bup.view(2, E, f)
    if x.is_cuda:   # the multiplies read each piece where it is and add each piece's results up: no copies
        dt = torch.bfloat16
        # SwiGLU and the picker weight go on inside the up multiply (25 Nov; grouped_mm.swiglu_experts): each expert's
        # gate and up rows side by side in pairs, in the 16-bit copy that is made anyway
        Wt = Wu.permute(1, 2, 0, 3).reshape(E, 2 * f, w).to(dt)                   # (E, 2f, w)
        bt = None if bu is None else bu.permute(1, 2, 0).reshape(E, 2 * f).to(dt)
        y = swiglu_experts(x.to(dt), Wt, bt, g.flatten(), Wd.permute(1, 2, 0).to(dt, memory_format=torch.contiguous_format),
                           make_meta(counts), order, k)                            # (N, w): the k weighted results added up
    else:   # CPU (checks): one expert at a time, the same maths
        inv = torch.empty_like(order)
        inv[order] = torch.arange(N * k, device=x.device)
        weight = g.flatten()[order].unsqueeze(1)                                 # each sorted row's weight
        xs = x.unsqueeze(1).expand(N, k, w).reshape(N * k, w)[order]
        parts, at = [], 0
        for e, n in enumerate(counts.tolist()):
            xe = xs[at:at + n]
            a1 = F.linear(xe, Wu[0, e], None if bu is None else bu[0, e])
            a2 = F.linear(xe, Wu[1, e], None if bu is None else bu[1, e])
            parts.append(F.linear(F.silu(a1) * a2 * weight[at:at + n], Wd[:, e]))
            at += n
        y = torch.cat(parts)[inv].view(N, k, w).sum(1, dtype=acc)
    if bdown is not None:
        y = y + bdown.to(acc)
    return y.to(h.dtype).view(b, t, w)


class Engram(nn.Module):
    """Hashed 2- and 3-gram lookup memory, gated by the hidden state (Engram, arXiv 2601.07372, simplified:
    no vocabulary normalisation, one table per order x hash). Each position looks up the rows for the token
    pair and triple ending there; a gate sigmoid(norm(h) . norm(k) / sqrt(width)) decides how much to add."""
    def __init__(self, c, seed):
        super().__init__()
        self.c, n = c, 2 * c.engram_hashes
        self.table = nn.Embedding(n * c.engram_slots, c.engram_dim)
        nn.init.normal_(self.table.weight, std=0.02)
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("mult", torch.randint(1, 2**31 - 1, (n, 3), generator=g), persistent=True)
        self.register_buffer("base", torch.arange(n) * c.engram_slots, persistent=False)
        self.k = nn.Linear(n * c.engram_dim, c.width, bias=False)
        self.v = nn.Linear(n * c.engram_dim, c.width, bias=False)
        self.qn, self.kn = nn.RMSNorm(c.width), nn.RMSNorm(c.width)
        self.conv = nn.Conv1d(c.width, c.width, 4, groups=c.width, padding=3, bias=False)
        nn.init.zeros_(self.conv.weight)   # starts as plain gated memory; the short convolution is learned

    def rows(self, idx):
        p1, p2 = F.pad(idx, (1, 0), value=self.c.pad)[:, :-1], F.pad(idx, (2, 0), value=self.c.pad)[:, :-2]
        grams = torch.stack((p2, p1, idx), -1)                       # (b, t, 3): the triple ending here
        h = self.c.engram_hashes
        tri = (grams.unsqueeze(2) * self.mult[h:]).sum(-1)           # 3-gram hashes
        bi = (grams[..., 1:].unsqueeze(2) * self.mult[:h, 1:]).sum(-1)   # 2-gram hashes
        return (torch.cat((bi, tri), 2) % 2147483647) % self.c.engram_slots + self.base   # (b, t, 2h)

    def forward(self, x, idx):
        e = self.table(self.rows(idx)).flatten(2)
        k, v = self.k(e), self.v(e)
        gate = torch.sigmoid((self.qn(x) * self.kn(k)).sum(-1, keepdim=True) / math.sqrt(x.shape[-1]))
        out = gate * v
        out = out + self.conv(out.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        return x + out


# The piece table's gradient with a fixed order of additions (25 Nov; test50m/audit/fixes.md, section 31). Compiled code
# added each position's gradient row into its piece's row with atomic adds (tl.atomic_add), in whatever order the
# GPU's programs got there, so the 32-bit sums came out a last bit apart (7e-8) every time the same update was run
# again. Here it is PyTorch's own index_put: the positions sorted by piece (a stable sort), each piece's rows added
# one after the other. Kept as one operation, so the compiler cannot put its atomic adds back in. unsafe=True: no
# second check of the indices (it waits for the GPU; the lookup has checked them).
@torch.library.custom_op("slinger::table_grad", mutates_args=())
def _table_grad(g: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    out = g.new_zeros(rows, g.shape[-1])
    return torch._index_put_impl_(out, (idx.reshape(-1),), g.reshape(-1, g.shape[-1]), True, True)


@_table_grad.register_fake
def _(g, idx, rows):
    return g.new_empty(rows, g.shape[-1])


class _Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, idx):
        ctx.save_for_backward(idx)
        ctx.rows = w.shape[0]
        return F.embedding(idx, w)

    @staticmethod
    def backward(ctx, g):
        return _table_grad(g, ctx.saved_tensors[0], ctx.rows), None


class Table(nn.Embedding):
    """nn.Embedding whose gradient is added up in a fixed order (_table_grad): the same sums, the same bits every time."""
    def forward(self, idx):
        return _Lookup.apply(self.weight, idx)


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.recompute = c, False
        self.tokens = Table(c.vocab, c.width)
        self.places = None if c.rope else nn.Embedding(c.context, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        for i, blk in enumerate(self.blocks):   # local / global layers (24 Nov)
            blk.window = c.local_window if c.local_window and i not in c.global_layers else 0
        self.engram = nn.ModuleDict({str(i): Engram(c, seed=i) for i in c.engram})
        self.norm = (nn.RMSNorm if c.rms else nn.LayerNorm)(c.width)
        self.out = nn.Linear(c.width, c.vocab, bias=not c.rms)
        if not c.untied:
            self.out.weight = self.tokens.weight   # tied
        for name, p in self.named_parameters():   # GPT-2 starting values; residual outputs smaller
            if name.startswith("engram") or p.dim() < 2:
                if name.endswith("bias"):
                    nn.init.zeros_(p)
                continue
            nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.layers) if name.endswith(("o.weight", "down.weight")) else 0.02)
        if c.zero_init:
            for block in self.blocks:
                nn.init.zeros_(block.o.weight), nn.init.zeros_(block.down.weight)
        if c.attn_gate:   # owner, 24 Nov: the gate starts at exactly 1 (W = 0), as designed. The loop above had given W
            # random values (std 0.02), so gates started between about 0.8 and 1.2. Zeroed here and not skipped there,
            # so that every other weight still gets the same starting value as before from the same seed.
            for block in self.blocks:
                nn.init.zeros_(block.ogate.weight)
        thin = c.hourglass or c.gate   # the middle blocks see fewer positions: no token-keyed memory or skips in there
        assert not thin or (not c.skips and set(c.engram) <= {0, 1, c.layers - 1} and not (c.hourglass and c.gate))
        assert not c.hourglass or c.context % c.hourglass == 0
        self.scores = self.share = None
        self.trained_padded, self.trained_steps = 0.0, 0
        if c.gate:
            self.probe = nn.Linear(c.width, 1)   # the side-reader (or, for "learned", the router)
            nn.init.zeros_(self.probe.weight) if c.gate_mode == "probe" else nn.init.normal_(self.probe.weight, std=0.02)
            nn.init.constant_(self.probe.bias, 0.0 if c.gate_mode == "probe" else 1.0)
            self.register_buffer("cut", torch.tensor(float("nan")))   # the predicted loss above which a token passes
        half = c.width // c.heads // 2   # the rotary tables: one row per position up to c.context (the longest window)
        self.register_buffer("cos", torch.empty(c.context, half), persistent=False)
        self.register_buffer("sin", torch.empty(c.context, half), persistent=False)
        self.set_rope_base(c.rope_base)

    @torch.no_grad()
    def set_rope_base(self, base):
        """The rotary tables for a new base, written into the same buffers (so compiled code keeps reading them, with
        nothing compiled again). The tables are not saved with the model: after loading one, set its base again.
        The angles and their cos / sin are worked out in 64-bit and then stored in the tables' own precision (owner,
        25 Nov): in 32-bit the angle position x frequency was only right to about 1e-3 at position 16,000."""
        hd = self.c.width // self.c.heads
        freq = 1.0 / base ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)
        ang = torch.outer(torch.arange(self.c.context, dtype=torch.float64), freq)
        self.cos.copy_(ang.cos())
        self.sin.copy_(ang.sin())
        self.c.rope_base = base

    def forward(self, idx):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.out(self.features(idx))

    def features(self, idx, patch=1):
        """The final normalised hidden state (BF16), before the output layer; training feeds it to fused_ce.
        patch > 1 (patch-level training, arXiv 2407.12665): every `patch` tokens are averaged into one position,
        so the result has one row per patch; the lookup memory is skipped, as it is keyed on single tokens."""
        b, t = idx.shape
        k, last = self.c.hourglass, len(self.blocks) - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if patch > 1:
                t //= patch
                x = x.view(b, t, patch, -1).mean(2)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            x0 = x if self.c.skips else None
            v0 = None
            for i, block in enumerate(self.blocks):
                if str(i) in self.engram and patch == 1:
                    x = self.engram[str(i)](x, idx)
                if self.c.gate and 0 < i < last:   # the blocks between the first and last run on the chosen tokens only
                    if i == 1:
                        x = self.middle_on_chosen(x, cos, sin)
                    continue
                if k and i == 1:   # squeeze: the middle blocks see one position per k tokens (their average)
                    full, x, cos, sin = x, x.view(b, t // k, k, -1).mean(2), cos[: t // k], sin[: t // k]
                if k and i == last:   # widen again, shifted by k so that no token receives anything from its own future
                    x = full + F.pad(x.repeat_interleave(k, 1), (0, 0, k, 0))[:, :t]
                    cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
                if self.c.skips:
                    x, v = block(x, cos, sin, x0, v0)
                    v0 = v if v0 is None else v0
                elif self.recompute and self.training:   # store less for the backward pass, recompute it there
                    x = torch.utils.checkpoint.checkpoint(block, x, cos, sin, use_reentrant=False)
                else:
                    x = block(x, cos, sin)
            return self.norm(x).to(torch.bfloat16)


def middle_on_chosen(self, x, cos, sin):
    """Runs the blocks between the first and last on the chosen tokens only; the others keep their state.
    Chosen tokens are gathered to the front in reading order and padded to a common length. Padding sits at the
    end, where causal attention cannot see it, and is thrown away afterwards. Lengths are rounded up to a
    multiple of 16, because the attention kernel plans afresh (tens of ms) for every new length."""
    b, t, w = x.shape
    c = self.c
    want = max(1, round(c.gate * t))
    with torch.autocast("cuda", enabled=False):   # 32-bit, so that scores rarely tie
        score = self.probe((x.detach() if c.gate_mode == "probe" else x).float()).squeeze(-1)   # (b, t)
    if c.gate_mode == "learned":   # exactly the top share of each window
        order = score.detach().topk(want, dim=1).indices.sort(dim=1).values
        count, longest = torch.full((b,), want, device=x.device), want
    else:
        if c.gate_mode == "probe":
            self.scores = score
            if self.training:   # the cut follows the score that the hardest `gate` share of recent tokens exceeded
                now = torch.quantile(score.detach().flatten()[:: max(1, score.numel() // 8192)], 1 - c.gate)
                self.cut.copy_(now if torch.isnan(self.cut) else 0.9 * self.cut + 0.1 * now)
            chosen = score.detach() >= self.cut
        else:
            chosen = torch.rand(b, t, device=x.device) < c.gate
        cap = min(t, max(want, round(c.gate_cap * want)))   # a window full of hard text pays at most gate_cap x the budget: its first `cap` hard tokens pass
        count = chosen.sum(1).clamp(max=cap)
        longest = min(cap, -(-int(count.max()) // 16) * 16)
        order = chosen.float().argsort(dim=1, descending=True, stable=True)[:, :longest]   # chosen first, in reading order
    self.share, self.padded = count.float().mean() / t, longest / t
    if self.training:   # what the middle blocks really worked on over the whole run, padding included
        self.trained_padded, self.trained_steps = self.trained_padded + self.padded, self.trained_steps + 1
    if longest == 0:
        return x
    real = torch.arange(longest, device=x.device) < count[:, None]
    at = order[..., None].expand(-1, -1, w)
    start = xs = x.gather(1, at)
    cs, sn = cos[order][:, None], sin[order][:, None]   # each chosen token keeps the rotary angle of its own position
    weight = score.gather(1, order)[..., None].to(xs.dtype) if c.gate_mode == "learned" else None
    for block in self.blocks[1:-1]:
        ys = block(xs, cs, sn)
        xs = ys if weight is None else xs + weight * (ys - xs)
    return x.scatter(1, at, torch.where(real[..., None], xs, start))


def side(self, per_token_loss):
    """Teaches the side-reader to predict each token's loss, which training has just computed anyway. Kept
    small so that it does not crowd the real gradient out of the shared gradient clip."""
    if not (self.c.gate and self.c.gate_mode == "probe") or self.scores is None:
        return 0.0
    return 0.01 * F.mse_loss(self.scores, per_token_loss.float())


def usage(self):
    if self.share is None:
        return {}
    return {"share of tokens through the middle blocks": round(float(self.share), 3), "padded to": round(self.padded, 3),
            "padded share averaged over training": round(self.trained_padded / max(1, self.trained_steps), 3)}


GPT.middle_on_chosen, GPT.side, GPT.usage = middle_on_chosen, side, usage


def set_precision(model, kind, fp4_skip_last=2):
    """fp8: torchao Float8 on every block linear. nvfp4: NVFP4 on the block linears except the last
    `fp4_skip_last` blocks (NVIDIA's recipe keeps the final blocks in higher precision), FP8 on those.
    The output head, embeddings, norms, attention maths and Engram stay BF16."""
    if kind == "bf16":
        return model
    if kind in ("nvfp4", "nvfp4op"):   # nvfp4: FP4 layer outside torch.compile; nvfp4op: sealed op inside it
        from fp4_sm120 import NVFP4Linear, NVFP4LinearOp, refresh_fp4_weights
        layer = NVFP4LinearOp if kind == "nvfp4op" else NVFP4Linear
        for i, block in enumerate(model.blocks[: len(model.blocks) - fp4_skip_last]):
            for name in ("qkv", "o", "up", "down"):
                setattr(block, name, layer.from_linear(getattr(block, name)))
        refresh_fp4_weights(model)
    from torchao.float8 import convert_to_float8_training
    convert_to_float8_training(model, module_filter_fn=lambda m, name: type(m) is nn.Linear and name.startswith("blocks"))
    return model


def optimizers(model, kind, lr, weight_decay=0.1):
    """AdamW everywhere, or Muon for the block matrices (DeepSeek-V4 / Moonshot practice) with AdamW for the
    embeddings, norms and biases. Engram tables: Adam at c.engram_lr (5) times the learning rate, no weight decay (Engram paper)."""
    named = list(model.named_parameters())
    tables = [p for n, p in named if n.endswith("table.weight")]
    matrices = [p for n, p in named if p.dim() == 2 and n.startswith(("blocks", "engram")) and not n.endswith("table.weight")]
    flat = [p for n, p in named if p.dim() != 2 and n.startswith(("blocks", "engram", "norm"))] + \
           [p for n, p in named if n.startswith(("out.bias", "places", "probe"))]
    embed = [p for n, p in named if n in ("tokens.weight", "out.weight")]
    groups = [{"params": embed, "weight_decay": weight_decay}, {"params": flat, "weight_decay": 0.0}]
    if tables:
        groups.append({"params": tables, "weight_decay": weight_decay if model.c.engram_decay else 0.0, "lr": model.c.engram_lr * lr})
    opts = []
    if kind == "muon":
        opts.append(torch.optim.Muon(matrices, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"))
    else:
        groups.append({"params": matrices, "weight_decay": weight_decay})
    opts.append(torch.optim.AdamW([{"lr": lr, **g} for g in groups], lr=lr, betas=(0.9, 0.95), fused=True))
    assert sum(len(g["params"]) for o in opts for g in o.param_groups) == len(named), "a parameter has no optimiser"
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return opts


CONFIGS = {
    "124m": dict(layers=12, width=768, heads=12, ffn=2048),
    "500m": dict(layers=22, width=1280, heads=20, ffn=3456),   # deep-narrow; every size a multiple of 128 (FP4)
    "proxy": dict(layers=6, width=384, heads=6, ffn=1024),     # ~30M, for many short comparison runs (lab.py)
    "10m": dict(layers=6, width=384, heads=6, ffn=1024, vocab=256, pad=0,  # ~10.7M, byte by byte (lab.py)
                engram_slots=4093, engram_hashes=4, engram_dim=32),
    "30m": dict(layers=6, width=640, heads=10, ffn=1704, vocab=256, pad=0,  # ~29.5M in the body: the 10m body made wider,
                engram_slots=4093, engram_hashes=4, engram_dim=32),         # not deeper, so 128 x 256 still fits a 12 GB card
    "1m": dict(layers=4, width=128, heads=4, ffn=344, vocab=256, pad=0,   # ~0.8M, reads text byte by byte (lab.py)
               engram_slots=1021, engram_hashes=2, engram_dim=16),
}


def build(size, **kw):
    c = Cfg(**{**CONFIGS[size], **kw})   # kw may override the size's own numbers (e.g. layers)
    if not c.swiglu or c.relu2:
        c.ffn = 4 * c.width
    c.ffn = int(c.ffn * c.ffn_scale)
    model = GPT(c).cuda()
    if c.fp8:   # only the block layers: the piece table, the output layer and the lookup memory stay in 16-bit
        from torchao.float8 import convert_to_float8_training
        convert_to_float8_training(model, module_filter_fn=lambda m, name: name.startswith("blocks.") and isinstance(m, nn.Linear))
    return model


def check_sampled_gradient():
    """The sampled weight gradient must equal the exact one on average."""
    torch.manual_seed(0)
    exact, sampled = nn.Linear(24, 16, bias=False).cuda(), SampledLinear(24, 16, False, 0.25).cuda()
    sampled.weight.data.copy_(exact.weight.data)
    x = torch.randn(4096, 24, device="cuda") * torch.rand(4096, 1, device="cuda") ** 4   # a few rows dominate
    target = torch.randn(4096, 16, device="cuda")
    (exact(x) - target).square().sum().backward()
    total = torch.zeros_like(exact.weight)
    for _ in range(400):
        sampled.weight.grad = None
        (sampled(x) - target).square().sum().backward()
        total += sampled.weight.grad
    error = ((total / 400 - exact.weight.grad).norm() / exact.weight.grad.norm()).item()
    assert error < 0.03, error
    print(f"sampled gradient: average of 400 draws is within {error:.1%} of the exact gradient")


if __name__ == "__main__":
    check_sampled_gradient()
    for size, extra in [("124m", {}), ("124m", {"modern": False}), ("124m", {"engram": (2, 6)}), ("500m", {})]:
        m = build(size, **extra)
        n = sum(p.numel() for p in m.parameters())
        x = torch.randint(0, 50257, (2, 256), device="cuda")
        y = m(x)
        assert y.shape == (2, 256, 50304) and torch.isfinite(y).all()
        print(f"{size} {extra}: {n / 1e6:.1f}M parameters (embeddings {m.tokens.weight.numel() / 1e6:.1f}M), forward OK")
        for kind in ("adamw", "muon"):
            optimizers(m, kind, 6e-4)
        del m
