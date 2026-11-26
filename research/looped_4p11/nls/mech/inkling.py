"""Inkling 2 Mini style looping at our size, no experts (owner, 23 Nov: "the first way without experts").

What is copied from Inkling 2 Mini (research/loop/phase1/inkling.md):
  - layout: the first quarter of the stored layers runs once, the middle half runs `passes` times (3) with exactly the
    same weights, the last quarter runs once. With 8 stored layers: 2 first + 4 middle x 3 + 2 last = 16 layer runs.
  - every pass of the middle starts again from the output of the first layers (not from the previous pass);
  - on passes 2 and 3 each middle layer also reads a "message" about what the previous pass produced: per layer, 4
    learned queries (for the Q, K and V inputs and the feed-forward input) softmax-attend over the previous pass's
    block summaries (the middle is 2 blocks; a block's summary = what that block added to the running state, RMS
    normalised). A gate mixes it in: z = [rms(input), rms(message)] -> rank-r bottleneck -> two tanh heads,
    input' = (1 - forget) * input + gain * message, per channel and token;
  - the gate heads start at exactly zero, so the message is fully blocked at the start and the model begins as a
    plain unlooped one (its 3 passes are then identical); the queries start at zero (equal weight on both blocks);
  - no per-loop modifiers, no loop-index embedding, no per-loop norms. Training goes through all 3 passes.
Not copied (not about looping): mixture of experts (owner: without), attention residuals, local/global attention,
attention sinks and output gates, short convolutions. Gate rank: Inkling uses 64 at width 2,304; scaled to width 256
that is ~7, so rank 8.

    python -P research/nls/mech/inkling.py        CPU self-check
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402
import arch  # noqa: E402

INPUTS = ("q", "k", "v", "ffn")


def rms(x):
    return F.rms_norm(x, (x.shape[-1],))


class Gate(nn.Module):
    """Inkling's message controller: input' = (1 - forget) * input + gain * message."""

    def __init__(self, w, rank):
        super().__init__()
        self.mechdown = nn.Linear(2 * w, rank, bias=False)
        self.mechforget = nn.Linear(rank, w, bias=False)
        self.mechgain = nn.Linear(rank, w, bias=False)
        nn.init.zeros_(self.mechforget.weight)   # closed at the start: input' = input exactly
        nn.init.zeros_(self.mechgain.weight)

    def forward(self, cur, msg):
        h = self.mechdown(torch.cat([rms(cur), rms(msg)], -1))
        return (1 - torch.tanh(self.mechforget(h))) * cur + torch.tanh(self.mechgain(h)) * msg


class Model(base.Model):
    def __init__(self, c, first=2, middle=4, last=2, passes=3, groups=2, rank=8, **args):
        super().__init__(c, **args)
        assert c.layers == first + middle + last and middle % groups == 0 and passes >= 1
        assert not (c.skips or c.engram or c.hourglass or c.gate or c.sample_grad or c.fp8)
        self.first, self.middle, self.last, self.passes, self.groups = first, middle, last, passes, groups
        w = c.width
        self.mechq = nn.Parameter(torch.zeros(middle, len(INPUTS), w))   # message queries (3-D: AdamW, no decay)
        self.mechgates = nn.ModuleList(nn.ModuleList(Gate(w, rank) for _ in INPUTS) for _ in range(middle))

    def _layer(self, j, blk, x, cos, sin, summ):
        """Middle layer j (0-based) on a pass with a message from the previous pass's summaries (B, b, t, w)."""
        b, t, w = x.shape
        att = torch.softmax(torch.einsum("nw,Bbtw->nBbt", self.mechq[j].to(summ.dtype), summ), dim=1)   # (4, B, b, t)
        msg = torch.einsum("nBbt,Bbtw->nbtw", att, summ)
        g = self.mechgates[j]
        a = blk.n1(x)
        wq, wk, wv = blk.qkv.weight.split(w)
        bq, bk, bv = (None, None, None) if blk.qkv.bias is None else blk.qkv.bias.split(w)
        q = F.linear(g[0](a, msg[0]), wq, bq).view(b, t, -1, blk.hd).transpose(1, 2)
        k = F.linear(g[1](a, msg[1]), wk, bk).view(b, t, -1, blk.hd).transpose(1, 2)
        v = F.linear(g[2](a, msg[2]), wv, bv).view(b, t, -1, blk.hd).transpose(1, 2)
        if self.c.qknorm:
            q, k = blk.qn(q), blk.kn(k)
        if self.c.rope:
            q, k = arch.rope(q, cos, sin), arch.rope(k, cos, sin)
        with arch.sdpa_kernel(arch.ATTENTION, set_priority=True):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + blk.o(o.transpose(1, 2).reshape(b, t, w))
        h = blk.up(g[3](blk.n2(x), msg[3]))
        if blk.gated:
            h = F.silu(h[..., : h.shape[-1] // 2]) * h[..., h.shape[-1] // 2:]
        else:
            h = F.relu(h).square() if self.c.relu2 else F.gelu(h)
        return x + blk.down(h)

    def features(self, idx, patch=1):
        assert patch == 1
        b, t = idx.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            for blk in self.blocks[: self.first]:
                x = blk(x, cos, sin)
            start, per, summ = x, self.middle // self.groups, None
            mids = self.blocks[self.first: self.first + self.middle]
            for p in range(self.passes):
                x, parts, block_in = start, [], start   # every pass restarts from the first layers' output
                for j, blk in enumerate(mids):
                    x = blk(x, cos, sin) if summ is None else self._layer(j, blk, x, cos, sin, summ)
                    if (j + 1) % per == 0:   # end of a middle block: what it added, normalised
                        parts.append(rms(x - block_in))
                        block_in = x
                summ = torch.stack(parts)   # (blocks, b, t, w) for the next pass
            for blk in self.blocks[self.first + self.middle:]:
                x = blk(x, cos, sin)
            return self.norm(x).to(torch.bfloat16)


def _check():
    torch.manual_seed(0)
    kw = dict(vocab=512, rope=True, qknorm=True, swiglu=True, layers=8, width=256, heads=4, ffn=688, modern=False)
    m = base.make(Model, "1m", device="cpu", **kw)
    x = torch.randint(0, 512, (2, 33))
    with torch.no_grad():   # 1. gates closed: exactly a plain 8-layer model (the 3 passes are identical)
        h = m.tokens(x)
        cos, sin = m.cos[:33].to(h.dtype), m.sin[:33].to(h.dtype)
        for blk in m.blocks:
            h = blk(h, cos, sin)
        plain = m.norm(h).to(torch.bfloat16).float()
        out = m.features(x).float()
    d = float((out - plain).abs().max())
    print(f"gates closed vs a plain 8-layer forward: largest difference {d:.1e}")
    assert d < 1e-6
    # 2. training reaches the gates (the queries only once a gate opens)
    m.features(x).float().pow(2).mean().backward()
    gg = sum(float(g.mechgain.weight.grad.abs().sum()) for gl in m.mechgates for g in gl)
    print(f"gradient reaching the gain heads: {gg:.2e}")
    assert gg > 0 and all(p.grad is not None for n, p in m.named_parameters() if not n.startswith(("mechq", "out")))   # out: the output layer is outside features()
    m.zero_grad(set_to_none=True)
    # 3. an open gate changes the output, and the messages then train the queries
    with torch.no_grad():
        for gl in m.mechgates:
            for g in gl:
                g.mechgain.weight.normal_(0, 0.1)
    out2 = m.features(x).float()
    out2.pow(2).mean().backward()
    print(f"gates opened: output change {float((out2 - plain).abs().max()):.3f}, query gradient {float(m.mechq.grad.abs().sum()):.2e}")
    assert float((out2 - plain).abs().max()) > 1e-3 and float(m.mechq.grad.abs().sum()) > 0 and torch.isfinite(out2).all()
    # 4. sizes, against the 8 stored layers
    layer = sum(p.numel() for p in m.blocks.parameters())
    extra = sum(p.numel() for n, p in m.named_parameters() if n.startswith("mech"))
    emb = m.tokens.weight.numel()
    print(f"stored layers {layer:,} weights + word list {emb:,}; Inkling message parts {extra:,} (+{extra / layer:.1%} on the layers)")
    opts = base.optimizers(m, "muon", 0.008)
    muon = {id(p) for p in opts[0].param_groups[0]["params"]}
    assert id(m.mechq) not in muon and all(id(g.mechgain.weight) in muon for gl in m.mechgates for g in gl)
    print("inkling OK")


if __name__ == "__main__":
    _check()
