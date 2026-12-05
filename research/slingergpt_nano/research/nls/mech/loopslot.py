"""Loop-slot test, step 1 (research/redesign/round2/judge.md, test 4, Stage A): can the 4 passes of a loop stay
alike without hurting the text?

The test model is 10 layers at 128 wide, shaped like the looped 492M in miniature: 1 own layer, then 2 stored
layers run as 4 passes (layer 1 = stored A pass 1, layer 2 = stored B pass 1, layer 3 = A pass 2, ... layer 8 =
B pass 4), then 1 own layer. Every layer keeps its own norms and biases; only the 4 matrices (qkv, o, up, down)
of the 8 middle layers are shared or tied. Everything stays in 16-bit here: this step only asks how alike the
passes can be held, not how to pack them.

    mode="own"            10 layers with their own weights (U16: the "492M" of this test)
    mode="loop"           the 8 middle layers use 2 stored layers unchanged (L0: a plain loop, passes 100% alike)
    mode="pulled", like=r every pass p of stored layer g uses W = M + D_p; M is the shared part (its gradient is
                          the sum over the 4 passes), D_p the pass's own difference. Before every step the
                          differences are rescaled, if needed, so the 4 passes are at least r alike (S16).
    mode="split"          the owner's split slot (22 Nov): each stored weight is 16 bits = a 4-bit part shared by all 4
                          passes + one 3-bit part per pass (4 + 4 x 3). Pass p uses the 7-bit number [shared 4 bits | its
                          own 3 bits], read as an 8-bit number with a 0 appended (nothing random added), times the row's
                          step. So the 4 passes always sit in the same coarse range (one of 16) and differ only inside it.
                          Trained with rounding on from the first step (straight-through): the shared part learns from all
                          4 passes (master M), each pass's own part only from its pass (master M + D_p). hi=4, lo=3 bits.
                          Before every step each pass's master is kept inside its shared cell (hold_in_cell).
    mode="split", order="forward"   the owner's wild variant (22 Nov): the pass's 3 bits go IN FRONT: pass p uses the 7-bit
                          number [its own 3 bits | shared 4 bits]. The own bits pick the coarse range (1 of 8, sign
                          included), the shared bits the fine position inside it, the same for all passes.
    mode="shift"          the fix for the appended split: 4-bit shared value + per pass a 3-bit shift (8 levels, signed)
                          in a step of its own per row and pass, so a pass is no longer confined to the shared cell.
    mode="mult"           the owner's multiply idea (22 Nov): 4-bit float shared weight (0, +-0.5, +-1, +-1.5, +-2, +-3, +-4,
                          +-6) x per pass a 3-bit float factor (x0.5, 0.75, 1, 1.5, 2, 3, 4, 6), times the row's scale.
                          The product is exactly an 8-bit float (1 sign, 3 power, 4 detail bits), so computing it in 32-bit
                          gives the same number. fixed=True: the owner-approved fixes: signed factors (x-4, -2, -1, -0.5,
                          0.5, 1, 2, 4) and no exact 0 in the shared weight (+-0.25 replaces 0).
                          Masters: shared M (learns from all passes) and per-pass factor F_p (learns from its pass only),
                          both rounded straight-through; factors start at x1 (a plain loop) and train with AdamW, no weight
                          decay (decay would pull every factor to 0); factor masters are kept inside the factor range.

Likeness of 4 matrices = the average cosine similarity between every pair of them (1 = identical, 0 = unrelated).
With M the average of the passes and E_s = |M|^2, E_d = mean_p |D_p|^2, that average is (E_s - E_d/3) / (E_s + E_d)
when the passes have equal size, so "at least r alike" caps E_d at E_s (1 - r) / (r + 1/3).

    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/loopslot.py      CPU checks
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402
from base import arch  # noqa: E402

NAMES = ("qkv", "o", "up", "down")


LINEAR4 = None   # set by loopslot5 with nvfp4: research/nvfp4_train.linear, for weights given as (w, wq, ws, wg)
FAST4 = False    # set by loopslot5 with experts_fast4: the 4-bit experts through research/nvfp4_experts.py


def _lin(x, W, b):
    return F.linear(x, W, b) if not isinstance(W, tuple) else LINEAR4(x, W, b)


def _experts_fast4(blk, h, Wup, bup, Wdown, bdown):
    """The 4-bit experts with only each word's chosen experts calculated (1 Dec, owner: "go ahead" / "choose New,
    today's word grouping"): research/nvfp4_experts.py; blocks of 16 never span two experts except the weight
    gradients', which group 16 neighbouring words as today. Wup / Wdown: (weight, its 6 expert copies) (loopslot5)."""
    import nvfp4_experts
    b, t, w = h.shape
    x = h.reshape(-1, w)
    sel, g, acc = arch.expert_choice(blk, x)
    y, counts = nvfp4_experts.experts(x.to(torch.bfloat16), Wup, bup, Wdown, sel, g.reshape(-1),
                                      dense=FAST4 != "own_words")   # ("own_words": timing check only, 1 Dec)
    if blk.training:
        with torch.no_grad():
            blk.expert_load += counts.to(blk.expert_load.dtype)
    if bdown is not None:
        y = y + bdown.float()
    return y.to(h.dtype).view(b, t, w)


def _experts_masked4(blk, h, Wup, bup, Wdown, bdown):
    """arch.experts_masked through the 4-bit multiply (1 Dec, owner: experts in the NVFP4 model): every expert works
    on every piece and is scaled by its picker weight, 0 for the experts a piece did not choose, so the results and
    gradients are those of real experts (arch.experts_sparse); it saves none of the feed-forward maths."""
    E = blk.c.experts
    b, t, w = h.shape
    x = h.reshape(-1, w)
    N, ffn = x.shape[0], (Wdown[0] if isinstance(Wdown, tuple) else Wdown).shape[1]
    sel, g, acc = arch.expert_choice(blk, x)
    gates = torch.zeros(N, E, device=x.device, dtype=acc).scatter(1, sel, g)       # (N, E)
    if blk.training:
        with torch.no_grad():
            blk.expert_load += (gates > 0).sum(0).to(blk.expert_load.dtype)
    a = _lin(x, Wup, bup)
    a = F.silu(a[..., :ffn]) * a[..., ffn:]
    a = (a.view(N, E, ffn // E) * gates.to(a.dtype).unsqueeze(-1)).view(N, ffn)
    return _lin(a, Wdown, bdown).to(h.dtype).view(b, t, w)


def run_block(blk, c, x, cos, sin, W, mask=None):
    """arch.Block.forward with the 4 matrices passed in (W[name]); norms and biases are the layer's own."""
    b, t, w = x.shape
    xn = blk.n1(x)
    kv = getattr(blk, "kv", c.heads)
    Wq, bq, gated = W["qkv"], blk.qkv.bias, hasattr(blk, "ogate")
    fused_gate = gated and not isinstance(Wq, tuple)   # (2 Dec) a 4-bit qkv (tuple) cannot take the gate's rows
    if fused_gate:   # arch.Cfg.attn_gate: the gate's rows ride along in the qkv multiply, which reads xn anyway, instead
        #         of a multiply of their own with 6 output columns (the same sums of products; 24 Nov)
        # (25 Nov) with shared key/value heads the result's rows are filled up with zero columns to a multiple of 8
        # numbers (774 -> 776), so that cuDNN's attention can read v where it is (arch._aligned)
        n = Wq.shape[0]
        fill = -(n + c.heads) % 8 if kv != c.heads and arch.SHARE_KV else 0
        Wq = torch.cat([Wq, blk.ogate.weight.to(Wq.dtype), Wq.new_zeros(fill, Wq.shape[1])])
        bq = None if bq is None else torch.cat([bq, bq.new_zeros(c.heads + fill)])
    qkv = _lin(xn, Wq, bq)
    if fused_gate:
        qkv, gate = qkv[..., :n], qkv[..., n:n + c.heads]
    elif gated:   # (2 Dec, owner: the gate 4-bit like the rest) 4-bit qkv: the gate's own 4-bit rows (loopslot5 gate4)
        assert "ogate" in W, "a 4-bit layer with the attention gate needs its 4-bit gate rows (loopslot5 gate4)"
        gate = _lin(xn, W["ogate"], None)[..., :c.heads]
    if kv == c.heads:
        q, k, v = qkv.view(b, t, 3, -1, blk.hd).transpose(1, 3).unbind(2)
    else:   # grouped-query attention (arch.Cfg.kv_heads)
        q, k, v = arch.split_gqa(qkv, w, kv, blk.hd)
    if c.qknorm:
        q, k = blk.qn(q), blk.kn(k)
    if c.rope:
        q, k = arch.rope(q, cos, sin), arch.rope(k, cos, sin)
    a = arch.attend(blk, q, k, v, mask)   # default: the same fused routine as before; local layers / sink (24 Nov)
    if gated:
        a = a * (2 * torch.sigmoid(gate)).transpose(1, 2).unsqueeze(-1)
    x = x + _lin(a.transpose(1, 2).reshape(b, t, w), W["o"], blk.o.bias)
    if c.experts:   # arch.Cfg.experts (24 Nov); 4-bit weights (1 Dec): the masked form through the 4-bit multiply
        ffn = (_experts_fast4 if FAST4 else _experts_masked4) if isinstance(W["up"], tuple) else arch.experts_ffn
        return x + ffn(blk, blk.n2(x), W["up"], blk.up.bias, W["down"], blk.down.bias)
    h = _lin(blk.n2(x), W["up"], blk.up.bias)
    if blk.gated:
        h = F.silu(h[..., : h.shape[-1] // 2]) * h[..., h.shape[-1] // 2:]
    else:
        h = F.relu(h).square() if c.relu2 else F.gelu(h)
    return x + _lin(h, W["down"], blk.down.bias)


def split_codes(m, w, hi=4, lo=3):
    """The owner's split slot. m: shared master, w = m + D_p: this pass's master (same shape). Returns the integer code
    of every weight for this pass (signed, `hi + lo` bits), the row step, and the rounded weight (code x step).
    The shared part H (signed hi bits) is the coarse cell nearest m; the pass's part L (lo bits, 0..2^lo - 1) is the
    position inside that cell nearest w, so all passes of a weight share H. Code = H * 2^lo + L."""
    n = 2 ** lo
    top = 2 ** (hi - 1) * n - (n - 1) / 2   # the cell centres reach +-top steps, so the row's largest |m| is covered
    s = m.detach().abs().amax(1, keepdim=True).clamp_min(1e-12) / top
    H = torch.clamp(torch.round((m.detach() - (n - 1) / 2 * s) / (n * s)), -2 ** (hi - 1), 2 ** (hi - 1) - 1)
    L = torch.clamp(torch.round((w.detach() - H * n * s) / s), 0, n - 1)
    code = H * n + L
    return code, s, code * s


def split_weight(m, d, hi=4, lo=3):
    w = m + d
    q = split_codes(m, w, hi, lo)[2]
    return w + (q - w).detach()   # straight-through: the forward pass uses the rounded weight


def forward_codes(m, w, s, shared=4, own=3):
    """The owner's wild split: code = own * 2^shared + H, own = this pass's signed `own`-bit front part, H = the
    shared unsigned `shared`-bit back part (the fine position, taken from the shared master m). s: the row step."""
    n = 2 ** shared
    H = torch.remainder(torch.round(m.detach() / s), n)   # round first, then take the back bits (no wrap-around slip)
    own_part = torch.clamp(torch.round((w.detach() / s - H) / n), -2 ** (own - 1), 2 ** (own - 1) - 1)
    code = own_part * n + H
    return code, code * s


def round_rows(w, levels):
    """Straight-through rounding to `levels` evenly spaced values per row, symmetric, spanning the row's largest value
    (levels at (k + 0.5) * step, k = -levels/2 .. levels/2 - 1)."""
    half = levels // 2
    step = w.detach().abs().amax(1, keepdim=True).clamp_min(1e-12) / half
    q = (torch.clamp(torch.floor(w / step), -half, half - 1) + 0.5) * step
    return w + (q - w).detach()


FP4 = (-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6)              # 4-bit float (sign, 2 power, 1 detail)
FP4_NO_ZERO = (-6, -4, -3, -2, -1.5, -1, -0.5, -0.25, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6)
FACTORS = (0.5, 0.75, 1, 1.5, 2, 3, 4, 6)                                       # 3-bit float, no sign
FACTORS_SIGNED = (-4, -2, -1, -0.5, 0.5, 1, 2, 4)                               # 3-bit float with a sign bit


def nearest(x, values):
    """Straight-through rounding of every number in x to the nearest of `values` (sorted)."""
    v = torch.tensor(values, dtype=x.dtype, device=x.device)
    q = v[torch.bucketize(x.detach(), (v[1:] + v[:-1]) / 2)]
    return x + (q - x).detach()


def likeness(mats):
    """Average cosine similarity over every pair of the given matrices."""
    flat = [m.detach().float().flatten() for m in mats]
    cos = [F.cosine_similarity(a, b, dim=0) for i, a in enumerate(flat) for b in flat[i + 1:]]
    return float(torch.stack(cos).mean())


class Model(base.Model):
    def __init__(self, c, mode="own", like=None, stored=2, passes=4, hi=4, lo=3, order="append", fixed=False, **args):
        super().__init__(c, **args)
        assert mode in ("own", "loop", "pulled", "split", "shift", "mult") and c.layers == stored * passes + 2 and (not c.engram or mode == "pulled")   # Engram: loopslot5's slot mode only
        self.fixed = fixed
        self.shared_values = FP4_NO_ZERO if fixed else FP4
        self.factor_values = FACTORS_SIGNED if fixed else FACTORS
        assert not (c.skips or c.gate or c.hourglass or c.sample_grad or c.fp8)
        assert mode != "pulled" or (like is not None and 0 < like < 1)
        assert mode not in ("split", "shift") or hi + passes * lo <= 16   # one 16-bit slot per stored weight
        assert order in ("append", "forward")
        self.mode, self.like, self.stored, self.passes = mode, like, stored, passes
        self.hi, self.lo, self.order = hi, lo, order
        self.slot = {1 + p * stored + g: (g, p) for p in range(passes) for g in range(stored)}   # layer -> (stored, pass)
        if mode == "own":
            return
        self.loop_m = nn.ParameterDict()
        self.loop_d = nn.ParameterDict()
        for g in range(stored):
            for n in NAMES:   # the shared part starts as the first pass's own starting values
                self.loop_m[f"{g}_{n}"] = nn.Parameter(getattr(self.blocks[1 + g], n).weight.detach().clone())
                if mode == "mult":   # one factor per weight and pass, starting at x1
                    if not hasattr(self, "loop_f"):
                        self.loop_f = nn.ParameterDict()
                    for p in range(passes):
                        self.loop_f[f"{g}_{n}_{p}"] = nn.Parameter(torch.ones_like(self.loop_m[f"{g}_{n}"]))
                if mode in ("pulled", "split", "shift"):
                    for p in range(passes):   # differences start at zero: the run begins as a plain loop
                        self.loop_d[f"{g}_{n}_{p}"] = nn.Parameter(torch.zeros_like(self.loop_m[f"{g}_{n}"]))
        for i in self.slot:   # the middle layers keep norms and biases, not matrices
            for n in NAMES:
                del getattr(self.blocks[i], n).weight

    def forward_step(self, g, n):
        """Row step of the forward split: the 7-bit range covers every pass's master."""
        m = self.loop_m[f"{g}_{n}"].detach()
        top = torch.stack([(m + self.loop_d[f"{g}_{n}_{p}"].detach()).abs().amax(1) for p in range(self.passes)]).amax(0)
        return (top / (2 ** (self.hi + self.lo - 1) - 1)).clamp_min(1e-12)[:, None]   # largest |w| = 63 steps: inside -64..63

    def weight(self, g, n, p):
        m = self.loop_m[f"{g}_{n}"]
        if self.mode == "mult":   # 4-bit float shared weight x this pass's 3-bit float factor x row scale
            s = (m.detach().abs().amax(1, keepdim=True) / 6).clamp_min(1e-12)
            return nearest(m / s, self.shared_values) * nearest(self.loop_f[f"{g}_{n}_{p}"], self.factor_values) * s
        if self.mode == "split" and self.order == "append":
            return split_weight(m, self.loop_d[f"{g}_{n}_{p}"], self.hi, self.lo)
        if self.mode == "split":   # forward: own bits in front
            w = m + self.loop_d[f"{g}_{n}_{p}"]
            q = forward_codes(m, w, self.forward_step(g, n), self.hi, self.lo)[1]
            return w + (q - w).detach()
        if self.mode == "shift":   # 4-bit shared value + this pass's 3-bit shift in its own step
            d = self.loop_d[f"{g}_{n}_{p}"]
            w = m + d
            q = round_rows(m, 2 ** self.hi) + round_rows(d, 2 ** self.lo)
            return w + (q - w).detach()
        return m + self.loop_d[f"{g}_{n}_{p}"] if self.mode == "pulled" else m

    def pass_weights(self, g, n):
        if self.mode == "own":
            return [getattr(self.blocks[i], n).weight for i, (gg, _) in sorted(self.slot.items()) if gg == g]
        return [self.weight(g, n, p) for p in range(self.passes)]

    def features(self, idx, patch=1):
        assert patch == 1
        b, t = idx.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            for i, blk in enumerate(self.blocks):
                if self.mode == "own" or i not in self.slot:
                    x = blk(x, cos, sin)
                else:
                    g, p = self.slot[i]
                    x = run_block(blk, self.c, x, cos, sin, {n: self.weight(g, n, p) for n in NAMES})
            return self.norm(x).to(torch.bfloat16)

    @torch.no_grad()
    def hold_alike(self):
        """Keep M the average of the passes, then shrink the differences if the passes are less than `like` alike."""
        r = self.like
        for g in range(self.stored):
            for n in NAMES:
                m = self.loop_m[f"{g}_{n}"]
                ds = [self.loop_d[f"{g}_{n}_{p}"] for p in range(self.passes)]
                mean = sum(d.data for d in ds) / self.passes
                m.data += mean
                for d in ds:
                    d.data -= mean
                es = m.data.float().pow(2).sum()
                ed = sum(d.data.float().pow(2).sum() for d in ds) / self.passes
                cap = es * (1 - r) / (r + 1 / 3)
                if ed > cap:
                    scale = (cap / ed).sqrt().to(m.dtype)
                    for d in ds:
                        d.data *= scale

    @torch.no_grad()
    def hold_in_cell(self):
        """Split slot: keep every pass's master inside the coarse cell it shares with the other passes, so its own
        3 bits stay in use (otherwise straight-through training lets it drift out of reach, where it no longer moves
        the rounded weight)."""
        n = 2 ** self.lo
        for g in range(self.stored):
            for name in NAMES:
                m = self.loop_m[f"{g}_{name}"].data
                code, s, _ = split_codes(m, m, self.hi, self.lo)
                base = torch.div(code, n, rounding_mode="floor") * n * s   # start of the shared cell
                for p in range(self.passes):
                    d = self.loop_d[f"{g}_{name}_{p}"].data
                    d.copy_(torch.minimum(torch.maximum(m + d, base - 0.49 * s), base + (n - 0.51) * s) - m)   # just inside the edges

    def make_optimizers(self, kind, lr):
        """The lab's optimisers, except that the multiply factors go to AdamW with no weight decay."""
        if self.mode != "mult":
            return base.optimizers(self, kind, lr)
        facs = list(self.loop_f.values())
        keep = {id(p) for p in facs}
        # the same groups as base.optimizers (which would give the factors Muon and weight decay), plus the factors
        tables = self.table_params()
        embed, matrices, table, flat = [], [], [], []
        for n, p in self.named_parameters():
            if id(p) in keep:
                continue
            if n in tables:
                table.append(p)
            elif n in ("tokens.weight", "out.weight", "places.weight"):
                embed.append(p)
            elif p.dim() == 2 and not n.startswith(("norm", "out")):
                matrices.append(p)
            else:
                flat.append(p)
        groups = [{"params": embed, "weight_decay": 0.1}, {"params": flat, "weight_decay": 0.0}, {"params": facs, "weight_decay": 0.0}]
        if table:
            groups.append({"params": table, "weight_decay": 0.0, "lr": 5 * lr})
        opts = []
        if kind == "muon":
            opts.append(torch.optim.Muon(matrices, lr=lr, weight_decay=0.1, adjust_lr_fn="match_rms_adamw"))
        else:
            groups.append({"params": matrices, "weight_decay": 0.1})
        fused = next(self.parameters()).is_cuda
        opts.append(torch.optim.AdamW([{"lr": lr, **g} for g in groups if g["params"]], lr=lr, betas=(0.9, 0.95), fused=fused))
        assert sum(len(g["params"]) for o in opts for g in o.param_groups) == sum(1 for _ in self.parameters()), "a parameter has no optimiser"
        for o in opts:
            for g in o.param_groups:
                g["base_lr"] = g["lr"]
        return opts

    @torch.no_grad()
    def hold_factors(self):
        lo, hi = min(self.factor_values), max(self.factor_values)
        for f in self.loop_f.values():
            f.data.clamp_(lo - 0.1 * abs(lo), hi * 1.1)

    def before_step(self, idx, step, share):
        if self.mode == "pulled":
            self.hold_alike()
        elif self.mode == "mult":
            self.hold_factors()
        elif self.mode == "split" and self.order == "append":
            self.hold_in_cell()

    def probe(self):
        per, size = [], []
        for g in range(self.stored):
            for n in NAMES:
                mats = self.pass_weights(g, n)
                per.append(likeness(mats))
                size.append(mats[0].numel())
        out = {"likeness": round(sum(a * s for a, s in zip(per, size)) / sum(size), 4), "likeness_min": round(min(per), 4)}
        if self.mode in ("split", "shift", "mult"):   # how much the passes really use their own bits
            same = clamped = total = 0
            with torch.no_grad():
                for g in range(self.stored):
                    for n in NAMES:
                        q = torch.stack([self.weight(g, n, p).detach() for p in range(self.passes)])   # the rounded weights
                        same += int((q == q[0]).all(0).sum())
                        total += q[0].numel()
                        if self.mode == "split" and self.order == "append":
                            m = self.loop_m[f"{g}_{n}"].detach()
                            for p in range(self.passes):
                                w = m + self.loop_d[f"{g}_{n}_{p}"].detach()
                                code, s, _ = split_codes(m, w, self.hi, self.lo)
                                target = (w - torch.div(code, 2 ** self.lo, rounding_mode="floor") * 2 ** self.lo * s) / s
                                clamped += int(((target < -0.5) | (target > 2 ** self.lo - 0.5)).sum())
            out["passes_identical_share"] = round(same / total, 4)          # weights whose 4 passes got the same value
        if self.mode == "mult":
            zero = neg = total = 0
            with torch.no_grad():
                for g in range(self.stored):
                    for n in NAMES:
                        m = self.loop_m[f"{g}_{n}"].detach()
                        s = (m.abs().amax(1, keepdim=True) / 6).clamp_min(1e-12)
                        zero += int((nearest(m / s, self.shared_values) == 0).sum())
                        for p in range(self.passes):
                            neg += int((nearest(self.loop_f[f"{g}_{n}_{p}"].detach(), self.factor_values) < 0).sum())
                        total += m.numel()
            out["shared_zero_share"] = round(zero / total, 4)              # weights switched off in every pass
            out["negative_factor_share"] = round(neg / (total * self.passes), 4)
            if self.mode == "split" and self.order == "append":
                out["own_bits_clamped_share"] = round(clamped / (total * self.passes), 4)   # pass wanted to leave the shared cell
        return out


if __name__ == "__main__":   # CPU checks
    torch.manual_seed(0)
    kw = dict(vocab=512, rope=True, qknorm=True, swiglu=True, layers=10, modern=False)
    x = torch.randint(0, 512, (4, 65))

    # 1. run_block with a layer's own matrices gives exactly arch.Block's output
    m = base.make(Model, "1m", device="cpu", mode="own", **kw).eval()
    blk = m.blocks[3]
    h = torch.randn(2, 16, 128)
    cos, sin = m.cos[:16], m.sin[:16]
    assert torch.allclose(blk(h, cos, sin), run_block(blk, m.c, h, cos, sin, {n: getattr(blk, n).weight for n in NAMES}), atol=1e-6)

    # 2. "pulled" with all differences zero equals "loop" with the same shared part, and a plain loop is 100% alike
    torch.manual_seed(1)
    loop = base.make(Model, "1m", device="cpu", mode="loop", **kw).eval()
    torch.manual_seed(1)
    pull = base.make(Model, "1m", device="cpu", mode="pulled", like=0.9, **kw).eval()
    pull.load_state_dict(loop.state_dict(), strict=False)
    assert torch.equal(loop.features(x[:, :-1]), pull.features(x[:, :-1]))
    assert abs(loop.probe()["likeness"] - 1.0) < 1e-5
    n_own = sum(p.numel() for p in m.parameters())
    n_loop = sum(p.numel() for p in loop.parameters())
    assert n_loop < n_own   # the middle layers really share their matrices

    # 3. holding alike: after random differences, every stored matrix is at least `like` alike (to 0.5%)
    for r in (0.8, 0.9, 0.95):
        torch.manual_seed(2)
        pm = base.make(Model, "1m", device="cpu", mode="pulled", like=r, **kw)
        with torch.no_grad():
            for d in pm.loop_d.values():
                d.normal_(0, 0.05)
        pm.hold_alike()
        got = [likeness(pm.pass_weights(g, n)) for g in range(2) for n in NAMES]
        assert min(got) > r - 0.005, (r, got)
        for g in range(2):   # M is the true average again
            for n in NAMES:
                assert sum(pm.loop_d[f"{g}_{n}_{p}"] for p in range(4)).abs().max() < 1e-5
        print(f"like={r}: measured {min(got):.4f}-{max(got):.4f}")

    # 3b. the owner's split slot: every pass's code shares its top 4 bits; read as an 8-bit number with a 0 appended it
    # gives the same value (nothing random added); with no differences all passes are identical
    torch.manual_seed(4)
    mm = torch.randn(64, 32) * 0.02
    for spread in (0.0, 0.002, 0.01):
        codes = []
        for p in range(4):
            code, s, q = split_codes(mm, mm + torch.randn_like(mm) * spread)
            assert code.min() >= -64 and code.max() <= 63 and torch.equal(code, code.round())
            as8 = (code * 2).to(torch.int8)                       # the 7-bit number with a 0 appended
            assert torch.allclose(as8.float() * (s / 2), q)        # same value as the 7-bit code times the step
            codes.append(code)
        c = torch.stack(codes)
        top = torch.div(c, 8, rounding_mode="floor")
        assert (top == top[0]).all()                              # the shared 4 bits really are shared
        if spread == 0.0:
            assert (c == c[0]).all()
        err = float(((codes[0] * s - mm).abs() / s).max())
        print(f"split slot, pass spread {spread}: max rounding error of pass 1 = {err:.2f} steps, "
              f"passes identical for {float((c == c[0]).all(0).float().mean()):.3f} of weights")
    torch.manual_seed(1)
    sp = base.make(Model, "1m", device="cpu", mode="split", **kw).eval()
    assert abs(sp.probe()["likeness"] - 1.0) < 1e-5 and sp.probe()["passes_identical_share"] == 1.0

    # 3c. the wild split (own bits in front): codes are [own 3 bits | shared 4 bits]; the back 4 bits are the same for
    # every pass, the front bits may differ (sign included); with no differences it rounds the shared master to 7 bits
    for spread in (0.0, 0.05):
        ws = [mm + torch.randn_like(mm) * spread for _ in range(4)]
        s = (torch.stack([w.abs().amax(1) for w in ws]).amax(0) / 63)[:, None]
        cs = [forward_codes(mm, w, s)[0] for w in ws]
        c = torch.stack(cs)
        assert c.min() >= -64 and c.max() <= 63
        assert (torch.remainder(c, 16) == torch.remainder(c[0], 16)).all()   # shared back 4 bits
        if spread == 0.0:
            assert (c == c[0]).all() and float(((c[0] * s - mm).abs() / s).max()) <= 0.5 + 1e-4
        else:
            front = torch.div(c, 16, rounding_mode="floor")
            print(f"wild split, pass spread {spread}: front bits differ between passes for {float((front != front[0]).any(0).float().mean()):.3f} of weights")
    for mode, order in (("split", "forward"), ("shift", "append")):
        torch.manual_seed(1)
        ws_ = base.make(Model, "1m", device="cpu", mode=mode, order=order, **kw).eval()
        pr = ws_.probe()
        assert abs(pr["likeness"] - 1.0) < 1e-5 and pr["passes_identical_share"] == 1.0, (mode, order, pr)

    # 4. it trains: a few steps with the lab's optimisers lower the loss in every mode, and the gradient reaches every part
    for mode, like, order in (("own", None, "append"), ("loop", None, "append"), ("pulled", 0.9, "append"),
                              ("split", None, "append"), ("split", None, "forward"), ("shift", None, "append")):
        torch.manual_seed(3)
        mm = base.make(Model, "1m", device="cpu", mode=mode, like=like, order=order, **kw)
        opts = base.optimizers(mm, "muon", 8e-3)
        first = None
        for step in range(6):
            mm.before_step(x, step, step / 6)
            loss, _ = mm.loss(x[:, :-1], x[:, 1:])
            loss.backward()
            if step == 0:
                dead = [n for n, p in mm.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
                dead = [n for n in dead if not n.startswith("loop_d")]   # differences start at 0, so their first gradient is real but checked below
                assert not dead, dead
                if mode == "pulled":
                    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in mm.loop_d.values())
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            first = first or loss.item()
        assert loss.item() < first, (mode, first, loss.item())
        print(f"{mode:6s} like={like}: loss {first:.3f} -> {loss.item():.3f}, probe {mm.probe()}, "
              f"{sum(p.numel() for p in mm.parameters()) / 1e6:.3f}M parameters")
    print("loopslot OK")
