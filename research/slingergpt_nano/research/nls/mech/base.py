"""The model interface every NLS mechanism implements (research/nls/invent/shortlist.md).

A mechanism is a file research/nls/mech/<name>.py with a class `Model(base.Model)`. The harness
(research/nls/nls_lab.py) only ever calls:

    model.loss(idx, y)              -> (mean loss to train on, per-position loss (b, t) float or None)
                                       (call self.feats(idx), not self.features(idx): it is compiled in training,
                                       and in scoring if the Model sets compile_scoring)
    model.aux_loss(idx, y, per)     -> extra training loss (tensor) or 0.0
    model.token_logprobs(idx, mask) -> (n, vocab) float log-probabilities at the n positions where mask (b, t) is True
    model.next_logprobs(idx, nxt)   -> (b, t) float log-probability of piece nxt[b, t] after position t; the facts quiz
                                       takes this one from a Model that scores compiled (model.scores_compiled())
    model.before_step(idx, step, share)   once per training batch, before the forward pass (no grad); e.g. memory writes
    model.compile_ahead(idx, y)     once, before the clock starts: build compiled programs needed later in the run
    model.probe()                   -> dict of numbers logged at each progress mark (optional)
    model.table_params()            -> parameter names trained as lookup tables (Adam, 5x rate, no weight decay)
    model.make_optimizers(kind, lr) -> OPTIONAL: a list of torch optimisers replacing base.optimizers (for mechanisms
                                       that change the update rule); every group needs "base_lr" (the harness scales
                                       group["lr"] = group["base_lr"] * schedule each step) and every parameter a group

The base class is the plain model (the recipe or normal practice, by cfg): arch.GPT unchanged. Everything here
must work on the CPU too, so mechanisms can be checked without the GPU. Run CPU checks with the GPU hidden:
    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/<name>.py
(autocast("cuda") is then disabled, so math runs in float32; arch.features still returns bfloat16, which is why
scores go through self.head(h), which casts on the CPU).
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

RESEARCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RESEARCH))
import arch  # noqa: E402
from fused_ce import fused_linear_ce  # noqa: E402


class Model(arch.GPT):
    compile_ok = True   # False if torch.compile cannot handle the mechanism's features()
    # True: whenever training runs the compiled features(), head_loss() is compiled too (24 Nov), so the output layer,
    # head() and the loss go over the (positions x vocabulary) score table in about 2 fused passes each way, not 10.
    compile_head = False
    # True: once the harness has compiled features() for training, scoring (eval mode) runs compiled as well (25 Nov),
    # as programs of its own (score_features, score_loss). Uncompiled, a scoring pass launches every small step of the
    # 26 layers one by one, and FlexAttention (local layers, sink) falls back to a full (pieces x pieces) score table.
    # For a mechanism that scores by head(features()) only: one with its own token_logprobs() must leave this off.
    compile_scoring = False
    out_cap = None   # a mechanism may cap its output scores at +-out_cap (cap x tanh(score / cap)) in head(); the
    #                  sliced loss below does not go through head(), so it applies the same cap itself

    def __init__(self, c, **args):
        super().__init__(c)
        self.args = args
        self.compiled_features = None   # the harness may set a torch.compile'd features() for training
        self._compiled_head_loss = self._compiled_scoring = None

    def feats(self, idx):
        """features(), compiled while training when the harness compiled it, and while scoring if scores_compiled().
        Use this in loss()."""
        if self.training and self.compiled_features is not None:
            return self.compiled_features(idx)
        if self.scores_compiled():   # contiguous: a caller's slice (other strides) would get a version of its own
            return self._scoring()[0](idx.contiguous())
        return self.features(idx)

    def scores_compiled(self):
        """True while scoring (eval mode) goes through the compiled programs."""
        return self.compile_scoring and not self.training and self.compiled_features is not None

    def _scoring(self):
        """The compiled (score_features, score_loss). dynamic=False: a program per shape of text, never one "for any
        shape", so the count of versions is exact: one per shape. Each takes most of a minute to build the first time,
        so callers keep the shapes few: held-out scoring and evals.py take batches of full windows, the facts quiz
        one fixed shape (facts.FactSource._scores_fixed)."""
        if self._compiled_scoring is None:
            assert type(self).token_logprobs is Model.token_logprobs, "compile_scoring: scoring must be head(features())"
            self._compiled_scoring = [torch.compile(f, dynamic=False) for f in (self.score_features, self.score_loss)]
        return self._compiled_scoring

    def score_features(self, idx):
        """features() under a name of its own: torch.compile keeps its versions per function (8 at most by default),
        so scoring's versions do not count against training's."""
        return self.features(idx)

    def score_loss(self, h, y):
        """head_loss() under a name of its own, as score_features()."""
        return self.head_loss(h, y)

    def head(self, h):
        """Output scores for hidden states h (..., width). On the CPU there is no autocast, so h goes in as float."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.out(h if h.is_cuda else h.float())

    # ---- training ----
    def loss(self, idx, y):
        h = self.feats(idx)
        if self.c.vocab > 8192 and h.is_cuda:   # GPT-2's 50k pieces: the sliced loss, no (positions x vocab) table
            return fused_linear_ce(h.flatten(0, 1), self.out.weight, y.flatten(), self.out.bias, self.out_cap), None
        if self.compile_head and self.training and self.compiled_features is not None:
            if self._compiled_head_loss is None:
                self._compiled_head_loss = torch.compile(self.head_loss)
            per = self._compiled_head_loss(h, y)
        else:
            per = self._head_loss(h, y)
        return per.mean(), per

    def _head_loss(self, h, y):
        """head_loss(), compiled while scoring if scores_compiled()."""
        if self.scores_compiled():
            return self._scoring()[1](h, y.contiguous())   # (contiguous: as in feats)
        return self.head_loss(h, y)

    def head_loss(self, h, y):
        """The loss at every position (b, t) from the hidden states: output scores (head) and cross-entropy."""
        return F.cross_entropy(self.head(h).float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)

    def aux_loss(self, idx, y, per):
        return 0.0

    def before_step(self, idx, step, share):
        pass

    def compile_ahead(self, idx, y):
        """Called once before a run's clock starts, right after a before_step(), with one chunk of a batch. A Model
        whose compiled program changes during the run (loops switching on) builds the later programs here. It must
        leave every weight, buffer and gradient as it found them."""

    def probe(self):
        return {}

    def table_params(self):
        return {n for n, _ in self.named_parameters() if n.endswith("table.weight")}

    # ---- scoring ----
    def next_logprobs(self, idx, nxt):
        """(b, t): the log-probability of piece nxt[b, t] right after position t = minus the loss there (also for a
        vocabulary whose loss() gives the mean only); what token_logprobs() gives, with nxt picked out."""
        return -self._head_loss(self.feats(idx), nxt)

    def token_logprobs(self, idx, mask):
        h = self.features(idx)[mask]
        out = []
        for at in range(0, len(h), 2048):   # a 50k vocabulary for every position at once would not fit
            out.append(F.log_softmax(self.head(h[at:at + 2048]).float(), -1))
        return torch.cat(out) if out else h.new_zeros(0, self.c.vocab, dtype=torch.float32)


def own_gradients(model, owned):
    """For CUDA graphs (the harness's cuda_graphs switch), after every backward pass of an update but the last: each
    gradient that is new since the last call is copied out of the graph's memory, which the next pass through the
    graph writes over. owned: the ids of the parameters already done in this update (a set, filled here). Every
    parameter is looked at every time, so one that gets its first gradient in a later chunk is covered too."""
    for p in model.parameters():
        if p.grad is not None and id(p) not in owned:
            p.grad = p.grad.clone()
            owned.add(id(p))


def make(cls, size, device="cuda", **kw):
    """Like arch.build, for any Model class: size preset + overrides, the same feed-forward sizing rules."""
    known = set(arch.Cfg.__dataclass_fields__)
    args = {k: v for k, v in kw.items() if k not in known}
    c = arch.Cfg(**{**arch.CONFIGS[size], **{k: v for k, v in kw.items() if k in known}})
    if not c.swiglu or c.relu2:
        c.ffn = 4 * c.width
    c.ffn = int(c.ffn * c.ffn_scale)
    model = cls(c, **args).to(device)
    if c.fp8:   # 26 Nov (owner, the pico-style 50M): the block layers' multiplies in 8-bit, exactly as arch.build does
        #         for SlingerGPT pico; weights stay 32-bit; the piece table, output layer and Engram stay in 16-bit
        from torchao.float8 import convert_to_float8_training
        convert_to_float8_training(model, module_filter_fn=lambda m, name: name.startswith("blocks.") and isinstance(m, nn.Linear))
    return model


def optimizers(model, kind, lr, weight_decay=0.1):
    """arch.optimizers' rules, extended to any new parameters: 2-D matrices in the body (blocks, engram, mech*)
    go to Muon (or AdamW with weight decay), lookup tables to Adam at c.engram_lr (5) times the rate without weight decay,
    embeddings to AdamW with weight decay, everything else to AdamW without."""
    tables = model.table_params()
    embed, matrices, table, flat = [], [], [], []
    for n, p in model.named_parameters():
        if n in tables:
            table.append(p)
        elif n in ("tokens.weight", "out.weight", "places.weight"):
            embed.append(p)
        elif p.dim() == 2 and not n.startswith(("norm", "out")) and not n.endswith("router.weight"):   # pickers: AdamW
            matrices.append(p)
        else:
            flat.append(p)
    routers = []
    if getattr(model.c, "router_lr", 1.0) != 1.0:   # 2 Dec (task 2): the pickers at their own rate; 1.0 = unchanged
        routers = [p for n, p in model.named_parameters() if n.endswith("router.weight")]
        flat = [p for p in flat if all(p is not r for r in routers)]
    groups = [{"params": embed, "weight_decay": weight_decay}, {"params": flat, "weight_decay": 0.0}]
    if routers:
        groups.append({"params": routers, "weight_decay": 0.0, "lr": model.c.router_lr * lr})
    if table:
        groups.append({"params": table, "weight_decay": weight_decay if model.c.engram_decay else 0.0,   # 27 Nov: decay optional
                       "lr": model.c.engram_lr * lr})   # 26 Nov: was 5 * lr (default 5)
    opts = []
    if kind == "muon" and matrices:
        opts.append(torch.optim.Muon(matrices, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"))
    elif matrices:
        groups.append({"params": matrices, "weight_decay": weight_decay})
    fused = next(model.parameters()).is_cuda
    opts.append(torch.optim.AdamW([{"lr": lr, **g} for g in groups if g["params"]], lr=lr, betas=(0.9, 0.95), fused=fused))
    n_all = sum(1 for _ in model.parameters())
    assert sum(len(g["params"]) for o in opts for g in o.param_groups) == n_all, "a parameter has no optimiser"
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return opts


if __name__ == "__main__":   # CPU check: the plain model trains a few steps and scores positions
    torch.manual_seed(0)
    m = make(Model, "1m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,))
    opts = optimizers(m, "muon", 2e-3)
    x = torch.randint(0, 4096, (4, 64))
    first = None
    for _ in range(5):
        loss, per = m.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        first = first or loss.item()
    lp = m.token_logprobs(x[:, :-1], torch.ones(4, 63, dtype=torch.bool))
    assert lp.shape == (4 * 63, 4096) and torch.allclose(lp.exp().sum(-1), torch.ones(4 * 63), atol=1e-3)
    with torch.no_grad():   # next_logprobs: the same numbers, with the next piece picked out
        assert torch.allclose(m.next_logprobs(x[:, :-1], x[:, 1:]).flatten(), lp.gather(1, x[:, 1:].reshape(-1, 1)).squeeze(1), atol=1e-5)
    assert loss.item() < first, (first, loss.item())
    print(f"base OK: loss {first:.3f} -> {loss.item():.3f}, {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M parameters")
