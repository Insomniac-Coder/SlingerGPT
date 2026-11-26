"""Hard-rows backprop (NLS idea 8, owner's request 17 Nov): send the correction back only for the passages the model
still gets most wrong.

Each training step: one quick forward pass over the whole batch without gradients, to score each window (row) by its
mean loss; then the full forward and backward pass only on the `keep` share of rows with the highest loss. At keep 0.5
a step costs about 1 + 0.5 x 3 = 2.5 forward-pass units instead of 3, so steps run about 17% faster, and the learning
goes where the mistakes are. Held-out scoring is unchanged (every row, plain mean).

args: keep = 0.5 (share of rows trained on), pick = "hard" (highest loss) | "random" (the control: a random share at
the same cost, which tells hardness apart from simply training on smaller batches), fade = true (owner's variant:
the trick is used on a share 1 - progress of the steps, so it wears off as the error falls; the end is plain training).

Prior evidence is weak: selective backprop and online batch selection sped up early training in published work but
mostly lost against a baseline with a fully decayed learning rate (No Train No Gain, arXiv 2307.06440). The equal-time
test with the rate decayed to zero is exactly that comparison.

CPU checks: CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/hard_rows.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402


class Model(base.Model):
    def __init__(self, c, keep=0.5, pick="hard", fade=False, **args):
        super().__init__(c, **args)
        assert 0 < keep <= 1 and pick in ("hard", "random"), (keep, pick)
        self.keep, self.pick, self.fade = keep, pick, fade
        self.last_rows, self.share = None, 0.0
        self.gen = torch.Generator().manual_seed(77)

    def before_step(self, idx, step, share):
        super().before_step(idx, step, share)
        self.share = share

    def loss(self, idx, y):
        # fade (owner's idea, 17 Nov): the hard-half step is used with chance 1 - share, a plain full step otherwise,
        # so the trick wears off as the error falls over the run and the last steps are ordinary training. Mixing whole
        # plain steps (not keeping a slowly growing share) keeps every step at or below plain cost: scoring the batch
        # first only pays while about two thirds of the rows or fewer are trained on.
        plain = self.fade and torch.rand((), generator=self.gen).item() < self.share
        if not self.training or self.keep >= 1 or plain:
            self.last_rows = None
            return super().loss(idx, y)
        b = idx.shape[0]
        k = max(1, int(round(self.keep * b)))
        if self.pick == "hard":
            with torch.no_grad():
                _, per = super().loss(idx, y)
                assert per is not None, "hard_rows needs per-position losses (a vocabulary of 8,192 or less)"
                rows = per.mean(1).topk(k).indices
        else:
            rows = torch.randperm(b, device=idx.device)[:k]
        self.last_rows = rows
        return super().loss(idx[rows], y[rows])


if __name__ == "__main__":
    torch.manual_seed(0)
    ok = True

    def check(name, cond, info=""):
        global ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f": {info}" if info else ""))

    kw = dict(vocab=4096, rope=True, qknorm=True, swiglu=True, engram=(1,))
    m = base.make(Model, "1m", device="cpu", keep=0.5, **kw)
    b0 = base.make(base.Model, "1m", device="cpu", **kw)
    b0.load_state_dict(m.state_dict())
    x = torch.randint(0, 4096, (8, 65))
    # 1. scoring (eval) is the plain model
    m.eval(), b0.eval()
    check("eval loss equals the plain model", m.loss(x[:, :-1], x[:, 1:])[0].item() == b0.loss(x[:, :-1], x[:, 1:])[0].item())
    # 2. training picks the rows with the highest mean loss, and only they send gradient
    m.train(), b0.train()
    with torch.no_grad():
        per = b0.loss(x[:, :-1], x[:, 1:])[1].mean(1)
    loss, _ = m.loss(x[:, :-1], x[:, 1:])
    check("picks the hardest half", set(m.last_rows.tolist()) == set(per.topk(4).indices.tolist()), str(sorted(m.last_rows.tolist())))
    want = b0.loss(x[m.last_rows, :-1], x[m.last_rows, 1:])[0]
    check("loss equals the plain loss on the chosen rows", abs(loss.item() - want.item()) < 1e-6)
    loss.backward()
    want.backward()   # the plain model's gradient from the chosen rows alone must be the whole gradient
    worst = max((p.grad - q.grad).abs().max().item() for p, q in zip(m.parameters(), b0.parameters()) if p.grad is not None)
    check("gradient equals a plain step on the chosen rows only", worst < 1e-5, f"max difference {worst:.1e}")
    # 3. random control picks k rows
    r = base.make(Model, "1m", device="cpu", keep=0.5, pick="random", **kw)
    r.train()
    r.loss(x[:, :-1], x[:, 1:])
    check("random control trains on half the rows", len(r.last_rows) == 4 and len(set(r.last_rows.tolist())) == 4)
    # 3b. fade: hard-half steps at the start, plain steps at the end, about half each in the middle
    f = base.make(Model, "1m", device="cpu", keep=0.5, fade=True, **kw)
    f.train()
    used = {}
    for share in (0.0, 0.5, 0.999):
        n = 0
        for _ in range(200):
            f.before_step(x[:, :-1], 0, share)
            f.loss(x[:2, :-1], x[:2, 1:])
            n += f.last_rows is not None
        used[share] = n / 200
    check("fade: hard steps 100% at the start, about half midway, none at the end",
          used[0.0] == 1.0 and 0.35 < used[0.5] < 0.65 and used[0.999] < 0.02, str(used))
    # 4. a few steps lower the (full-batch) held-out loss
    opts = base.optimizers(m, "muon", 2e-3)
    m.eval()
    first = m.loss(x[:, :-1], x[:, 1:])[0].item()
    m.train()
    for _ in range(6):
        l, _ = m.loss(x[:, :-1], x[:, 1:])
        l.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
    m.eval()
    after = m.loss(x[:, :-1], x[:, 1:])[0].item()
    check("training lowers the full-batch loss", after < first, f"{first:.3f} -> {after:.3f}")
    print("ALL PASS" if ok else "SOME FAILED")
