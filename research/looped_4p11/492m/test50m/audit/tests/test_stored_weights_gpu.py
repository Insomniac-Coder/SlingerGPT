"""GPU: the forward pass using the rounding step's ready-made 16-bit weights (w16) against the forward pass adding
m + d + fix itself (finding [27]). Small models with run A's and run B's options.

  1. same loss and the same gradients for every parameter, uncompiled and compiled
  2. the ready-made weights are used only in training and only while they are current: not after an optimiser step,
     not after any in-place change of a shadow weight, not after a probe, not when scoring, not when features() is
     called directly
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def run(model, x, stored):
    """One forward and backward pass; returns the loss, every gradient, and whether the pass used w16."""
    model.zero_grad(set_to_none=True)
    for blk in model.blocks:
        if hasattr(blk, "expert_load"):
            blk.expert_load.zero_()
    if not stored:
        model._stored_at = None
    seen = []
    weight = model.weight
    model.weight = lambda g, n, p: (seen.append(model._use_stored), weight(g, n, p))[1]
    try:
        loss, _ = model.loss(x[:, :-1], x[:, 1:])
    finally:
        del model.weight
    loss.backward()
    assert len(set(seen)) == 1 and seen[0] == stored, (stored, set(seen))
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def gaps(a, b):
    exact = all(torch.equal(a[1][n], b[1][n]) for n in a[1]) and torch.equal(a[0], b[0])
    worst = max(float((a[1][n] - b[1][n]).abs().max() / a[1][n].abs().max().clamp_min(1e-30)) for n in a[1])
    return exact, worst, abs(float(a[0] - b[0]))


def main():
    torch._dynamo.config.fail_on_recompile_limit_hit = True   # a compiled pass that quietly ran uncompiled would prove nothing
    for name in ("A", "B"):
        torch._dynamo.reset()
        cfg = common.plan(name, small=True)
        model = common.build(cfg)
        opts = common.optimizers(model, cfg)
        torch.manual_seed(0)
        x = torch.randint(0, 4096, (8, cfg["ctx"] + 1), device="cuda")
        with torch.no_grad():
            for d in model.loop_d.values():   # loops that differ, as after some training
                d.add_(torch.randn_like(d) * 0.01)
        with torch.no_grad():
            model.before_step(x, 1, 0.8)
        current = model._stored_at
        assert current is not None
        for compiled in (False, True):
            if compiled:
                model.compiled_features = torch.compile(model.features)
            model._stored_at = current   # (run(..., False) switches the ready-made weights off; nothing has changed since)
            with_stored = run(model, x, True)
            without = run(model, x, False)
            exact, worst, dloss = gaps(with_stored, without)
            n_grads = len(with_stored[1])
            assert n_grads == sum(1 for _ in model.parameters())
            if not compiled:
                plain = with_stored
                print(f"run {name} (small), uncompiled: loss {float(with_stored[0]):.6f}, {n_grads} gradients, with and without the "
                      f"ready-made weights bit for bit the same: {exact}")
                assert exact
            else:   # two different compiled programs round 16-bit in-between results at different places (and with
                #     experts a few pieces then pick other experts): compare their gap with each one's gap to the
                #     uncompiled pass; a wrong weight or gradient would stand out
                to_plain = [max(a, b) for a, b in zip(gaps(with_stored, plain)[1:], gaps(without, plain)[1:])]
                print(f"run {name} (small), compiled, with against without the ready-made weights: loss gap {dloss:.1e}, gradients "
                      f"(largest gap / largest value) {worst:.1e}; either against the uncompiled pass: {to_plain[1]:.1e}, {to_plain[0]:.1e}")
                assert dloss <= 3 * to_plain[1] + 1e-6 and worst <= 3 * to_plain[0] + 1e-6 and to_plain[1] < 1e-3
        # 2. when the ready-made weights are used (uncompiled: the choice is made before the compiled part)
        model.compiled_features = None
        def check(expect, what):
            model.zero_grad(set_to_none=True)
            seen = []
            weight = model.weight
            model.weight = lambda g, n, p: (seen.append(model._use_stored), weight(g, n, p))[1]
            try:
                what()
            finally:
                del model.weight
            assert seen and set(seen) == {expect}, (expect, set(seen))

        loss_of = lambda: model.loss(x[:, :-1], x[:, 1:])[0]
        with torch.no_grad():
            model.before_step(x, 2, 0.8)
        check(True, loss_of)                                         # current: used
        check(True, loss_of)                                         # a second chunk of the same update: still used
        model.eval()
        with torch.no_grad():
            check(False, loss_of)                                    # scoring: never
        model.train()
        # scoring rounded with training's own routine (since the owner's change of 24 Nov), which wrote w16 afresh:
        # they are current again, and exactly m + d + fix
        assert all(torch.equal(getattr(model, f"w16_{k}")[p], (model.loop_m[k] + model.loop_d[f"{k}_{p}"] + getattr(model, f"fix_{k}")[p]).bfloat16())
                   for k in model.loop_m for p in range(model.loops_on))
        check(True, loss_of)
        model.probe()                                                # the probe rounds by the per-matrix path, which
        check(False, loss_of)                                        # does not write w16: out of date
        with torch.no_grad():
            model.before_step(x, 3, 0.8)
        check(False, lambda: model.features(x[:, :-1]))              # called directly, not through feats(): never
        check(True, loss_of)
        loss_of().backward()
        for o in opts:
            o.step()
        check(False, loss_of)                                        # after an optimiser step: out of date
        with torch.no_grad():
            model.before_step(x, 4, 0.8)
            check(True, loss_of)
            next(iter(model.loop_d.values())).add_(1e-6)
            check(False, loss_of)                                    # one shadow weight changed in place: out of date
            model.before_step(x, 5, 0.2)                             # fewer loops on (growth): still current afterwards
        check(True, loss_of)
        print(f"run {name} (small): ready-made weights used only in training and only while current")
        del model, opts
    print("stored weights OK")


if __name__ == "__main__":
    main()
