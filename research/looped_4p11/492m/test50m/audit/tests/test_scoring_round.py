"""Scoring rounds the weights the way training does (findings [22]/[41], changed at the owner's word on 24 Nov): with
loop growing and round_on_only, model.eval() and probe() now round only the loops that are on, by training's own
routine, where they used to round all 4 (counting the copies that stand in for loops not on yet).

    python -P test_scoring_round.py           CPU, small models with run B's and run G's options
    python -P test_scoring_round.py gpu       GPU, run B's full-size model: the same check on the GPU routine, and the time

  1. at 1, 2, 3 and 4 loops on, after real updates: the weights scoring uses for the loops that are on are bit for bit
     what training's rounding routine gives for the same shadows (no refit, no clamp, as scoring must not change
     them); beside it, how many differ once training's clamp is applied too, and how many differed in the old code
  2. with all 4 loops on the score is the same as with the old code, with exact copies too (scoring keeps the marks of
     the last training step, as the old code did; verifier, 25 Nov), and a scoring call leaves everything that is
     saved with the model as it was, apart from the fixes
  3. training is unaffected: the same parameters and buffers after updates with and without scoring calls in between
  4. the probe's statistics cover the loops that are on
"""
import copy
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import replicas  # noqa: E402
from common import loopslot5 as L5  # noqa: E402

OLD = common.original("research_nls_mech_loopslot5")
STAGES = ((0.1, 1), (0.3, 2), (0.6, 3), (0.8, 4))


def used(m, on):
    """The weights the forward pass adds up for the loops that are on."""
    return torch.cat([(m.loop_m[k] + m.loop_d[f"{k}_{p}"] + getattr(m, f"fix_{k}")[p]).flatten() for k in m.loop_m for p in range(on)])


def update(model, opts, x, step, share):
    with torch.no_grad():
        model.before_step(x, step, share)
    for o in opts:
        for g in o.param_groups:
            g["lr"] = g["base_lr"] * model.group_lr_factor(g, 0.5)
    model.loss(x[:, :-1], x[:, 1:])[0].backward()
    for o in opts:
        o.step()
        o.zero_grad(set_to_none=True)


def routine(model, clamp):
    """Training's rounding routine without a refit and with the exact copies as they are marked, on a copy of the model."""
    ref = copy.deepcopy(model)
    if ref._wfast is None:
        ref._wfast = L5.FastWSnap(ref)
    ref._wfast(fit=False, clamp=clamp, mark=False)
    return ref


def stages(name, device, small):
    cfg = common.plan(name, small=small)
    model, old = common.build(cfg, device=device), common.build(cfg, model=OLD.Model, device=device)
    opts = common.optimizers(model, cfg)
    x = torch.randint(0, 4096, (4, cfg["ctx"] + 1), device=device, generator=torch.Generator(device=device).manual_seed(0))
    step = 0
    for share, on in STAGES:
        for _ in range(2):
            step += 1
            update(model, opts, x, step, share)
        assert model.loops_on == on
        plain, clamped = routine(model, False), routine(model, True)
        old.load_state_dict(model.state_dict())
        old.loops_on = on
        saved = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("fix_")}
        with torch.no_grad():
            model.eval()
            w, loss = used(model, on), float(model.loss(x[:, :-1], x[:, 1:])[0])
            model.train()
        assert all(torch.equal(v, saved[k]) for k, v in model.state_dict().items() if k in saved), "scoring changed the saved state"
        with torch.no_grad():
            old.eval()
            w_old, loss_old = used(old, on), float(old.loss(x[:, :-1], x[:, 1:])[0])
            old.train()
        same = int((w != used(plain, on)).sum())
        with_clamp = int((w.bfloat16() != used(clamped, on).bfloat16()).sum())
        before = int(((w - w_old).abs() > 1e-6).sum())
        print(f"1. run {name}, {on} loop(s) on: of {w.numel():,} weights scoring uses, different from training's routine: {same}; in "
              f"16-bit, from training's routine with its clamp: {with_clamp}; at another value in the old code's scoring: {before:,}; "
              f"score now {loss:.5f}, old code {loss_old:.5f}", flush=True)
        assert same == 0 and with_clamp <= 1e-3 * w.numel()
        if on == 4:
            print(f"2. run {name}, all 4 loops on: score {loss:.6f} against the old code's {loss_old:.6f}")
            assert abs(loss - loss_old) < 5e-4 and before <= 1e-4 * w.numel()   # (on the GPU a few exact ties differ)
        else:
            assert before > 100   # (the old way did round these differently)
    return cfg, model


def main_cpu():
    torch.set_num_threads(4)
    for name in ("B", "G"):
        cfg, model = stages(name, "cpu", True)
        # 3. training with and without scoring in between
        x = torch.randint(0, 4096, (4, cfg["ctx"] + 1), generator=torch.Generator().manual_seed(1))
        ends = []
        for scoring in (False, True):
            m = common.build(cfg, device="cpu")
            opts = common.optimizers(m, cfg)
            for step, share in enumerate((0.1, 0.3, 0.3, 0.6, 0.8), 1):
                update(m, opts, x, step, share)
                if scoring:
                    with torch.no_grad():
                        m.eval()
                        m.loss(x[:, :-1], x[:, 1:])
                        m.train()
                    m.probe()
            with torch.no_grad():
                m.before_step(x, 9, 0.8)   # (the next update's rounding rewrites what scoring wrote)
            ends.append(replicas.training_state(m, opts))
        import test_replicas_cpu
        gap = test_replicas_cpu.gap(ends[0], ends[1])
        print(f"3. run {name}: 5 updates with scoring and probe calls in between against without: largest difference {gap:.1e}")
        assert gap == 0
        # 4. the probe at 1 and at 2 loops on
        m = common.build(cfg, device="cpu")
        opts = common.optimizers(m, cfg)
        for step, share in enumerate((0.1, 0.1), 1):
            update(m, opts, x, step, share)
        one = m.probe()
        for step, share in enumerate((0.3, 0.3), 3):
            update(m, opts, x, step, share)
        two = m.probe()
        pairs = [(m.loop_m[k] + m.loop_d[f"{k}_0"] + getattr(m, f"fix_{k}")[0], m.loop_m[k] + m.loop_d[f"{k}_1"] + getattr(m, f"fix_{k}")[1]) for k in m.loop_m]
        alike = sum(float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)) * a.numel() for a, b in pairs) / sum(a.numel() for a, _ in pairs)
        err = sum(float(getattr(m, f"fix_{k}")[:2].pow(2).sum()) for k in m.loop_m) / sum(
            float((m.loop_m[k] + m.loop_d[f"{k}_{p}"]).pow(2).sum()) for k in m.loop_m for p in range(2))
        print(f"4. run {name}: probe with 1 loop on: likeness {one['likeness']}; with 2 on: likeness {two['likeness']} (the 2 loops directly: "
              f"{alike:.4f}), rounding error {two['rounding_error']} (the 2 loops directly: {err:.5f})")
        assert one["likeness"] == 1.0 and abs(two["likeness"] - alike) < 2e-4 and abs(two["rounding_error"] - err) < 2e-5
    print("scoring rounding OK")


def main_gpu():
    cfg, model = stages("B", "cuda", False)
    old = common.build(cfg, model=OLD.Model)
    old.load_state_dict(model.state_dict())
    for label, m in (("old code", old), ("new code", model)):
        for _ in range(2):
            m.eval()
            m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            m.eval()
            m.train()
        torch.cuda.synchronize()
        print(f"time of the rounding at a scoring call (4 loops on), {label}: {(time.perf_counter() - t0) * 200:.1f} ms")
    stored = all(torch.equal(getattr(model.eval(), f"w16_{k}")[p], (model.loop_m[k] + model.loop_d[f"{k}_{p}"] + getattr(model, f"fix_{k}")[p]).bfloat16())
                 for k in model.loop_m for p in range(4))
    print(f"after a scoring call w16 = m + d + fix exactly: {stored}")
    assert stored
    print("scoring rounding on the GPU OK")


if __name__ == "__main__":
    main_gpu() if sys.argv[1:] == ["gpu"] else main_cpu()
