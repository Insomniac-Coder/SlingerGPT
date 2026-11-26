"""CPU: the new before_step against the one before the fixes (audit/original), on small models with run A's, B's
and G's options, through loop growing. Findings [26] (picker balance in one batch), [29] (copies of the loops that
are off in one call), [30] (loop fade written without a wait), bug [34], and the clamp write-back [37].

  1. the same training-like updates; before each before_step the old model is given the new one's state. After it:
     every parameter and buffer is bit for bit the same, except what the owner's change of 24 Nov ([37]) concerns:
     a difference the clamp held back has exactly the old code's value; a difference it did not hold back is left
     bit for bit as it was (the old code re-rounded it); the fixes agree to that re-rounding
  2. bug [34]: with round_from > 0, growing and round_on_only, loops that are off are now copies of the last loop
     that is on during the precise phase too (they were left at their starting values)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OLD = common.original("research_nls_mech_loopslot5")
SHARES = (0.0, 0.1, 0.24, 0.25, 0.26, 0.31, 0.5, 0.52, 0.74, 0.76, 0.8, 0.89, 0.9, 0.97)


def state(m):
    out = {n: p.detach() for n, p in m.named_parameters()}
    out.update({n: b for n, b in m.named_buffers() if not n.startswith("w16_")})   # w16: new, written on the GPU only
    return out


def same(a, b):
    sa, sb = state(a), state(b)
    assert sa.keys() == sb.keys()
    return [n for n in sa if not torch.equal(sa[n], sb[n])]


def update(m, x):
    """A forward and backward pass, then every parameter moved a little against its gradient (no optimiser: this
    test is about before_step)."""
    m.zero_grad(set_to_none=True)
    loss, _ = m.loss(x[:, :-1], x[:, 1:])
    loss.backward()
    with torch.no_grad():
        for p in m.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.05)
    return float(loss)


def main():
    torch.set_num_threads(4)
    for name in ("A", "B", "G"):
        cfg = common.plan(name, small=True)
        new, old = common.build(cfg, device="cpu"), common.build(cfg, model=OLD.Model, device="cpu")
        torch.manual_seed(0)
        x = torch.randint(0, 4096, (4, cfg["ctx"] + 1))
        with torch.no_grad():
            for d in new.loop_d.values():   # some weights far outside their value list's reach, so the clamp has work
                d.mul_(1 + 3 * (torch.rand(d.shape) < 0.01))
        on, held_back, kept, rerounded = [], 0, 0, 0.0
        for step, share in enumerate(SHARES):
            old.load_state_dict(new.state_dict())
            for a, b in zip(old.blocks, new.blocks):
                if hasattr(a, "expert_load"):
                    a.expert_load.copy_(b.expert_load)
            before = {k: v.clone() for k, v in new.loop_d.items()}
            with torch.no_grad():
                new.before_step(x, step, share)
                old.before_step(x, step, share)
            sn, so = state(new), state(old)
            others = [k for k in sn if not k.startswith(("loop_d.", "fix_")) and not torch.equal(sn[k], so[k])]
            assert not others and new.loops_on == old.loops_on, (name, share, others[:5])
            for k, was in before.items():
                if int(k[-1]) >= new.loops_on:   # a loop that is off: a copy of the last loop that is on
                    assert torch.equal(new.loop_d[k], new.loop_d[k[:-1] + str(new.loops_on - 1)]), (name, share, k)
                    continue
                held = new.loop_d[k] != was
                assert torch.equal(new.loop_d[k][held], old.loop_d[k][held]), (name, share, k)   # held back: the old value
                held_back, kept = held_back + int(held.sum()), kept + int((~held).sum())
                rerounded = max(rerounded, float((old.loop_d[k] - was)[~held].abs().max()))
            fixes = max(float((sn[k] - so[k]).abs().max()) for k in sn if k.startswith("fix_"))
            assert rerounded < 1e-6 and fixes < 1e-6, (name, share, rerounded, fixes)
            on.append(new.loops_on)
            update(new, x)
        loads = sum(float(b.expert_load.sum()) for b in new.blocks if hasattr(b, "expert_load"))
        print(f"1. run {name} (small): {len(SHARES)} updates through loop growing (loops on: {on}): everything but the differences and "
              f"fixes bit for bit as the old code; {held_back:,} differences held back by the clamp = the old code's values; {kept:,} not "
              f"held back and left bit for bit (the old code moved them by up to {rerounded:.1e})" + (f"; picker loads {loads:.0f}" if loads else ""))
        assert on[0] == 1 and on[-1] == 4 and held_back > 0

    # 2. bug [34]
    cfg = common.plan("B", small=True)
    cfg["args"]["round_from"] = 0.6
    new, old = common.build(cfg, device="cpu"), common.build(cfg, model=OLD.Model, device="cpu")
    old.load_state_dict(new.state_dict())

    def off_loops_are_copies(m):
        on, st = m.loops_on, m.stored
        return all(torch.equal(m.loop_d[f"{g}_{n}_{p}"], m.loop_d[f"{g}_{n}_{on - 1}"]) for p in range(on, 4) for g in range(st)
                   for n in common.loopslot5.NAMES) and all(
            torch.equal(a, b) for p in range(on, 4) for g in range(st)
            for a, b in zip(m.blocks[1 + p * st + g].parameters(), m.blocks[1 + (on - 1) * st + g].parameters()))

    torch.manual_seed(0)
    x = torch.randint(0, 4096, (4, cfg["ctx"] + 1))
    for step, share in enumerate((0.0, 0.1, 0.3, 0.55, 0.7)):
        with torch.no_grad():
            new.before_step(x, step, share)
            old.before_step(x, step, share)
        ok_new, ok_old = off_loops_are_copies(new), off_loops_are_copies(old)
        print(f"2. round_from 0.6, at {share:.0%} ({new.loops_on} loops on, rounding {new.rounding}): loops that are off are copies: "
              f"new code {ok_new}, old code {ok_old}")
        assert ok_new and (ok_old or not new.rounding)   # the old code only copied once rounding had begun
        update(new, x), update(old, x)
    print("before_step OK")


if __name__ == "__main__":
    main()
