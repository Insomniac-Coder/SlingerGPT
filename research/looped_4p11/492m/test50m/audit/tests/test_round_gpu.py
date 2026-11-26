"""GPU: the 4+11 rounding in Triton (research/slot_round.py, what training now runs) against the written-out PyTorch
rounding (loopslot5._round_group, what it ran before and still runs on the CPU), on run B's and run G's full-size
weights. Findings [21]/[38] (every number of loops stays on the fast path), [23], [24], [27].

  1. one rounding without refit, 1-4 loops on, with and without the reach clamp: the same values (apart from exact
     ties), the same shadows, loops that are off untouched; the clamp rewrites only the differences it holds back,
     the same ones as the PyTorch rounding, and leaves all others bit for bit ([37])
  2. one rounding with refit: the value lists agree to summation order, weights change value no more often than
     between two runs of the PyTorch rounding
  3. the stored 16-bit weights (w16) are bit for bit m + d + fix rounded to 16-bit
  4. exact copies (run G): the same slots chosen, used unrounded
  5. seven training-like steps: rounding error and changed values against a two-runs-of-the-old-code baseline
  6. no step makes the processor wait for the GPU; time per rounding step
"""
import copy
import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import loopslot5 as L5  # noqa: E402
import slot_round  # noqa: E402


def shake(m, gen, size=0.002):   # the same small changes an update would make, from a seeded generator
    for d in m.loop_d.values():
        d.add_(torch.randn(d.shape, device="cuda", generator=gen) * size)


def round_once(m, loops, fit, clamp, eager):
    L5.FastWSnap.ROUND_EAGER = eager
    m.loops_on = loops
    if m._wfast is None:
        m._wfast = L5.FastWSnap(m)
    wrote = m._wfast(fit=fit, clamp=clamp)
    L5.FastWSnap.ROUND_EAGER = False
    assert wrote == (not eager)


def used(m, k, p):
    return m.loop_m[k] + m.loop_d[f"{k}_{p}"] + getattr(m, f"fix_{k}")[p]


def compare(a, b, loops):
    """(weights used at a different value, largest shadow gap among the others, largest value-list gap, count)."""
    flips = total = 0
    shadow = lists = 0.0
    for k in a.loop_m:
        for p in range(loops):
            diff = (used(a, k, p) - used(b, k, p)).abs() > 1e-6
            flips += int(diff.sum())
            total += diff.numel()
            gap = (a.loop_d[f"{k}_{p}"] - b.loop_d[f"{k}_{p}"]).abs()
            shadow = max(shadow, float(gap[~diff].max()))
        lists = max(lists, float((getattr(a, f"wlev_{k}")[:loops] - getattr(b, f"wlev_{k}")[:loops]).abs().max()))
    return flips, shadow, lists, total


def rounding_error(m, loops):
    num = sum(float(getattr(m, f"fix_{k}")[:loops].double().pow(2).sum()) for k in m.loop_m)
    den = sum(float((m.loop_m[k] + m.loop_d[f"{k}_{p}"]).double().pow(2).sum()) for k in m.loop_m for p in range(loops))
    return num / den


def stored_is_the_sum(m, loops):
    return all(torch.equal(getattr(m, f"w16_{k}")[p], used(m, k, p).bfloat16()) for k in m.loop_m for p in range(loops))


def lloyd_sums_gap(m, loops):
    """The Triton Lloyd sums against the same sums made in 64-bit from PyTorch's assignment: how many weights are
    counted under another value in all, and the largest gap of a sum (relative to its size + 1)."""
    moved = worst = 0.0
    for gr in L5.FastWSnap(m).groups:
        ks, rk = gr["keys"], gr["row_key"]
        Ls = torch.stack([getattr(m, f"wlev_{k}")[:loops] for k in ks])
        n, _, S, K = Ls.shape
        M = torch.cat([m.loop_m[k].data for k in ks])
        T = torch.cat([m.loop_d[f"{k}_{p}"].data for p in range(loops) for k in ks]).view(loops, *M.shape) + M
        x = T / T.mean(0).pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
        s, code, _ = L5.FastWSnap.assign(x, Ls, rk)
        flat = (((rk.view(1, -1, 1) * loops + torch.arange(loops, device=x.device).view(loops, 1, 1)) * S + s) * K + code).flatten()
        zeros = torch.zeros(n * loops * S * K, dtype=torch.float64, device=x.device)
        tot = zeros.index_add(0, flat, x.flatten().double()).view(n, loops, S, K)
        cnt = zeros.index_add(0, flat, torch.ones_like(flat, dtype=torch.float64)).view(n, loops, S, K)
        for i, k in enumerate(ks):
            Mk = m.loop_m[k].data
            shape = slot_round.lloyd_tables(Mk.shape[0], getattr(m, f"wlev_{k}"))
            sums, counts = torch.zeros(shape, dtype=torch.int64, device="cuda"), torch.zeros(shape, dtype=torch.int32, device="cuda")
            slot_round.lloyd_sums(Mk, [m.loop_d[f"{k}_{p}"].data for p in range(loops)], getattr(m, f"wlev_{k}"), sums, counts)
            got_tot, got_cnt = sums.sum(0).double() / slot_round.FIXED, counts.sum(0).double()
            assert float(got_cnt[loops:].sum()) == 0 and float(got_cnt.sum()) == loops * Mk.numel()   # every weight counted once
            moved += float((got_cnt[:loops] - cnt[i]).abs().sum()) / 2
            worst = max(worst, float(((got_tot[:loops] - tot[i]).abs() / (tot[i].abs() + 1)).max()))
            again_s, again_c = torch.zeros_like(sums), torch.zeros_like(counts)   # whole-number sums: the same on every run
            slot_round.lloyd_sums(Mk, [m.loop_d[f"{k}_{p}"].data for p in range(loops)], getattr(m, f"wlev_{k}"), again_s, again_c)
            assert torch.equal(again_s.sum(0), sums.sum(0)) and torch.equal(again_c.sum(0), counts.sum(0))
    return moved, worst


@torch.no_grad()
def main():
    start = common.build(common.plan("B"))
    shake(start, torch.Generator(device="cuda").manual_seed(3), 0.01)   # the loops start alike: make them differ
    for d in start.loop_d.values():   # and some weights far outside their value list's reach, so the clamp has work
        d.mul_(1 + 3 * (torch.rand(d.shape, device="cuda") < 0.01))

    # 1. and 3. without refit
    for loops in (1, 2, 3, 4):
        for clamp in (True, False):
            ref, new = copy.deepcopy(start), copy.deepcopy(start)
            round_once(ref, loops, False, clamp, eager=True)
            round_once(new, loops, False, clamp, eager=False)
            flips, shadow, lists, total = compare(ref, new, loops)
            clamped = sum(int((new.loop_d[f"{k}_{p}"] != start.loop_d[f"{k}_{p}"]).sum()) for k in new.loop_m for p in range(loops))
            other_set = sum(int(((new.loop_d[f"{k}_{p}"] != start.loop_d[f"{k}_{p}"]) != (ref.loop_d[f"{k}_{p}"] != start.loop_d[f"{k}_{p}"])).sum())
                            for k in new.loop_m for p in range(loops))
            print(f"   {loops} loops, clamp {clamp}: differences rewritten {clamped:,} of {total:,}; rewritten by one rounding and not the other: {other_set}", flush=True)
            assert other_set <= 4e-6 * total   # the same ones held back by both; all the rest untouched, bit for bit
            off_same = all(torch.equal(getattr(new, f"fix_{k}")[loops:], getattr(start, f"fix_{k}")[loops:])
                           and all(torch.equal(new.loop_d[f"{k}_{p}"], start.loop_d[f"{k}_{p}"]) for p in range(loops, 4))
                           and torch.equal(getattr(new, f"wlev_{k}"), getattr(start, f"wlev_{k}")) for k in new.loop_m)
            print(f"1. {loops} loops, clamp {clamp}, no refit: {flips} of {total:,} weights at a different value, largest gap between "
                  f"the other shadows {shadow:.1e}, differences rewritten by the clamp {clamped:,} (all others bit for bit as before), off loops and value lists untouched: {off_same}, "
                  f"w16 = m + d + fix exactly: {stored_is_the_sum(new, loops)}")
            assert flips <= 2e-6 * total and shadow < 1e-6 and lists == 0 and off_same and stored_is_the_sum(new, loops)
            assert (clamped > 0) == clamp   # without the clamp the shadows are not written
            del ref, new
            gc.collect()   # (a model and its rounding helper point at each other: only the collector frees a copy)

    # 2. the Lloyd sums themselves, against sums made in 64-bit from the PyTorch assignment (counts must agree but for
    #    the exact ties of test 1), then one rounding with refit (a tie that moves between two rarely used values
    #    shifts both values a little, and with them every weight rounded to them, so "a different value" is looser here)
    for loops in (1, 2, 3, 4):
        torch.cuda.reset_peak_memory_stats()
        moved, worst = lloyd_sums_gap(start, loops)
        peak_a = torch.cuda.max_memory_allocated() / 2 ** 30
        torch.cuda.reset_peak_memory_stats()
        ref = copy.deepcopy(start)
        round_once(ref, loops, True, True, eager=True)
        peak_b = torch.cuda.max_memory_allocated() / 2 ** 30
        again, new = copy.deepcopy(start), copy.deepcopy(start)
        round_once(again, loops, True, True, eager=True)
        round_once(new, loops, True, True, eager=False)
        print(f"   peak memory: Lloyd sums check {peak_a:.1f} GB, one PyTorch rounding with refit {peak_b:.1f} GB", flush=True)
        base, new_ = compare(ref, again, loops), compare(ref, new, loops)
        print(f"2. {loops} loops, refit: Lloyd counts differ by {moved:.0f} weights in all, sums by at most {worst:.1e}; value lists "
              f"differ by {new_[2]:.1e} (two PyTorch runs: {base[2]:.1e}); weights at a different value {new_[0]:,} of {new_[3]:,} "
              f"(two PyTorch runs: {base[0]:,}); w16 exact: {stored_is_the_sum(new, loops)}")
        assert moved <= 4e-6 * new_[3] and worst < 5e-3 and new_[2] < 1e-3 and new_[0] <= 1e-3 * new_[3] and stored_is_the_sum(new, loops)
        assert float((getattr(new, "wlev_0_up") - getattr(start, "wlev_0_up")).abs().max()) > 1e-4   # the refit did move the values
        del ref, again, new   # (the copies are 0.5 GB each: under the memory cap they must not pile up)
        gc.collect()

    # 4. exact copies (run G's options on the same weights)
    g_start = common.build(common.plan("G"))
    g_start.load_state_dict(start.state_dict(), strict=False)
    for loops in (2, 4):
        ref, new = copy.deepcopy(g_start), copy.deepcopy(g_start)
        round_once(ref, loops, False, True, eager=True)
        round_once(new, loops, False, True, eager=False)
        flips, shadow, lists, total = compare(ref, new, loops)
        n_exc = sum(int(getattr(new, f"exc_{k}").sum()) for k in new.loop_m)
        slots = sum(getattr(new, f"exc_{k}").numel() for k in new.loop_m)
        differ = sum(int((getattr(new, f"exc_{k}") != getattr(ref, f"exc_{k}")).sum()) for k in new.loop_m)
        unrounded = all(float(getattr(new, f"fix_{k}")[p][getattr(new, f"exc_{k}")].abs().max()) == 0
                        and torch.equal(new.loop_d[f"{k}_{p}"][getattr(new, f"exc_{k}")], g_start.loop_d[f"{k}_{p}"][getattr(new, f"exc_{k}")])
                        for k in new.loop_m for p in range(loops))
        print(f"4. exact copies, {loops} loops: {n_exc:,} of {slots:,} slots = {100 * n_exc / slots:.4f}% (asked {100 * new.exact_share:.4f}%), "
              f"chosen differently from PyTorch {differ}, used unrounded and not held back: {unrounded}; weights at a different value {flips}, "
              f"w16 exact: {stored_is_the_sum(new, loops)}")
        assert differ <= 4 and unrounded and flips <= 2e-6 * total + 2 * differ * loops and stored_is_the_sum(new, loops)
        assert abs(n_exc / slots - new.exact_share) < 0.05 * new.exact_share
        del ref, new
        gc.collect()
    del g_start
    gc.collect()

    # 5. seven steps with refits, as training makes them
    models = {"PyTorch": copy.deepcopy(start), "PyTorch again": copy.deepcopy(start), "Triton": copy.deepcopy(start)}
    for label, m in models.items():
        gen = torch.Generator(device="cuda").manual_seed(5)
        for _ in range(7):
            shake(m, gen)
            round_once(m, 4, True, True, eager=label != "Triton")
    base, new_ = compare(models["PyTorch"], models["PyTorch again"], 4), compare(models["PyTorch"], models["Triton"], 4)
    errs = {label: rounding_error(m, 4) for label, m in models.items()}
    print(f"5. after 7 steps: weights at a different value {new_[0]:,} of {new_[3]:,} = {100 * new_[0] / new_[3]:.3f}% "
          f"(two PyTorch runs: {100 * base[0] / base[3]:.3f}%); value lists {new_[2]:.1e} ({base[2]:.1e}); rounding error "
          + ", ".join(f"{k} {v:.6f}" for k, v in errs.items()))
    assert new_[0] <= 2 * base[0] + 1e-4 * new_[3] and new_[2] <= 2 * base[2] + 1e-4
    assert abs(errs["Triton"] - errs["PyTorch"]) <= 2 * abs(errs["PyTorch again"] - errs["PyTorch"]) + 1e-5 * errs["PyTorch"]

    # 6. no waits, and the time, through before_step as training calls it (growth, picker balance and copies included)
    m = models["Triton"]
    for share, on in ((0.1, 1), (0.3, 2), (0.6, 3), (0.8, 4), (0.95, 4)):
        for step in (1, 2, 3):
            m.before_step(None, step, share)
        common.no_waits(lambda: m.before_step(None, 4, share))
        assert m.loops_on == on
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(5, 15):
            m.before_step(None, step, share)
        busy = time.perf_counter() - t0
        torch.cuda.synchronize()
        print(f"6. before_step at {share:.0%} of the run ({on} loops on, refit {share < 0.9}): no waits; {(time.perf_counter() - t0) * 100:.2f} ms "
              f"per update (processor {busy * 100:.2f} ms)")
    print("rounding on the GPU OK")


if __name__ == "__main__":
    main()
