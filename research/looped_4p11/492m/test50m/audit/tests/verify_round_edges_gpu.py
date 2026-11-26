"""GPU (verifier, 25 Nov): research/slot_round.py against the written-out rounding (loopslot5.FastWSnap with
ROUND_EAGER, i.e. _round_group) at the edges the full-size test (test_round_gpu.py) does not aim at.

  1. exact ties: rows whose size is exactly 1 and whose weights sit exactly on a midpoint between two values, on the
     edge of a list's reach, and beyond it; two shared groups with the same lists (the first must win). Nothing is
     rounded on the way, so the GPU routine must match the written-out rounding bit for bit, for 1-4 loops.
  2. odd shapes (1 to 1,184 columns: not a multiple of the routine's 128-column step; 1 to 9 rows: not a multiple of
     the 4 rows that share a table of Lloyd sums), every mix of loops on / clamp / exact copies / refit, random
     weights: the same values, shadows, fixes and marks; w16 = (m + d + fix) in 16-bit bit for bit; loops that are
     off untouched; a difference the clamp did not hold back is bit for bit what it was ([37])
  3. the Lloyd sums as whole numbers: exactly the sum of round(x * 2^28) over the weights of each value; a weight
     beyond 512 row sizes counts as 512; two runs give identical tables
"""
import copy
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (the GPU memory cap)
from common import loopslot5 as L5  # noqa: E402
import slot_round  # noqa: E402

DEV = "cuda"


def stand_in(mats, lev, loops, exact_share=0.0, passes=4):
    """Just what FastWSnap reads of a model. mats: {key: (m, [d_0 .. d_passes-1])}; lev (passes, S, K)."""
    m = types.SimpleNamespace(loop_m={}, loop_d={}, passes=passes, loops_on=loops, grow=(0.25, 0.5, 0.75),
                              round_on_only=True, exact_share=exact_share)
    for k, (M, ds) in mats.items():
        m.loop_m[k] = M.to(DEV).contiguous()
        for p, d in enumerate(ds):
            m.loop_d[f"{k}_{p}"] = d.to(DEV).contiguous()
        setattr(m, f"wlev_{k}", lev.to(DEV).clone())
        setattr(m, f"fix_{k}", torch.full((passes, *M.shape), 7.0, device=DEV))                       # 7: "never written"
        setattr(m, f"w16_{k}", torch.full((passes, *M.shape), 7.0, device=DEV, dtype=torch.bfloat16))
        setattr(m, f"exc_{k}", torch.zeros(M.shape, dtype=torch.bool, device=DEV))
    return m


def both(start, fit, clamp):
    """The same rounding by the written-out code (ref) and by the GPU routines (new), each on its own copy."""
    ref, new = copy.deepcopy(start), copy.deepcopy(start)
    L5.FastWSnap.ROUND_EAGER = True
    assert L5.FastWSnap(ref)(fit=fit, clamp=clamp) is False
    L5.FastWSnap.ROUND_EAGER = False
    assert L5.FastWSnap(new)(fit=fit, clamp=clamp) is True
    return ref, new


def used(m, k, p):
    return m.loop_m[k] + m.loop_d[f"{k}_{p}"] + getattr(m, f"fix_{k}")[p]


def checks_common(start, ref, new, loops):
    """What must hold whatever the values: w16 is the sum, loops that are off and the shared shadow are untouched."""
    for k in new.loop_m:
        assert torch.equal(new.loop_m[k], start.loop_m[k])
        for p in range(new.passes):
            if p < loops:
                assert torch.equal(getattr(new, f"w16_{k}")[p], used(new, k, p).bfloat16()), (k, p, "w16 is not m + d + fix")
            else:
                assert torch.equal(new.loop_d[f"{k}_{p}"], start.loop_d[f"{k}_{p}"])
                assert bool((getattr(new, f"fix_{k}")[p] == 7).all()) and bool((getattr(new, f"w16_{k}")[p] == 7).all())
                assert torch.equal(getattr(new, f"wlev_{k}")[p], getattr(start, f"wlev_{k}")[p])


def ties():
    # K = 3 values (-1, 0, 1) per group: midpoints at -0.5 and 0.5, reach -1.5 .. 1.5. Both shared groups the same.
    lev = torch.tensor([-1.0, 0.0, 1.0]).repeat(4, 2, 1)
    rows = torch.tensor([[0.5, -0.5, 0.5, 0.5, 0.5, 1.5, -1.5, 1.5],      # mean square 1: on midpoints and on the reach's edge
                         [2.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0],        # mean square 1: beyond the reach (held back to 1.5)
                         [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])        # an all-zero row (row size 1e-12)
    for loops in (1, 2, 3, 4):   # every loop holds the rows themselves, so the loops' average and the row size are exact
        start = stand_in({"a": (torch.zeros_like(rows), [rows.clone() for _ in range(4)])}, lev, loops)
        for clamp in (False, True):
            ref, new = both(start, False, clamp)
            checks_common(start, ref, new, loops)
            for p in range(loops):
                for name, a, b in (("difference", ref.loop_d[f"a_{p}"], new.loop_d[f"a_{p}"]), ("fix", ref.fix_a[p], new.fix_a[p])):
                    assert torch.equal(a, b), (loops, clamp, p, name, a, b)
            u = used(new, "a", 0)
            # on a midpoint the lower value is taken: 0.5 -> 0, -0.5 -> -1; on the edge (1.5) nothing is held back
            want = torch.tensor([0.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0], device=DEV)
            assert torch.equal(u[0], want), u[0]
            assert torch.equal(new.loop_d["a_0"][0], start.loop_d["a_0"][0])           # the edge itself: not rewritten
            held = new.loop_d["a_0"][1]
            assert torch.equal(held, torch.tensor([1.5, 0, 0, 0, -1.5, 0, 0, 0], device=DEV) if clamp else start.loop_d["a_0"][1]), held
            assert bool((u[2] == 0).all())
    print("ties: on a midpoint the lower value, first shared group on equal errors, the reach's edge not held back, beyond it held "
          "to the edge; GPU = written-out rounding bit for bit for 1-4 loops, with and without the clamp")


def odd_shapes():
    torch.manual_seed(0)
    sv = (torch.arange(4) - 1.5) * L5.SHARED_STEP[4]
    pv = (torch.arange(11) - 5.0) * L5.START[11]
    lev = (sv.view(-1, 1) + pv.view(1, -1)).repeat(4, 1, 1)          # the model's starting lists
    lev = lev * (1 + 0.1 * torch.arange(4).view(4, 1, 1))            # (each loop its own)
    cases = worst_flips = 0
    for rows, C in ((1, 1), (3, 5), (4, 127), (5, 128), (9, 129), (7, 300), (2, 1184)):
        M = torch.randn(rows, C) * 0.05
        ds = [torch.randn(rows, C) * 0.02 * (1 + 4 * (torch.rand(rows, C) < 0.05)) for _ in range(4)]   # some far out
        for loops in (1, 2, 3, 4):
            for clamp in (False, True):
                for share in (0.0, 0.005):
                    for fit in (False, True):
                        start = stand_in({"a": (M, ds), "b": (M.flip(0) * 1.5, ds[::-1])}, lev, loops, share)
                        ref, new = both(start, fit, clamp)
                        checks_common(start, ref, new, loops)
                        flips = total = 0
                        for k in new.loop_m:
                            for p in range(loops):
                                diff = (used(ref, k, p) - used(new, k, p)).abs() > 1e-6
                                flips += int(diff.sum())
                                total += diff.numel()
                                d0, dr, dn = start.loop_d[f"{k}_{p}"], ref.loop_d[f"{k}_{p}"], new.loop_d[f"{k}_{p}"]
                                assert float((dr - dn).abs()[~diff].max() if (~diff).any() else 0.0) < 1e-6
                                kept = dr == d0                     # not held back by the written-out rounding
                                assert torch.equal(dn[kept & ~diff], d0[kept & ~diff]), "a difference that was not held back changed"
                                if not clamp:
                                    assert torch.equal(dn, d0)
                            lists = float((getattr(ref, f"wlev_{k}")[:loops] - getattr(new, f"wlev_{k}")[:loops]).abs().max())
                            marks = int((getattr(ref, f"exc_{k}") != getattr(new, f"exc_{k}")).sum())
                            assert marks <= 1 and (lists < 1e-5 or flips), (rows, C, loops, clamp, share, fit, lists, marks)
                            if not fit:
                                assert torch.equal(getattr(new, f"wlev_{k}"), getattr(start, f"wlev_{k}"))
                        assert flips <= max(2, total // 5000), (rows, C, loops, clamp, share, fit, flips, total)
                        worst_flips = max(worst_flips, flips)
                        cases += 1
    print(f"odd shapes: {cases} cases (7 shapes x 1-4 loops x clamp x exact copies x refit): GPU = written-out rounding; most "
          f"weights at another value in one case: {worst_flips}; w16 = m + d + fix bit for bit; loops that are off untouched; "
          f"differences not held back bit for bit unchanged")


def lloyd():
    lev = torch.tensor([-1.0, 0.0, 1.0]).repeat(4, 2, 1).to(DEV)
    # row size exactly 1 (mean square of the loops' average: (0 + 4 + 0 + 0) / 4); column 0: the two loops at +-1024
    a = torch.tensor([[1024.0, 2.0, 0.25, -0.75]] * 6, device=DEV)
    b = torch.tensor([[-1024.0, 2.0, -0.25, 0.75]] * 6, device=DEV)
    m = torch.zeros_like(a)
    shape = slot_round.lloyd_tables(6, lev)
    assert shape == (2, 4, 2, 3)
    sums, counts = torch.zeros(shape, dtype=torch.int64, device=DEV), torch.zeros(shape, dtype=torch.int32, device=DEV)
    slot_round.lloyd_sums(m, [a, b], lev, sums, counts)
    F = slot_round.FIXED
    # per row, loop 1: 1024 -> value 1 (counts as 512), 2 -> 1, 0.25 -> 0, -0.75 -> -1; loop 2: -1024 -> -1 (as -512),
    # 2 -> 1, -0.25 -> 0, 0.75 -> 1; both shared groups hold the same lists, so all go to the first
    want_s = torch.tensor([[[-0.75, 0.25, 512 + 2], [0, 0, 0]], [[-512, -0.25, 2 + 0.75], [0, 0, 0]]], dtype=torch.float64) * F
    want_c = torch.tensor([[[1, 1, 2], [0, 0, 0]], [[1, 1, 2], [0, 0, 0]]])
    got_s, got_c = sums.sum(0).cpu(), counts.sum(0).cpu()
    assert torch.equal(got_s[:2], (want_s * 6).long()) and torch.equal(got_c[:2], want_c * 6), (got_s, got_c)
    assert int(got_c[2:].sum()) == 0 and torch.equal(counts.sum((1, 2, 3)).cpu(), torch.tensor([32, 16]))   # 4 rows + 2 rows per table
    # random, full-size: every weight counted once, exactly round(x * 2^28) summed, identical on a second run
    torch.manual_seed(1)
    rows, C = 1158, 384
    M = (torch.randn(rows, C) * 0.05).to(DEV)
    ds = [(torch.randn(rows, C) * 0.02).to(DEV) for _ in range(4)]
    sv = (torch.arange(4) - 1.5) * L5.SHARED_STEP[4]
    lev = (sv.view(-1, 1) + ((torch.arange(11) - 5.0) * L5.START[11]).view(1, -1)).repeat(4, 1, 1).to(DEV)
    shape = slot_round.lloyd_tables(rows, lev)
    runs = []
    for _ in range(2):
        sums, counts = torch.zeros(shape, dtype=torch.int64, device=DEV), torch.zeros(shape, dtype=torch.int32, device=DEV)
        slot_round.lloyd_sums(M, ds, lev, sums, counts)
        runs.append((sums.sum(0), counts.sum(0)))
    assert torch.equal(runs[0][0], runs[1][0]) and torch.equal(runs[0][1], runs[1][1])
    assert int(runs[0][1].sum()) == 4 * rows * C
    T = torch.stack(ds) + M
    x = (T / T.mean(0).pow(2).mean(1, keepdim=True).sqrt()).double()
    whole = torch.floor(x * F + 0.5).sum()          # (the sum over all values: independent of which value each took)
    gap = abs(float(runs[0][0].sum()) - float(whole)) / F
    print(f"Lloyd sums: whole numbers, exact on the hand-made rows (a weight at 1,024 row sizes counted as 512); full-size matrix: "
          f"every weight counted once, two runs identical, total against round(x * 2^28) summed in 64-bit: {gap:.1e} row sizes "
          f"over {4 * rows * C:,} weights")
    assert gap < 4 * rows * C * 2e-7     # (x itself differs in its last bit: the row size is added up in another order)


if __name__ == "__main__":
    with torch.no_grad():
        ties()
        odd_shapes()
        lloyd()
    print("rounding edges OK")
