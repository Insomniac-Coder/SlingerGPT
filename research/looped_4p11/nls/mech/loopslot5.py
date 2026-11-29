"""Training-speed tests (22 Nov, owner-approved plan): loopslot4.py (the winner candidates) plus two speed options.

    fast_muon=True   the research speed agent's batched Muon (research/redesign/round3/reference/fast.py): all matrices of
                     one shape orthogonalised in one batched step; the same maths as torch.optim.Muon, fewer GPU jobs
    round_from=r     train with the precise (unrounded) weights for the first r of the run, then round as usual
                     (slot modes and the plain 4-bit control alike); the last scores always use the rounded weights

Everything else is loopslot4.py unchanged (copied below).
"""

"""Loop-slot tests, round 3 follow-up (22 Nov): the turned-round slot with the owner-approved suggestions, one at a time.
A copy of loopslot3.py (which the round 3 tests use unchanged) with three new options for mode "slot":

    cut=0.025       suggestion 1: each refit sets the private step so that only this share of the leftovers falls
                    beyond the last level (in the round 3 turned-round run 19% of all private codes sat at the two end
                    levels). Replaces the least-squares refit for that run.
    per_row=True    suggestion 2: one private step per matrix ROW and loop step, instead of one per matrix and loop step
    levels=[...]    suggestion 3: the private levels in step units, instead of evenly spaced; e.g.
                    [-5, -3, -1.75, -1, -0.5, 0, 0.5, 1, 1.75, 3, 5]: same reach, finer near zero
    suggestion 4 needs no new code: shared=2, private=13 (2 x 13^4 = 57,122 codes).

Original description of loopslot3.py follows.

Loop-slot tests, round 3 (research/redesign/round3/judge.md, laptop tests 1-8). Built on loopslot.py; the code is the
research judge's CPU-checked reference (research/redesign/round3/reference/loopslot_r3.py) with the speed agent's FastSnap
(reference/fast.py) for the slot's rounding. The optimiser is left as the lab's torch Muon, so scores stay comparable with
the 22 Nov morning runs.

    mode="own",  bits=4            Q4: the 8 middle layers keep their own weights, rounded to 16 even steps per row while
                                   training (straight-through). Same stored bits as the loop versions: the normal way.
    mode="slot", shared=L, private=K [, sized=True] [, start=h] [, clamp=False]
                                   one 16-bit slot per stored weight = one shared value of L levels + per loop step one private
                                   code of K levels (L * K^4 <= 65,536):
                                       (256, 4) = the owner's 8-bit weight + four 2-bit modifiers
                                       (16, 8)  = 4-bit weight + four 3-bit shifts (the morning's shift slot, better rounding)
                                       (4, 11)  = turned round: 4 shared values + four 11-level private digits (58,564 codes)
                                   weight used by step p = shared value + step_p * private code. All rounding is done once per
                                   update in before_step and cached in a buffer, so the compiled forward pass only adds it.
    mode="pulled", like=r, d_rate=k   variant 3 with the differences trained at k x the rate

    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/loopslot3.py      CPU checks
"""
import copy
import math
import types
import weakref
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402
import loopslot  # noqa: E402
import replicas  # noqa: E402
from base import arch  # noqa: E402
from loopslot import NAMES, round_rows, run_block  # noqa: E402

SHARED_STEP = {2: 1.596, 4: 0.996}   # best even spacing for 2 / 4 levels on a bell-shaped row, in row sizes (RMS)
START = {4: 0.25, 8: 0.17, 11: 0.12, 13: 0.10, 16: 0.08}   # first private step in row sizes; re-measured from then on


def nearest_level(x, lev):
    """Each number of x rounded to the nearest value of the sorted 1-D tensor lev."""
    return lev[torch.bucketize(x, (lev[1:] + lev[:-1]) / 2)]


@torch.no_grad()
def lloyd(levels, values):
    """One Lloyd (1-D k-means) step, in place: levels (P, L) sorted; values (P, ...). Each level moves to the average of
    the values that round to it, so levels crowd together where values are dense. A level nobody uses stays put."""
    for p in range(levels.shape[0]):
        lv, x = levels[p], values[p].flatten().to(levels.dtype)
        idx = torch.bucketize(x, (lv[1:] + lv[:-1]) / 2)
        cnt = torch.bincount(idx, minlength=lv.numel()).to(lv.dtype)
        tot = torch.zeros_like(lv).index_add_(0, idx, x)
        new = torch.where(cnt > 0, tot / cnt.clamp_min(1), lv)
        levels[p] = torch.sort(new).values


def snap(m, ds, alpha, lb, lm, sized=False, levels=None, slev=None, plev=None):
    """m (rows, cols): shared shadow weight; ds: the 4 shadow differences; alpha (4,) or (4, rows): private step of each
    loop step (per matrix or per row) in row sizes; levels: private levels in step units (None = evenly spaced).
    Returns the 4 stored weights q (4, rows, cols), the shared value, the private codes (in step units), the size, the
    row size. slev (lb,): shared levels in row sizes; plev (4, lm): each loop's private levels in step units (density
    spacing, learned); both override the even spacing when given."""
    T = torch.stack([m + d for d in ds])
    rms = T.mean(0).pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    unit = alpha.view(4, -1, 1) * rms
    half = (lm - 1) / 2
    lev = None if levels is None else torch.tensor(levels, dtype=T.dtype, device=T.device)

    def private(shared, size=1.0):   # leftover-first: each code rounds what the shared value left over
        if plev is not None:   # each loop rounds to its own learned levels
            x = (T - shared) / (unit * size)
            code = torch.stack([nearest_level(x[p], plev[p]) for p in range(x.shape[0])])
        elif lev is None:
            code = torch.clamp(torch.round((T - shared) / (unit * size) + half), 0, lm - 1) - half
        else:
            code = nearest_level((T - shared) / (unit * size), lev)
        return shared + code * unit * size, code

    if lb <= 4:      # a small shared part: try every shared value, keep the one with the smallest total error
        if slev is not None:
            cands = [(slev[k] * rms).expand_as(m) for k in range(lb)]
        else:
            cands = [((k - (lb - 1) / 2) * SHARED_STEP[lb] * rms).expand_as(m) for k in range(lb)]
        sizes = [1.0]
    else:            # the shared value is the rounded shared shadow, as loopslot.round_rows does it
        cands = [round_rows(m, lb)]
        sizes = [1.0, 2.0, 4.0, 8.0] if sized else [1.0]
    best = None
    for c in cands:
        for z in sizes:
            q, code = private(c, z)
            err = (T - q).pow(2).sum(0)
            if best is None:
                best = [err, q, code, c.clone(), torch.full_like(m, z)]
            else:
                better = err < best[0]
                best[0] = torch.where(better, err, best[0])
                best[1] = torch.where(better, q, best[1])
                best[2] = torch.where(better, code, best[2])
                best[3] = torch.where(better, c, best[3])
                best[4] = torch.where(better, torch.full_like(m, z), best[4])
    return best[1], best[3], best[2], best[4], rms


class FastSnap:
    """The speed agent's FastSnap: the same rounding as Model.snap_all for every stored matrix at once (matrices with the
    same column count stacked by rows, the shared candidates tried in one broadcast, no GPU waits). The step refit reuses
    this update's codes and takes effect from the next update. Not for sized=True."""

    def __init__(self, model):
        self.m = model
        groups = {}
        for k in model.loop_m.keys():
            groups.setdefault(model.loop_m[k].shape[1], []).append(k)
        self.groups = []
        for cols, ks in groups.items():
            rows = [model.loop_m[k].shape[0] for k in ks]
            dev = model.loop_m[ks[0]].device
            row_key = torch.cat([torch.full((r,), i, dtype=torch.long, device=dev) for i, r in enumerate(rows)])
            if model.per_row:   # (4, all rows of the group)
                alpha = torch.cat([getattr(model, f"alpha_{k}") for k in ks], 1).clone()
            else:               # (4, n_keys)
                alpha = torch.stack([getattr(model, f"alpha_{k}") for k in ks], 1).clone()
            self.groups.append(dict(keys=ks, rows=rows, row_key=row_key, alpha=alpha))

    def row_alpha(self, gr):   # (4, R): the private step of every row
        return gr["alpha"] if self.m.per_row else gr["alpha"][:, gr["row_key"]]

    @torch.no_grad()
    def __call__(self, fit, clamp=True):
        m, P, lb, lm = self.m, self.m.passes, self.m.lb, self.m.lm
        half = (lm - 1) / 2
        lev = None if m.levels is None else torch.tensor(m.levels, dtype=torch.float32, device=m.loop_m[next(iter(m.loop_m))].device)

        def private(x):   # x: leftover in step units -> private code in step units
            if lev is None:
                return torch.clamp(torch.round(x + half), 0, lm - 1) - half
            return nearest_level(x, lev)

        for gr in self.groups:
            ks = gr["keys"]
            M = torch.cat([m.loop_m[k].data for k in ks])                                      # (R, C)
            D = torch.cat([m.loop_d[f"{k}_{p}"].data for p in range(P) for k in ks]).view(P, *M.shape)
            T = M + D                                                                           # (4, R, C)
            rms = T.mean(0).pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)                # (R, 1)
            unit = self.row_alpha(gr).unsqueeze(-1) * rms                                       # (4, R, 1)
            if lb <= 4:   # every shared value at once: (L, 4, R, C)
                sv = (torch.arange(lb, dtype=T.dtype, device=T.device) - (lb - 1) / 2).view(lb, 1, 1, 1)
                cand = sv * (SHARED_STEP[lb] * rms)                                              # (L, 1, R, 1)
                code = private((T - cand) / unit)
                err = (T - (cand + code * unit)).pow(2).sum(1)                                   # (L, R, C)
                best, k = err[0], torch.zeros_like(err[0], dtype=torch.long)
                for i in range(1, lb):
                    better = err[i] < best
                    best, k = torch.where(better, err[i], best), torch.where(better, i, k)
                code = code.gather(0, k.expand(1, P, *k.shape)).squeeze(0)
                shared = (k - (lb - 1) / 2) * (SHARED_STEP[lb] * rms)
            else:
                shared = round_rows(M, lb)
                code = private((T - shared) / unit)
            q = shared + code * unit
            if fit:   # least-squares step for the codes just chosen (x reach), half old / half new; used from the next update
                r_num, r_den = ((T - shared) / rms * code).sum(2), code.pow(2).sum(2)                # (4, R)
                if m.per_row:
                    num, den = r_num, r_den
                else:
                    num = torch.zeros_like(gr["alpha"]).index_add_(1, gr["row_key"], r_num)
                    den = torch.zeros_like(gr["alpha"]).index_add_(1, gr["row_key"], r_den)
                new = torch.where(den > 0, num / den.clamp_min(1e-12), gr["alpha"])   # a row with all codes 0 keeps its step
                if m.cut:   # suggestion 1: per matrix, the step at which only `cut` of the leftovers lies beyond the last level
                    lr_ = ((T - shared) / rms).abs()
                    new = torch.stack([torch.quantile(part.flatten(1), 1 - m.cut, dim=1) for part in lr_.split(gr["rows"], 1)], 1) / m.top_level
                gr["alpha"].mul_(0.5).add_(0.5 * new)
            if clamp:
                reach = m.reach_units * unit
                T = torch.minimum(torch.maximum(T, shared - reach), shared + reach)
                Dn = (T - M).view(P * M.shape[0], -1)
                torch._foreach_copy_([m.loop_d[f"{k}_{p}"].data for p in range(P) for k in ks], list(Dn.split(gr["rows"] * P)))
            fix = q - T
            for k, part in zip(ks, fix.split(gr["rows"], 1)):
                getattr(m, f"fix_{k}").copy_(part)

    def sync_alphas(self):   # copy the step table back into the model's buffers
        for gr in self.groups:
            if self.m.per_row:
                for k, part in zip(gr["keys"], gr["alpha"].split(gr["rows"], 1)):
                    getattr(self.m, f"alpha_{k}").copy_(part)
            else:
                for i, k in enumerate(gr["keys"]):
                    getattr(self.m, f"alpha_{k}").copy_(gr["alpha"][:, i])

    def load_alphas(self):   # the reverse: model buffers -> step table (after a slow refit)
        for gr in self.groups:
            if self.m.per_row:
                gr["alpha"].copy_(torch.cat([getattr(self.m, f"alpha_{k}") for k in gr["keys"]], 1))
            else:
                gr["alpha"].copy_(torch.stack([getattr(self.m, f"alpha_{k}") for k in gr["keys"]], 1))


def _round_group(ms, ds, Ls, rk, P: int, fit: bool, clamp: bool):
    """FastWSnap's maths for one group of matrices, written out in PyTorch: what runs on the CPU, and what the GPU
    routines (research/slot_round.py) are checked against. ms: the n shared shadows (R_i, C); ds: the P * n loop
    differences (loop-major); Ls (n, P, S, K). Returns the refit value lists, the shadows before and after the reach
    clamp (P, R, C), the rounded weights q, and x / lo / hi for exact copies."""
    M = torch.cat(ms)                                                                       # (R, C)
    T = torch.cat(ds).view(P, *M.shape) + M
    rms = T.mean(0).pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)                   # (R, 1)
    x = T / rms
    n, _, S, K = Ls.shape
    s, code, val = FastWSnap.assign(x, Ls, rk)
    if fit:   # one Lloyd step, as _wsnap, with counts by index_add (no GPU wait, unlike bincount)
        pk = torch.arange(P, device=x.device).view(P, 1, 1)
        flat = (((rk.view(1, -1, 1) * P + pk) * S + s) * K + code).flatten()
        N = n * P * S * K
        tot = torch.zeros(N, dtype=x.dtype, device=x.device).index_add(0, flat, x.flatten())
        cnt = torch.zeros(N, dtype=x.dtype, device=x.device).index_add(0, flat, torch.ones_like(x).flatten())
        Ls = torch.where(cnt > 0, tot / cnt.clamp_min(1), Ls.flatten()).view(n, P, S, K).sort(-1).values
        s, code, val = FastWSnap.assign(x, Ls, rk)
    q = val * rms
    lo = (Ls[..., 0] - (Ls[..., 1] - Ls[..., 0]) / 2)[rk].permute(1, 0, 2)                 # (P, R, S)
    hi = (Ls[..., -1] + (Ls[..., -1] - Ls[..., -2]) / 2)[rk].permute(1, 0, 2)
    idx = s.unsqueeze(0).expand(P, *s.shape)
    lo, hi = lo.gather(2, idx), hi.gather(2, idx)                                            # (P, R, C)
    inside = torch.minimum(torch.maximum(x, lo), hi)
    Tc = torch.where(inside != x, inside * rms, T) if clamp else T   # only a shadow beyond its reach is held back
    return Ls, M, T, Tc, q, x, lo, hi


# 29 Nov (owner, weight-packing-16bit.md): the owner's 16-bit packing in place of 4+11 (pack16=True). One 16-bit slot
# holds the 4 loops of one weight (owner: "4 loops of one weight"): a 4-bit base from a fixed list of 16, 0.029 up to
# 0.39, each about 19% bigger than the one before; the base is the one closest to the biggest of the 4 loop weights
# (owner: "closest", the doc's text); then per loop 1 sign bit and 2 bits "divide the base by 1, 2, 4 or 8", the
# nearest of those 8 values. No zero. The values are fixed: no refit. 16 x 8^4 = 65,536 codes.
PACK16_BASES = [0.029 * (0.39 / 0.029) ** (i / 15) for i in range(16)]
PACK16_TOP = PACK16_BASES[-1]   # 0.39


def pack16(T):
    """T (P, R, C): the precise weights of P loops of each weight. Returns the stored weights (P, R, C)."""
    bases = torch.tensor(PACK16_BASES, dtype=T.dtype, device=T.device)
    k = torch.searchsorted((bases[1:] + bases[:-1]) / 2, T.abs().amax(0))   # the base closest to the biggest |w|
    b, a = bases[k], T.abs()
    v = torch.where(a >= 0.75 * b, b, torch.where(a >= 0.375 * b, b / 2, torch.where(a >= 0.1875 * b, b / 4, b / 8)))
    return torch.where(T < 0, -v, v)


class FastWSnap:
    """Speed-ups 1-3 for wdensity (23 Nov): the same rounding as Model._wsnap, but every stored matrix with the same
    column count in one batch (as FastSnap), the nearest allowed value by binary search instead of measuring all 11, and
    no statistics, so the GPU never waits during training (the slow path keeps the statistics for probe/eval).
    24 Nov: on the GPU the maths runs in research/slot_round.py's Triton routines, one stored matrix at a time and in
    place; they also leave each loop's weight as the forward pass uses it (m + d + fix in 16-bit) in the w16 buffers.
    On the CPU, or with ROUND_EAGER = True (checks), it runs in _round_group."""
    ROUND_EAGER = False

    def __init__(self, model):
        self.m = model
        groups = {}
        for k in model.loop_m.keys():
            groups.setdefault(model.loop_m[k].shape[1], []).append(k)
        self.groups = []
        for cols, ks in groups.items():
            rows = [model.loop_m[k].shape[0] for k in ks]
            dev = model.loop_m[ks[0]].device
            row_key = torch.cat([torch.full((r,), i, dtype=torch.long, device=dev) for i, r in enumerate(rows)])
            self.groups.append(dict(keys=ks, rows=rows, row_key=row_key))

    @staticmethod
    def assign(x, Ls, rk):
        """x (P, R, C) in row sizes; Ls (n, P, S, K) sorted values per matrix; rk (R,) the matrix of each row.
        Returns each weight's shared group s (R, C), each loop's code and value (P, R, C)."""
        Lr = Ls[rk].permute(1, 2, 0, 3)                                                     # (P, S, R, K)
        best = s = code = val = None
        for g in range(Lr.shape[1]):
            lv = Lr[:, g].contiguous()                                                      # (P, R, K)
            c = torch.searchsorted((lv[..., 1:] + lv[..., :-1]) / 2, x)                     # nearest value: (P, R, C)
            v = lv.gather(2, c)
            err = (x - v).pow(2).sum(0)                                                     # (R, C)
            if best is None:
                best, s, code, val = err, torch.zeros_like(err, dtype=torch.long), c, v
            else:
                b = err < best
                best, s = torch.where(b, err, best), torch.where(b, g, s)
                code, val = torch.where(b, c, code), torch.where(b, v, val)
        return s, code, val

    @torch.no_grad()
    def __call__(self, fit, clamp=True, mark=True):
        """Rounds the loops in use. Returns True if it also wrote the w16 buffers (the GPU routines do).
        mark=False (scoring): the exact copies stay the ones the last training step marked; none are chosen afresh."""
        m = self.m
        P = m.loops_on if (m.round_on_only and m.grow) else m.passes   # loops rounded this step
        if m.pack16:   # 29 Nov (owner): the owner's packing; on the GPU its w16 buffers are used by the forward pass
            for k in m.loop_m:
                m._pack16(k, P, clamp)
            return not self.ROUND_EAGER and next(iter(m.loop_m.values())).is_cuda
        if not self.ROUND_EAGER and next(iter(m.loop_m.values())).is_cuda:
            self._on_gpu(P, fit, clamp, mark)
            return True
        for gr in self.groups:
            ks, rk = gr["keys"], gr["row_key"]
            Ls = torch.stack([getattr(m, f"wlev_{k}")[:P] for k in ks])                             # (n, P, S, K)
            Ls, M, T, Tc, q, x, lo, hi = _round_group([m.loop_m[k].data for k in ks],
                                                      [m.loop_d[f"{k}_{p}"].data for p in range(P) for k in ks], Ls, rk, P, fit, clamp)
            if fit:
                for i, k in enumerate(ks):
                    getattr(m, f"wlev_{k}")[:P].copy_(Ls[i])
            exc = None
            if m.exact_share and not mark:
                exc = torch.cat([getattr(m, f"exc_{k}") for k in ks])
            elif m.exact_share:   # test 4 (24 Nov): the slots that most want to grow past their reach are kept exact
                over = torch.maximum(x - hi, lo - x).clamp_min(0).amax(0)                            # (R, C)
                exc = torch.zeros_like(over, dtype=torch.bool)
                r0 = 0
                for k, r in zip(ks, gr["rows"]):
                    o = over[r0:r0 + r]
                    th = o.flatten().topk(max(1, round(m.exact_share * o.numel()))).values[-1]
                    e = (o >= th) & (o > 0)
                    exc[r0:r0 + r] = e
                    getattr(m, f"exc_{k}").copy_(e)
                    r0 += r
            if clamp:   # a shadow may not drift beyond its group's last value + half a gap
                held = torch.minimum(torch.maximum(x, lo), hi) != x   # beyond its reach (the rule of _round_group)
                if exc is not None:
                    held = held & ~exc                               # exact copies are not held back
                D = torch.cat([m.loop_d[f"{k}_{p}"].data for p in range(P) for k in ks]).view(P, *M.shape)
                # Owner, 24 Nov: only the shadows held back are rewritten. The others keep their difference bit for
                # bit (writing T - M back for all of them re-rounded every difference at every update).
                Dn = torch.where(held, Tc - M, D).view(P * M.shape[0], -1)
                torch._foreach_copy_([m.loop_d[f"{k}_{p}"].data for p in range(P) for k in ks], list(Dn.split(gr["rows"] * P)))
                T = torch.where(held, Tc, T)
            fix = q - T
            if exc is not None:   # an exact copy's used weight is its shadow weight itself
                fix = torch.where(exc, torch.zeros_like(fix), fix)
            for k, part in zip(ks, fix.split(gr["rows"], 1)):
                getattr(m, f"fix_{k}")[:P].copy_(part)
        return False

    def _on_gpu(self, P, fit, clamp, mark):
        import slot_round   # Triton: GPU only
        m = self.m
        keys = list(m.loop_m)
        mats = [(m.loop_m[k].data, [m.loop_d[f"{k}_{p}"].data for p in range(P)], getattr(m, f"wlev_{k}")) for k in keys]
        if fit:   # one Lloyd step, as _wsnap: every value moves to the average of the weights rounded to it
            shapes = [slot_round.lloyd_tables(M.shape[0], lev) for M, _, lev in mats]
            sums = torch.zeros(len(mats), max(t[0] for t in shapes), *shapes[0][1:], dtype=torch.int64, device=mats[0][0].device)
            counts = torch.zeros_like(sums, dtype=torch.int32)
            for i, (M, D, lev) in enumerate(mats):
                slot_round.lloyd_sums(M, D, lev, sums[i], counts[i])
            tot, cnt = sums.sum(1)[:, :P], counts.sum(1)[:, :P]                             # (n, P, S, K), whole numbers
            mean = (tot.double() / slot_round.FIXED / cnt.clamp_min(1)).float()
            old = torch.stack([lev[:P] for _, _, lev in mats])
            torch._foreach_copy_([lev[:P] for _, _, lev in mats], list(torch.where(cnt > 0, mean, old).sort(-1).values.unbind(0)))
        for k, (M, D, lev) in zip(keys, mats):
            exc = getattr(m, f"exc_{k}") if m.exact_share else None
            if exc is not None and mark:   # test 4 (24 Nov): the slots that most want to grow past their reach are kept exact
                over = torch.empty_like(M)
                slot_round.overshoot(M, D, lev, over)
                th = over.flatten().topk(max(1, round(m.exact_share * over.numel()))).values[-1]
                exc.copy_((over >= th) & (over > 0))
            slot_round.store(M, D, lev, getattr(m, f"fix_{k}"), getattr(m, f"w16_{k}"), clamp, exc)


class _Stored(torch.autograd.Function):
    """The weight a loop uses, m + d + fix, taken ready-made in 16-bit from the rounding step (w16) instead of added
    up again in every forward pass; its gradient goes to m and d unchanged, exactly as the sum's does."""
    @staticmethod
    def forward(ctx, m, d, w16):
        return w16.view_as(w16)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.float()
        return grad, grad, None


class Model(loopslot.Model):
    compile_head = compile_scoring = True

    def __init__(self, c, mode="own", bits=None, shared=16, private=8, sized=False, start=1.0, every=10, clamp=True,
                 d_rate=None, fast=True, cut=None, per_row=False, levels=None, fast_muon=False, round_from=0.0,
                 density=False, density_every=1, wdensity=False, grow=None, fade=0.05, d_wd=None, grow_copy="cycle", round_on_only=False, loop_sched=False, out_cap=None, engram_loops=False, exact_share=0.0, engram_readers=False,
                 matrix_rate=None, reader_rate=None, reader_wd=None, loop_rates=None, loop_lr="own", loop_wd_scaled=False,
                 pack16=False, **kw):
        slot = mode == "slot"
        if slot:
            assert shared * private ** 4 * (4 if sized else 1) <= 65536, "does not fit one 16-bit slot"
            kw.setdefault("like", 0.5)   # unused: only lets the parent build loop_m / loop_d as in mode 'pulled'
        super().__init__(c, mode="pulled" if slot else mode, **kw)
        self.bits, self.lb, self.lm, self.sized, self.every, self.d_rate, self.clamp = bits, shared, private, sized, every, d_rate, clamp
        # d_wd (owner, 23 Nov): the modifiers' own weight decay, so a faster modifier rate does not also shrink them harder
        # (shrink per step = rate x decay). Kept as set even when the harness's `wd` changes every other group.
        self.d_wd = d_wd
        assert d_wd is None or d_rate, "d_wd needs d_rate (the modifiers' own optimiser group)"
        # 28 Nov (owner, own rates per group): matrix_rate = the main matrices' rate as a multiple of the plan's lr;
        # reader_rate / reader_wd = the per-loop Engram readers' rate (multiple of lr) and decay, in groups of their own
        # (default: as before, in the loops' groups at d_rate and d_wd). None everywhere = the earlier behaviour.
        self.matrix_rate, self.reader_rate, self.reader_wd = matrix_rate, reader_rate, reader_wd
        assert reader_rate is None or engram_readers, "reader_rate needs engram_readers"
        # 28 Nov (owner): loop_rates = one multiplier per loop for that loop's own changes (a later loop has less time
        # to learn), e.g. [1, 1.2, 1.5, 2]. None = every loop at the same rate, as before.
        self.loop_rates = list(loop_rates) if loop_rates is not None else None
        assert loop_rates is None or (len(loop_rates) == kw.get("passes", 4) and loop_sched), "loop_rates: one per loop, with loop_sched"
        # 29 Nov (owner): loop_wd_scaled = each loop's decay is d_wd / its loop_rates multiplier, so the shrink per step
        # (rate x decay) is the same in every loop: the push makes a late loop learn faster, not shrink faster.
        self.loop_wd_scaled = bool(loop_wd_scaled)
        assert not loop_wd_scaled or (loop_rates is not None and d_wd is not None), "loop_wd_scaled needs loop_rates and d_wd"
        self.use_fast, self._fast = fast and not sized, None
        assert levels is None or (len(levels) == private and list(levels) == sorted(levels) and not sized)
        assert (cut is None or 0 < cut < 0.5) and not (per_row and sized) and not (per_row and cut)
        self.cut, self.per_row = cut, per_row
        self.fast_muon, self.round_from = fast_muon, round_from
        self.density, self.density_every = density, density_every
        assert not (density and (sized or levels is not None or cut or per_row or (mode == 'slot' and shared > 4)))
        # wdensity: the owner's density spacing applied to the FINISHED weights (22 Nov fix). Each loop step p and shared
        # choice s get their own 11 learned weight values wlev[p, s, :] (in row sizes); a weight's shared choice picks the
        # group, its loop's code picks the value inside it. Lloyd moves every value to the average of the weights rounded
        # to it, so the values crowd where the finished weights crowd (near zero). Same 16-bit slot (4 x 11^4 codes).
        self.wdensity, self._wfast = wdensity, None
        # The rounding step's 16-bit weights (w16 buffers, written by FastWSnap on the GPU) stand in for m + d + fix in
        # the forward pass while they are exactly that sum. _stored_at: the shadows' change count when they were
        # written (None: not written); _use_stored: set by feats() for the length of one forward pass.
        self._stored_at, self._use_stored = None, False
        self._masks = None   # the attention masks of one forward pass, built by feats() outside the compiled part
        # grow (owner, 23 Nov): loop growing. Two points [a, b]: 1 loop until a, 2 loops until b, then all 4. Three points
        # [a, b, c] (owner, 23 Nov: one loop at a time): loop 2 switches on at a, loop 3 at b, loop 4 at c.
        # Loops not on yet are kept as exact copies of the ones that are (shadows, value tables, layer norms), so a loop
        # switches on as a copy, and its output is faded in from 0 to 1 over `fade` of the run (no jolt at the switch).
        self.grow, self.fade_len, self.loops_on = (tuple(grow) if grow else None), fade, None
        # grow_copy (owner, 23 Nov): which loop a loop not on yet copies. "cycle": loop p copies loop p % on (the first
        # runs); "last": the most recent loop that is on, so a new loop starts from the loop just before it.
        # round_on_only (owner, 23 Nov): round only the loops that are on (the batched path); loops not on are copies
        # and unused, so this only saves time. The shared base choice is then picked from the loops that are on alone.
        self.grow_copy, self.round_on_only = grow_copy, round_on_only
        # loop_sched (owner, 23 Nov, option 2): the modifiers of each loop that switches on late (loops 2-4) get their
        # own learning-rate schedule: 0 until the loop switches on, up to the full rate over the fade-in, then a cosine
        # down to 0 at the end, as the normal schedule squeezed into the loop's own time. Loop 1, the base values and
        # everything else keep the normal schedule. (The harness asks group_lr_factor for every group's factor.)
        self.loop_sched, self._share = loop_sched, 0.0
        # 28 Nov (owner, as UpLoop): loop_lr "continue" = a late loop's own groups (its changes, its Engram reader) learn
        # at 0 until the loop switches on, then join the main rate where it is (the harness's schedule), no climb of
        # their own. "own" = the climb and own cosine above. fade 0 (owner, same day): a loop is used fully at once.
        assert loop_lr in ("own", "continue") and fade >= 0
        self.loop_lr = loop_lr
        # out_cap (owner, 24 Nov): output scores squashed to at most +-out_cap (cap x tanh(score / cap)), as Gemma 2 and
        # Inkling (30). Applied in head(), so training, scoring and the facts quiz all see the capped scores.
        self.out_cap = out_cap
        # engram_loops (owner, 24 Nov, test 3): the Engram (c.engram = (1,), in front of layer 2 = block A's first loop)
        # also runs in front of block A in every later loop that is on: the same lookup table, read again by each loop.
        self.engram_loops = engram_loops
        # 26 Nov (owner, tweak 2): engram_loops may also be a number n, the Engram is then read in the first n loops only
        # (2: loops 1 and 2). True: every loop (4), False: loop 1 only, as before.
        self.engram_reads = 1 if not engram_loops else (self.passes if engram_loops is True else int(engram_loops))
        assert 1 <= self.engram_reads <= self.passes
        # engram_readers (owner, 27 Nov): the Engram's table stays one shared memory, but every loop reads it through a
        # reader of its own (the two joining matrices k and v and the gate's two scales), and each loop's reader learns
        # like that loop's own weights: at d_rate x the rate with decay d_wd, on that loop's schedule (loops 2-4 start
        # when they switch on). Loop 1 keeps the Engram's own reader (moved to loop 1's group); loops 2-4 get copies,
        # refreshed from the loop before them until they switch on, as the loops' blocks are. The size count goes up
        # by 3 readers (owner: "allow the size to go up a bit").
        self.engram_readers = bool(engram_readers)
        if self.engram_readers:
            assert c.engram and self.engram_reads == self.passes and loop_sched and d_rate, "readers: every loop, loop_sched, d_rate"
            e = self.engram["1"]
            self.eng_read = nn.ModuleList()
            for _ in range(1, self.passes):
                r = nn.Module()
                r.k, r.v, r.qn, r.kn = (copy.deepcopy(m) for m in (e.k, e.v, e.qn, e.kn))
                self.eng_read.append(r)
        # exact_share (owner, 24 Nov, test 4): this share of each stored matrix's slots (0.0007) is kept as exact copies:
        # each step, the slots whose shadow weights lie furthest beyond their slot's reach skip the reach clamp and are
        # used unrounded (the file would keep them in a separate list). 0: every slot rounded and clamped, as before.
        self.exact_share = exact_share
        assert not exact_share or (wdensity and 0 < exact_share < 0.01)
        # pack16 (owner, 29 Nov): the stored loop weights use the owner's 16-bit packing (pack16 above) instead of 4+11;
        # while training, a precise weight may not pass +-0.39, the top of the list (owner: "just cap it"), as 4+11's
        # reach clamp holds its own. Everything else (shadows, loops, rates) is unchanged; the value tables go unused.
        self.pack16 = bool(pack16)
        assert not pack16 or (slot and wdensity and not exact_share), "pack16 replaces the wdensity 4+11 slot"
        # doc_end (24 Nov, the 500M's long-document phase): set to the number of the end-of-document piece, attention
        # stays inside each document (arch.document_mask) in every layer. None: windows are one text, as before.
        self.doc_end = None
        assert not c.engram or (tuple(c.engram) == (1,) and grow), "Engram: in front of layer 2, with loop growing"
        assert not engram_loops or c.engram
        assert not (loop_sched and not grow)
        assert grow_copy in ("cycle", "last") and not ((grow_copy != "cycle" or round_on_only) and not grow)
        assert not grow or (slot and wdensity and len(grow) in (2, 3) and self.passes == 4
                            and 0 < grow[0] and all(x < y for x, y in zip(grow, grow[1:])) and grow[-1] < 1)
        assert not (wdensity and (not slot or shared > 4 or density or sized or levels is not None or cut or per_row))
        if density or wdensity:
            self.use_fast = False   # learned levels are per loop step: the slow (per matrix) rounding path
        self.rounding = round_from <= 0   # False: precise weights while training (until round_from of the run)
        self.levels = None if levels is None else [float(v) for v in levels]
        # how far a shadow may drift, in step units: half a step beyond the last level
        self.reach_units = private / 2 if levels is None else self.levels[-1] + (self.levels[-1] - self.levels[-2]) / 2
        self.top_level = (private - 1) / 2 if levels is None else self.levels[-1]
        if mode == "own" and bits and density:   # plain 4-bit with learned levels per matrix, in row sizes (RMS)
            for i in self.slot:
                for n in NAMES:
                    self.register_buffer(f"qlev_{i}_{n}", torch.zeros(2 ** bits))   # in units of each row's largest weight
            self._qlev_ready = False
        if not slot:
            return
        self.mode = "slot"
        for key, m in self.loop_m.items():
            self.register_buffer(f"fix_{key}", torch.zeros(self.passes, *m.shape))     # stored weight minus shadow weight
            if wdensity:
                self.register_buffer(f"w16_{key}", torch.zeros(self.passes, *m.shape, dtype=torch.bfloat16), persistent=False)
            if exact_share:   # which slots are exact copies (set by the rounding each step; used when scoring)
                self.register_buffer(f"exc_{key}", torch.zeros(m.shape, dtype=torch.bool))
            shape = (self.passes, m.shape[0]) if per_row else (self.passes,)
            self.register_buffer(f"alpha_{key}", torch.full(shape, START[private]))
            if density:   # learned level positions: start as the even spacing, then follow where the values are
                self.register_buffer(f"slev_{key}", (torch.arange(shared) - (shared - 1) / 2) * SHARED_STEP[shared])
                self.register_buffer(f"plev_{key}", (torch.arange(private) - (private - 1) / 2).repeat(self.passes, 1).float())
            if wdensity:  # start exactly at the even turned-round values: shared value + (code - 5) x first step
                sv = (torch.arange(shared) - (shared - 1) / 2).float() * SHARED_STEP[shared]
                pv = (torch.arange(private) - (private - 1) / 2).float() * START[private]
                self.register_buffer(f"wlev_{key}", (sv.view(-1, 1) + pv.view(1, -1)).repeat(self.passes, 1, 1))
            if start < 1.0:   # half-alike start: every loop step = sqrt(h) x shared start + sqrt(1 - h) x a start of its own
                size = m.detach().std()
                m.data *= math.sqrt(start)
                for p in range(self.passes):
                    self.loop_d[f"{key}_{p}"].data = torch.randn_like(m) * size * math.sqrt(1 - start)
        if self.grow:
            self.register_buffer("grow_fade", torch.ones(self.passes))
            self.loops_on = self.passes
        if c.experts:   # (24 Nov) FastMuon orthogonalises each expert's piece of the feed-forward matrices on its own
            assert fast_muon, "experts need FastMuon (per-expert orthogonalisation)"
            for key in self.loop_m:
                n = key.split("_", 1)[1]
                if n in ("up", "down"):
                    self.loop_m[key]._experts = (n, c.experts)
                    for p in range(self.passes):
                        self.loop_d[f"{key}_{p}"]._experts = (n, c.experts)
            for i, blk in enumerate(self.blocks):
                if i not in self.slot:
                    blk.up.weight._experts, blk.down.weight._experts = ("up", c.experts), ("down", c.experts)
        self.snap_all(fit=False, clamp=False)

    # ---- the slot: all rounding once per update, outside the compiled forward pass ----
    @torch.no_grad()
    def snap_all(self, fit, clamp=True):
        if self._fast is not None:
            self._fast.sync_alphas()
        stats = {"err": 0.0, "energy": 0.0, "edge": 0, "n": 0}
        for key, m in self.loop_m.items():
            ds = [self.loop_d[f"{key}_{p}"] for p in range(self._loops_rounded())]
            if self.wdensity:
                self._wsnap(key, m, ds, fit, clamp, stats)
                continue
            alpha = getattr(self, f"alpha_{key}")
            dl = dict(slev=getattr(self, f"slev_{key}"), plev=getattr(self, f"plev_{key}")) if self.density else {}
            q, shared, code, size, rms = snap(m.data, [d.data for d in ds], alpha, self.lb, self.lm, self.sized, self.levels, **dl)
            T = torch.stack([m.data + d.data for d in ds])
            if fit and self.density:   # one Lloyd step: every level moves to the average of the values rounded to it
                lloyd(getattr(self, f"plev_{key}"), (T - shared) / (alpha.view(self.passes, -1, 1) * rms))
                unit = alpha.view(self.passes, -1, 1) * rms
                lloyd(getattr(self, f"slev_{key}").view(1, -1), ((T - code * unit).mean(0) / rms).unsqueeze(0))   # the shared value each weight would want, given its loops' codes
                q, shared, code, size, rms = snap(m.data, [d.data for d in ds], alpha, self.lb, self.lm, self.sized, self.levels, **dl)
            elif fit:   # least-squares step for the codes in use (x reach), blended half and half with the old one
                r, u = (T - shared) / rms, code * size
                if self.per_row:
                    num, den = (r * u).sum(2), u.pow(2).sum(2)
                else:
                    num, den = (r * u).flatten(1).sum(1), u.pow(2).flatten(1).sum(1)
                new = torch.where(den > 0, num / den.clamp_min(1e-12), alpha)
                if self.cut:   # suggestion 1: the step at which only `cut` of the leftovers lies beyond the last level
                    new = torch.quantile(r.abs().flatten(1), 1 - self.cut, dim=1) / self.top_level
                alpha.copy_(0.5 * alpha + 0.5 * new)
                q, shared, code, size, rms = snap(m.data, [d.data for d in ds], alpha, self.lb, self.lm, self.sized, self.levels, **dl)
            if clamp:  # reach clamp: a shadow weight may not drift beyond the last private level (+ half a step)
                if self.density:
                    pl = getattr(self, f"plev_{key}")
                    hi_ = (pl[:, -1] + (pl[:, -1] - pl[:, -2]) / 2).view(-1, 1, 1) * alpha.view(self.passes, -1, 1) * rms
                    lo_ = (pl[:, 0] - (pl[:, 1] - pl[:, 0]) / 2).view(-1, 1, 1) * alpha.view(self.passes, -1, 1) * rms
                    for p, d in enumerate(ds):
                        d.data.copy_(torch.minimum(torch.maximum(T[p], shared + lo_[p]), shared + hi_[p]) - m.data)
                else:
                    reach = self.reach_units * alpha.view(self.passes, -1, 1) * rms * (8.0 if self.sized else 1.0)
                    for p, d in enumerate(ds):
                        d.data.copy_(torch.minimum(torch.maximum(T[p], shared - reach[p]), shared + reach[p]) - m.data)
                T = torch.stack([m.data + d.data for d in ds])
            getattr(self, f"fix_{key}").copy_(q - T)
            stats["err"] += float((q - T).pow(2).sum())
            stats["energy"] += float(T.pow(2).sum())
            if self.density:
                pl = getattr(self, f"plev_{key}").view(self.passes, 1, 1, -1)
                stats["edge"] += int(((code.unsqueeze(-1) == pl[..., [0, -1]]).any(-1)).sum())
            else:
                top = (self.lm - 1) / 2 if self.levels is None else self.levels[-1]
                stats["edge"] += int((code.abs() >= top - 1e-6).sum())
            stats["n"] += code.numel()
        if self._fast is not None and fit:   # keep the fast path's step table in step with a slow refit
            self._fast.load_alphas()
        return stats

    @torch.no_grad()
    def _wsnap(self, key, m, ds, fit, clamp, stats):
        """wdensity rounding of one stored matrix: pick each weight's shared group and each loop's value by the smallest
        total error; on fit, one Lloyd step on the finished weights; then the reach clamp per group."""
        if self.pack16:   # the owner's packing; "end levels" here = stored at the list's top (0.39) or its smallest (0.029 / 8)
            T, q = self._pack16(key, len(ds), clamp)
            stats["err"] += float((q - T).pow(2).sum())
            stats["energy"] += float(T.pow(2).sum())
            stats["edge"] += int(((q.abs() >= PACK16_TOP * 0.999) | (q.abs() <= PACK16_BASES[0] / 8 * 1.001)).sum())
            stats["n"] += q.numel()
            return
        L = getattr(self, f"wlev_{key}")[:len(ds)]                                    # (P, S, K), row sizes
        P, S, K = L.shape
        T = torch.stack([m.data + d.data for d in ds])                                # (P, R, C)
        rms = T.mean(0).pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)          # (R, 1)
        pidx = torch.arange(P, device=T.device).view(P, 1, 1)

        def assign():   # one shared group at a time, so the 10M body's big matrices stay small in GPU memory
            x = T / rms
            best = s = code = None
            for g in range(S):
                dist, c = (x.unsqueeze(-1) - L[:, g].view(P, 1, 1, K)).abs().min(-1)           # (P, R, C)
                err = dist.pow(2).sum(0)                                                         # (R, C)
                if best is None:
                    best, s, code = err, torch.zeros_like(err, dtype=torch.long), c
                else:
                    better = err < best
                    best, s, code = torch.where(better, err, best), torch.where(better, g, s), torch.where(better, c, code)
            return x, s, code, (pidx * S + s) * K + code

        x, s, code, flat = assign()
        if fit:   # Lloyd: every value moves to the average of the finished weights rounded to it (unused values stay)
            n = P * S * K
            tot = torch.zeros(n, dtype=x.dtype, device=x.device).index_add_(0, flat.flatten(), x.flatten())
            cnt = torch.bincount(flat.flatten(), minlength=n).to(x.dtype)
            L.copy_(torch.where(cnt > 0, tot / cnt.clamp_min(1), L.flatten()).view(P, S, K).sort(-1).values)
            x, s, code, flat = assign()
        q = L.flatten()[flat] * rms
        if clamp:  # a shadow may not drift beyond its group's last value + half a gap
            lo = L[..., 0] - (L[..., 1] - L[..., 0]) / 2                                  # (P, S)
            hi = L[..., -1] + (L[..., -1] - L[..., -2]) / 2
            inside = torch.minimum(torch.maximum(x, lo[:, s]), hi[:, s])
            held = inside != x                       # only a shadow beyond its reach is held back (as _round_group)
            if self.exact_share:   # exact copies are not held back
                held = held & ~getattr(self, f"exc_{key}")
            Tc = torch.where(held, inside * rms, T)
            for p, d in enumerate(ds):
                d.data.copy_(torch.where(held[p], Tc[p] - m.data, d.data))
            T = Tc
        fix = q - T
        if self.exact_share:   # exact copies (test 4): the slots the training rounding marked are used unrounded
            fix = torch.where(getattr(self, f"exc_{key}"), torch.zeros_like(fix), fix)
        getattr(self, f"fix_{key}")[:P].copy_(fix)
        stats["err"] += float(fix.pow(2).sum())
        stats["energy"] += float(T.pow(2).sum())
        stats["edge"] += int(((code == 0) | (code == K - 1)).sum())
        stats["n"] += code.numel()

    @torch.no_grad()
    def _pack16(self, key, P, clamp):
        """pack16 for one stored matrix's first P loops: the cap at +-0.39 (clamp), then fix = stored - precise, and the
        16-bit weights the forward pass uses (w16 = m + d + fix, as weight() adds them). Returns (precise, stored)."""
        m = self.loop_m[key].data
        ds = [self.loop_d[f"{key}_{p}"].data for p in range(P)]
        T = torch.stack([m + d for d in ds])                                            # (P, R, C)
        if clamp:   # only the precise weights beyond +-0.39 are rewritten; the others keep their difference bit for bit
            held = T.abs() > PACK16_TOP
            for p, d in enumerate(ds):
                d.copy_(torch.where(held[p], T[p].clamp(-PACK16_TOP, PACK16_TOP) - m, d))
            T = torch.stack([m + d for d in ds])
        q = pack16(T)
        fix = q - T
        getattr(self, f"fix_{key}")[:P].copy_(fix)
        getattr(self, f"w16_{key}")[:P].copy_(T + fix)
        return T, q

    def weight(self, g, n, p):
        if self.mode != "slot":
            return super().weight(g, n, p)
        m, d = self.loop_m[f"{g}_{n}"], self.loop_d[f"{g}_{n}_{p}"]
        if self._use_stored:
            return _Stored.apply(m, d, getattr(self, f"w16_{g}_{n}")[p])
        return m + d + getattr(self, f"fix_{g}_{n}")[p]   # = the stored weight

    def _shadow_versions(self):
        """Goes up whenever PyTorch changes a shadow weight or a fix in place (a copy, a rounding, most optimiser
        steps). It does not see a fused AdamW step (make_optimizers covers those, _after_step) or a write through
        .data (only the rounding itself writes that way)."""
        return (sum(p._version for p in self.loop_m.values()) + sum(p._version for p in self.loop_d.values())
                + sum(getattr(self, f"fix_{k}")._version for k in self.loop_m))

    def feats(self, idx):
        self._use_stored = self.training and self._stored_at is not None and self._stored_at == self._shadow_versions()
        self._masks = self._attention_masks(idx) if self.grow and self.mode == "slot" else None
        on = self.loops_on
        if self.grow and self.scores_compiled():
            # Compiled scoring runs every loop, so one compiled program serves the whole run (a program per number
            # of loops on would be 4 of them, most of a minute each to build). A loop that is not on yet has fade 0,
            # and so adds exactly nothing: x + 0 * (y - x) = x.
            self.loops_on = self.passes
        try:
            return super().feats(idx)
        finally:
            self._use_stored, self._masks, self.loops_on = False, None, on

    def _attention_masks(self, idx):
        """One mask per look-back (0 = the whole window), for local layers, the sink and documents (24 Nov). Built
        outside the compiled forward pass: built inside it, they cut the compiled program in two at that point, and
        the half after the cut then failed to compile for layers without a sink.
        25 Nov: while training on the GPU, the all-global layers get the plain causal mask too (look-back 0) and so
        run on FlexAttention: cuDNN's gradient does not repeat bit for bit (the note above arch.attend)."""
        exact = self.training and idx.is_cuda
        looks = {blk.window for blk in self.blocks if blk.window or self.c.attn_sink or self.doc_end is not None or exact}
        if self.doc_end is not None:
            return {look: arch.document_mask(idx, look, self.doc_end) for look in looks}
        return {look: arch.block_mask(idx.shape[1], look, idx.device) for look in looks}

    @torch.no_grad()
    def q4_density_refit(self, init=False):
        for i in self.slot:
            for n in NAMES:
                w = getattr(self.blocks[i], n).weight
                y = w / w.abs().amax(1, keepdim=True).clamp_min(1e-12)   # each row scaled by its largest weight, as plain 4-bit does
                lev = getattr(self, f"qlev_{i}_{n}")
                if init:   # start exactly at plain 4-bit's even levels: (k + 0.5) / 8 of the row's largest weight
                    half = lev.numel() // 2
                    lev.copy_((torch.arange(lev.numel(), dtype=lev.dtype, device=lev.device) - half + 0.5) / half)
                else:
                    lloyd(lev.view(1, -1), y.unsqueeze(0))

    def before_step(self, idx, step, share):
        self.rounding = share >= self.round_from
        if self.mode == "own" and self.bits and self.density:
            if not self._qlev_ready:
                self.q4_density_refit(init=True)
                self._qlev_ready = True
            elif self.rounding and step % self.density_every == 0 and share < 0.9:
                self.q4_density_refit()
            return super().before_step(idx, step, share)
        if self.mode != "slot":
            return super().before_step(idx, step, share)
        self._share = share
        self._stored_at = None
        if self.c.experts:   # picker balance (DeepSeek-V3): each layer's busy experts' bias down, idle ones' up.
            # All layers in one batch, so nothing waits for the GPU (a layer with no load gets sign(0) = no change).
            loads = [blk.expert_load for blk in self.blocks]
            load = replicas.sum_across(torch.stack(loads))        # (layers, experts), counted over the whole batch
            move = EXPERT_BIAS_STEP * torch.sign(load.mean(1, keepdim=True) - load)
            torch._foreach_add_([blk.expert_bias for blk in self.blocks], list(move.unbind(0)))
            torch._foreach_zero_(loads)
        if self.grow:   # round_on_only: copy after rounding, so the copies equal the rounded loops (as rounding all 4)
            self._grow_to(share, copy=not (self.round_on_only and self.rounding))
        if not self.rounding:   # precise phase: the loops use the shadow weights themselves
            for key in self.loop_m:
                getattr(self, f"fix_{key}").zero_()
            return
        fit = step > 0 and step % self.every == 0 and share < 0.9   # no refit on the harness's warm-up passes at step 0
        stored = False
        if self.use_fast:
            if self._fast is None:
                self._fast = FastSnap(self)
            self._fast(fit=fit, clamp=self.clamp)
        elif self.wdensity:   # speed-ups 1-3: batched, binary search, no statistics while training
            if self._wfast is None:
                self._wfast = FastWSnap(self)
            stored = self._wfast(fit=fit, clamp=self.clamp)
        else:
            self.snap_all(fit=fit, clamp=self.clamp)
        if self.grow and self.round_on_only:
            self._grow_copy()
        if stored:
            self._stored_at = self._shadow_versions()

    def compile_ahead(self, idx, y):
        """Builds the compiled training programs for the loop counts still to come (base.Model.compile_ahead), so
        that no update inside the run stops for it when a loop switches on: 10-45 s each, which counted as training
        seconds (25 Nov). One forward and backward pass per loop count on this chunk; then the gradients are dropped
        and the experts' loads, the loops on and their fades are put back: nothing has changed. FastMuon's compiled
        passes are built too, for the batches each loop count forms (the matrices with a gradient: e.g. the attention
        gates of 8, 14, 20 and 26 layer passes at 1-4 loops on)."""
        if not (self.grow and self.mode == "slot" and self.compiled_features is not None):
            return
        muon = self._fast_muon() if self._fast_muon is not None else None
        on, fade = self.loops_on, self.grow_fade.clone()
        loads = [blk.expert_load.clone() for blk in self.blocks] if self.c.experts else []
        self.grow_fade.fill_(1.0)
        for more in range(on + 1, self.passes + 1):
            self.loops_on = more
            self.loss(idx, y)[0].backward()
            if muon is not None:
                muon.compile_ahead()
            for p in self.parameters():   # dropped after every pass: with CUDA graphs the next pass writes over them
                p.grad = None
        self.loops_on = on
        self.grow_fade.copy_(fade)
        for blk, load in zip(self.blocks, loads):
            blk.expert_load.copy_(load)

    def _loops_rounded(self):
        """How many loops the rounding covers: all of them, or with round_on_only only the loops that are on."""
        return self.loops_on if (self.grow and self.round_on_only) else self.passes

    def train(self, mode=True):   # scoring (eval) always sees exactly the stored weights of the current shadows
        super().train(mode)
        if not mode and getattr(self, "mode", None) == "slot":
            if self.grow and self.round_on_only:
                # Owner, 24 Nov: rounded as training rounds them: by the same routine, without refit or clamp, and
                # for the loops that are on only. (Before, all 4 loops were rounded here, so the copies standing in
                # for loops not on yet counted in every row size and shared choice, and scoring between 25% and 75%
                # of a run saw weights that training never used.) The exact copies stay the ones the last training
                # step marked, as before: scoring changes nothing that is saved with the model.
                if self._wfast is None:
                    self._wfast = FastWSnap(self)
                self._wfast(fit=False, clamp=False, mark=False)
            else:
                self.snap_all(fit=False, clamp=False)
        return self

    def head(self, h):
        s = super().head(h)
        return s if not self.out_cap else self.out_cap * torch.tanh(s.float() / self.out_cap)

    def _grow_starts(self):   # the share of the run at which loops 1-4 switch on
        g = self.grow
        return (0.0, g[0], g[1], g[1]) if len(g) == 2 else (0.0, *g)

    def group_lr_factor(self, g, factor):
        """The schedule factor for one optimiser group: the harness's `factor`, except for a late loop's modifiers
        (loop_sched): a warm-up over the fade-in from the switch-on, then a cosine down to 0 over the loop's own time."""
        s0 = g.get("loop_start")
        if s0 is None or factor == 0:   # factor 0: the harness's untimed warm-up passes
            return factor
        if self._share < s0:
            return 0.0
        if self.loop_lr == "continue":
            return factor
        u = (self._share - s0) / (1 - s0)
        return self._ramp(self._share - s0) * 0.5 * (1 + math.cos(math.pi * u))

    def _ramp(self, d):   # 0 -> 1 over the fade-in, d = share of the run since the switch-on; fade 0: 1 at once
        return (1.0 if d >= 0 else 0.0) if not self.fade_len else min(1.0, max(0.0, d / self.fade_len))

    @torch.no_grad()
    def _grow_to(self, share, copy=True):
        g = self.grow
        starts = (g[0], g[1], g[1]) if len(g) == 2 else g   # the share of the run at which loops 2, 3 and 4 switch on
        self.loops_on = 1 + sum(share >= s for s in starts)
        fade = [1.0] + [self._ramp(share - s) for s in starts]
        for p, f in enumerate(fade):   # filled number by number: a copy from the processor's memory waits for the GPU
            self.grow_fade[p].fill_(f)
        if copy:
            self._grow_copy()

    @torch.no_grad()
    def _grow_copy(self):
        on = self.loops_on
        new, old = [], []
        for p in range(on, self.passes):   # loops not on yet: copies (2 loops on: loop 3 = loop 1, loop 4 = loop 2)
            src = p % on if self.grow_copy == "cycle" else on - 1
            for g in range(self.stored):
                for n in NAMES:
                    lev = getattr(self, f"wlev_{g}_{n}")
                    new += [self.loop_d[f"{g}_{n}_{p}"], lev[p]]
                    old += [self.loop_d[f"{g}_{n}_{src}"], lev[src]]
                a, b = self.blocks[1 + p * self.stored + g], self.blocks[1 + src * self.stored + g]
                new += a.parameters()
                old += b.parameters()
                if self.c.experts:   # the picker is a parameter (copied above); its balance bias is a buffer
                    new.append(a.expert_bias)
                    old.append(b.expert_bias)
            if self.engram_readers:   # 27 Nov: a loop not on yet reads the Engram through a copy of its source loop's reader
                new += self._reader(p).parameters()
                old += self._reader(src).parameters()
        if new:   # one call for all of them (they are read from loops that are on, so their order does not matter)
            torch._foreach_copy_(new, old)

    def _reader(self, p):
        """Loop p's Engram reader (27 Nov): loop 1 (p = 0) uses the Engram's own k, v, qn, kn; loops 2-4 their copies."""
        e = self.engram["1"]
        if p == 0:
            r = nn.Module()   # a view of the Engram's own reader, in the same order as the copies
            r.k, r.v, r.qn, r.kn = e.k, e.v, e.qn, e.kn
            return r
        return self.eng_read[p - 1]

    def _engram_read(self, x, idx, p):
        """The Engram in front of block A in loop p: arch.Engram.forward with loop p's reader (the table and the short
        convolution are shared by all loops)."""
        e = self.engram["1"]
        if not self.engram_readers or p == 0:
            return e(x, idx)
        r = self.eng_read[p - 1]
        rows = e.table(e.rows(idx)).flatten(2)
        k, v = r.k(rows), r.v(rows)
        gate = torch.sigmoid((r.qn(x) * r.kn(k)).sum(-1, keepdim=True) / math.sqrt(x.shape[-1]))
        out = gate * v
        out = out + e.conv(out.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        return x + out

    def _grow_features(self, idx):   # loopslot.Model.features, skipping loops not on yet and fading new ones in
        b, t = idx.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            masks = self._masks if self._masks is not None else self._attention_masks(idx)   # (None: called directly)
            for i, blk in enumerate(self.blocks):
                if i not in self.slot:
                    x = blk(x, cos, sin, mask=masks.get(blk.window))
                    continue
                g, p = self.slot[i]
                if p >= self.loops_on:
                    continue
                if g == 0 and self.c.engram and p < self.engram_reads:   # Engram in front of block A (26 Nov: first n loops)
                    if p == 0:
                        x = self._engram_read(x, idx, 0)
                        xin = x
                    else:   # later loops: inside the faded part, so it fades in with its loop
                        xin = self._engram_read(x, idx, p)   # 27 Nov: with loop p's own reader if engram_readers
                else:
                    xin = x
                y = run_block(blk, self.c, xin, cos, sin, {n: self.weight(g, n, p) for n in NAMES}, mask=masks.get(blk.window))
                x = y if p == 0 else x + self.grow_fade[p].to(x.dtype) * (y - x)
            return self.norm(x).to(torch.bfloat16)

    def features(self, idx, patch=1):
        if self.grow and self.mode == "slot":
            return self._grow_features(idx)
        assert self.doc_end is None, "document masks are built in _grow_features only (slot mode with loop growing)"
        if self.mode != "own" or not self.bits or (self.training and not self.rounding):
            return super().features(idx, patch)   # (scoring always uses the rounded weights)
        b, t = idx.shape   # Q4: own layers, the 8 middle ones rounded to 2^bits even steps per row
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            for i, blk in enumerate(self.blocks):
                if i in self.slot:
                    if self.density:   # learned levels per matrix, in row sizes, straight-through
                        W = {}
                        for n in NAMES:
                            w = getattr(blk, n).weight
                            r = w.detach().abs().amax(1, keepdim=True).clamp_min(1e-12)
                            qw = nearest_level(w.detach() / r, getattr(self, f"qlev_{i}_{n}")) * r
                            W[n] = w + (qw - w).detach()
                        x = run_block(blk, self.c, x, cos, sin, W)
                    else:
                        x = run_block(blk, self.c, x, cos, sin, {n: round_rows(getattr(blk, n).weight, 2 ** self.bits) for n in NAMES})
                else:
                    x = blk(x, cos, sin)
            return self.norm(x).to(torch.bfloat16)

    _fast_muon = None

    def make_optimizers(self, kind, lr):
        opts = self._make_optimizers(kind, lr)
        if self.fast_muon and kind == "muon":   # same groups, rates and decay; batched orthogonalisation
            muon = opts[0]
            assert isinstance(muon, torch.optim.Muon)
            fm = FastMuon([{"params": g["params"], "lr": g["lr"], "weight_decay": g["weight_decay"]} for g in muon.param_groups])
            for g, old in zip(fm.param_groups, muon.param_groups):
                g["base_lr"] = old["base_lr"]
                if old.get("fixed_wd"):
                    g["fixed_wd"] = True
                if "loop_start" in old:
                    g["loop_start"] = old["loop_start"]
            opts[0] = fm
            self._fast_muon = weakref.ref(fm)   # for compile_ahead
        for o in opts:   # (a fused AdamW step does not show in _shadow_versions)
            o.register_step_post_hook(self._after_step)
        return opts

    def _after_step(self, *_):
        """After every optimiser step: the rounding step's 16-bit weights are out of date."""
        self._stored_at = None

    def _make_optimizers(self, kind, lr):
        opts = super().make_optimizers(kind, lr)
        if self.matrix_rate is not None and kind == "muon":   # 28 Nov: the main matrices at their own multiple of the rate
            opts[0].param_groups[0]["lr"] = opts[0].param_groups[0]["base_lr"] = lr * self.matrix_rate
        if (self.d_rate or self.loop_sched) and kind == "muon":   # the differences get their own rate under the same Muon rule
            muon = opts[0]
            ds = list(self.loop_d.values())
            ids = {id(p) for p in ds}
            muon.param_groups[0]["params"] = [p for p in muon.param_groups[0]["params"] if id(p) not in ids]
            extra = {} if self.d_wd is None else {"weight_decay": self.d_wd, "fixed_wd": True}
            rate = self.d_rate or 1.0
            if not self.loop_sched:
                muon.add_param_group({"params": ds, "lr": lr * rate, **extra})
                muon.param_groups[-1]["base_lr"] = lr * rate
            else:   # one group per loop; loops 2-4 carry the share of the run at which they switch on
                starts = self._grow_starts()
                # 27 Nov (engram_readers): each loop's Engram reader learns with that loop: its k and v in the loop's
                # Muon group, its two gate scales in an AdamW group of its own at the same rate and schedule (no decay)
                mats = [[self._reader(p).k.weight, self._reader(p).v.weight] for p in range(self.passes)] if self.engram_readers else None
                if mats:
                    mid = {id(q) for m in mats for q in m}
                    muon.param_groups[0]["params"] = [q for q in muon.param_groups[0]["params"] if id(q) not in mid]
                own_readers = mats is not None and self.reader_rate is not None   # 28 Nov: readers in groups of their own
                for p in range(self.passes):
                    lp = lr * rate * (self.loop_rates[p] if self.loop_rates else 1.0)   # 28 Nov: loop p's own multiplier
                    g = {"params": [self.loop_d[f"{k}_{p}"] for k in self.loop_m] + (mats[p] if mats and not own_readers else []), "lr": lp, **extra}
                    if self.loop_wd_scaled:   # 29 Nov: the same shrink per step in every loop
                        g["weight_decay"] = self.d_wd / self.loop_rates[p]
                    if p > 0:
                        g["loop_start"] = starts[p]
                    muon.add_param_group(g)
                    muon.param_groups[-1]["base_lr"] = lp
                    if own_readers:   # loop p's reader: its own rate and decay, on loop p's schedule
                        rg = {"params": mats[p], "lr": lr * self.reader_rate, "fixed_wd": True,
                              "weight_decay": self.reader_wd if self.reader_wd is not None else extra.get("weight_decay", 0.0)}
                        if p > 0:
                            rg["loop_start"] = starts[p]
                        muon.add_param_group(rg)
                        muon.param_groups[-1]["base_lr"] = lr * self.reader_rate
                if mats:
                    adam = opts[-1]
                    # the shared table learns like the loops too (owner, 27 Nov: "loop matched"): its rate is the plan's
                    # engram_lr x the rate (2 -> 0.022) and its decay the loops' d_wd (0.075), kept by fixed_wd
                    tid = {id(q) for n, q in self.named_parameters() if n in self.table_params()}
                    # 28 Nov (owner): "engram_decay": false now means no decay on the table here too (as in Pico);
                    # with it true (every earlier loop-matched plan) the table keeps the loops' d_wd as before
                    for g in adam.param_groups:
                        if any(id(q) in tid for q in g["params"]):
                            keep = (self.d_wd if self.d_wd is not None else g["weight_decay"]) if self.c.engram_decay else 0.0
                            g["weight_decay"], g["fixed_wd"] = keep, True
                    norms = [[self._reader(p).qn.weight, self._reader(p).kn.weight] for p in range(self.passes)]
                    nid = {id(q) for m in norms for q in m}
                    for g in adam.param_groups:
                        g["params"] = [q for q in g["params"] if id(q) not in nid]
                    nrate = self.reader_rate if self.reader_rate is not None else rate   # 28 Nov: the readers' own rate
                    for p in range(self.passes):
                        g = {"params": norms[p], "lr": lr * nrate, "weight_decay": 0.0}
                        if p > 0:
                            g["loop_start"] = starts[p]
                        adam.add_param_group(g)
                        adam.param_groups[-1]["base_lr"] = lr * nrate
        return opts

    def probe(self):
        if self.mode != "slot":
            return super().probe()
        s = self.snap_all(fit=False, clamp=False)   # (the statistics, like the rounding, cover the loops that are on)
        on = self._loops_rounded()
        mats = [[self.weight(g, n, p).detach() for p in range(on)] for g in range(self.stored) for n in NAMES]
        # how alike the loops in use are (a single loop has nothing to be compared with: 1)
        alike = 1.0 if on == 1 else sum(loopslot.likeness(m) * m[0].numel() for m in mats) / sum(m[0].numel() for m in mats)
        out = {"likeness": round(alike, 4)}
        out["rounding_error"] = round(s["err"] / s["energy"], 5)          # of the used weights, share of their energy
        out["codes_at_end_levels"] = round(s["edge"] / s["n"], 4)
        out["step_in_row_sizes"] = round(float(torch.cat([getattr(self, f"alpha_{k}").flatten() for k in self.loop_m]).mean()), 4)
        return out


def pack(shared_idx, codes, size_idx, lb, lm, sized):
    """One whole number per slot (mixed radix): shared digit, then the 4 private digits, then the size."""
    n = torch.zeros_like(shared_idx)
    for digit, radix in [(size_idx, 4 if sized else 1)] + [(codes[p], lm) for p in (3, 2, 1, 0)] + [(shared_idx, lb)]:
        n = n * radix + digit
    return n




def _ns_batched(G, steps=5, eps=1e-7, coeffs=(3.4445, -4.7750, 2.0315)):
    """torch.optim._muon._zeropower_via_newtonschulz for a stack (n, rows, cols) of same-shape matrices."""
    a, b, c = coeffs
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / torch.linalg.vector_norm(X, dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(steps):
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a)
    return X.mT if tall else X


EXPERT_BIAS_STEP = 1e-3   # DeepSeek-V3's bias update speed


def _expert_ns(U, kind, E):
    """Newton-Schulz per expert for a stack U (n, rows, cols) of SwiGLU up (2*ffn, w) or down (w, ffn) matrices:
    expert e owns rows e*f:(e+1)*f of each up half / columns e*f:(e+1)*f of down. Returns the stack in its original
    layout and the shape of one expert's matrix (for the update size)."""
    n, R, Cc = U.shape
    if kind == "up":
        f = R // 2 // E
        X = U.view(n, 2, E, f, Cc).transpose(1, 2).reshape(n * E, 2 * f, Cc)
        X = _ns_batched(X).float().view(n, E, 2, f, Cc).transpose(1, 2).reshape(n, R, Cc)
        return X.contiguous(), 2 * f, Cc
    f = Cc // E
    X = U.view(n, R, E, f).permute(0, 2, 1, 3).reshape(n * E, R, f)
    X = _ns_batched(X).float().view(n, E, R, f).permute(0, 2, 1, 3).reshape(n, R, Cc)
    return X.contiguous(), R, f


# FastMuon on the GPU in two compiled passes around Newton-Schulz (25 Nov; the review's [28]). Before: stack the
# gradients, momentum, Nesterov, round to 16-bit, (for experts) a permuted copy, and afterwards widen to 32-bit,
# (experts) permute back, decay, add: about 6 passes over every Muon gradient and weight. The same sums in the same
# order; only where the in-between results live changes (compiled code may round the last bit of a product otherwise).
def _muon_pre(buf, mom, nesterov, split, *grads):
    """Reads a batch's gradients and momentum; writes the momentum and returns the 16-bit stack Newton-Schulz starts
    from (one matrix per expert for the experts' matrices), in one pass."""
    G = torch.stack(grads)
    buf.lerp_(G, 1 - mom)
    U = G.lerp(buf, mom) if nesterov else buf
    if split:
        (kind, E), (n, R, C) = split, U.shape
        if kind == "up":
            U = U.view(n, 2, E, R // 2 // E, C).transpose(1, 2).reshape(n * E, R // E, C)
        else:
            U = U.view(n, R, E, C // E).permute(0, 2, 1, 3).reshape(n * E, R, C // E)
    return U.bfloat16()


def _muon_post(Y, keep, nlr, split, match, *ps):
    """Reads each weight and Newton-Schulz's 16-bit result (put back into the weight's layout as it is read); writes
    the weight: p * keep + nlr * size * Y, with keep = 1 - lr * decay and nlr = -lr as GPU numbers."""
    n, (R, C) = len(ps), ps[0].shape
    A, B, U = R, C, Y
    if split:
        kind, E = split
        if kind == "up":
            A, U = R // E, Y.reshape(n, E, 2, R // 2 // E, C).transpose(1, 2).reshape(n, R, C)
        else:
            B, U = C // E, Y.reshape(n, E, R, C // E).permute(0, 2, 1, 3).reshape(n, R, C)
    size = 0.2 * math.sqrt(max(A, B)) if match else math.sqrt(max(1, A / B))
    for i, p in enumerate(ps):
        p.mul_(keep).add_(U[i].float() * (nlr * size))


_MUON = {}   # (pass, batch signature) -> its compiled function


def _muon_compiled(fn, sig, mode=None):
    """fn compiled for one batch signature, under a code object of its own: PyTorch counts compiled versions per code
    object and stops compiling at 8, and a model has more kinds of batches than that."""
    if (fn, sig, mode) not in _MUON:
        own = types.FunctionType(fn.__code__.replace(co_name=f"{fn.__name__}_{len(_MUON)}"), fn.__globals__)
        _MUON[(fn, sig, mode)] = torch.compile(own, dynamic=False, mode=mode)
    return _MUON[(fn, sig, mode)]


class FastMuon(torch.optim.Optimizer):
    fused = True   # on the GPU: the two compiled passes above (False: the separate passes, as on the CPU)

    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw"):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, adjust_lr_fn=adjust_lr_fn))
        self.stacks = {}   # the momentum of each batch of same-shape matrices, by the ids of its parameters
        self._numbers = {}   # per group: (1 - lr * decay, -lr) as GPU numbers for the compiled pass

    def state_dict(self):
        """As any optimiser's, plus every parameter's momentum (by its position in the groups), so that a run can be
        stopped and continued (24 Nov; the momentum was kept by object id only and restarted from zero)."""
        state = super().state_dict()
        at = {id(p): i for i, p in enumerate(p for g in self.param_groups for p in g["params"])}
        state["momentum"] = {at[pid]: buf[j] for key, buf in self.stacks.items() for j, pid in enumerate(key)}
        return state

    def load_state_dict(self, state_dict):
        super().load_state_dict({k: v for k, v in state_dict.items() if k != "momentum"})
        params = [p for g in self.param_groups for p in g["params"]]
        # one stack per parameter: step() puts them back into batches by shape (its "set changed" branch)
        self.stacks = {(id(params[i]),): buf.to(params[i].device).unsqueeze(0).clone() for i, buf in state_dict["momentum"].items()}

    @torch.no_grad()
    def compile_ahead(self):
        """Builds the two compiled passes for the batches the matrices that have a gradient right now would form, on
        throw-away copies (zero gradients, copies of the weights), so nothing changes. Model.compile_ahead calls it
        after a backward pass at each loop count still to come: a batch that first forms later in a run (a loop
        switching on) then finds its programs ready and nothing compiles inside the clock."""
        for group in self.param_groups:
            shapes = {}
            for p in group["params"]:
                if p.grad is not None and p.is_cuda and self.fused:
                    shapes.setdefault((tuple(p.shape), getattr(p, "_experts", None)), []).append(p)
            for (shape, split), ps in shapes.items():
                match = group["adjust_lr_fn"] == "match_rms_adamw"
                sig = (len(ps), shape, split, group["momentum"], group["nesterov"], match)
                if (_muon_pre, sig, None) in _MUON:
                    continue
                keep, nlr = torch.empty(2, device=ps[0].device).unbind(0)
                keep.fill_(1.0)
                nlr.fill_(0.0)
                buf = torch.zeros(len(ps), *shape, device=ps[0].device, dtype=ps[0].dtype)
                X = _muon_compiled(_muon_pre, sig)(buf, group["momentum"], group["nesterov"], split, *[torch.zeros_like(p) for p in ps])
                _muon_compiled(_muon_post, sig)(_ns_batched(X), keep, nlr, split, match, *[torch.nn.Parameter(p.detach().clone()) for p in ps])

    @torch.no_grad()
    def step(self, closure=None):
        # One batch per group and shape. (24 Nov: a version batching across groups was slower (1,692 s against
        # 1,577-1,620 s) and was switched back at the owner's word.)
        for at, group in enumerate(self.param_groups):
            lr, wd, mom = group["lr"], group["weight_decay"], group["momentum"]
            numbers = None
            shapes = {}
            for p in group["params"]:
                if p.grad is not None:
                    shapes.setdefault((tuple(p.shape), getattr(p, "_experts", None)), []).append(p)
            for (shape, split), ps in shapes.items():
                key = tuple(id(p) for p in ps)
                buf = self.stacks.get(key)
                if buf is None:
                    buf = self.stacks[key] = torch.zeros(len(ps), *shape, device=ps[0].device, dtype=ps[0].grad.dtype)
                    for old in [k for k in self.stacks if k != key and set(k) & set(key)]:   # set changed: carry momentum over
                        ob = self.stacks.pop(old)
                        for i, pid in enumerate(key):
                            if pid in old:
                                buf[i].copy_(ob[old.index(pid)])
                if self.fused and ps[0].is_cuda:
                    if numbers is None:   # this step's rate and decay, as GPU numbers (written without waiting)
                        numbers = self._numbers.get(at) or self._numbers.setdefault(at, torch.empty(2, device=ps[0].device).unbind(0))
                        numbers[0].fill_(1 - lr * wd)
                        numbers[1].fill_(-lr)
                    match = group["adjust_lr_fn"] == "match_rms_adamw"
                    sig = (len(ps), shape, split, mom, group["nesterov"], match)
                    X = _muon_compiled(_muon_pre, sig)(buf, mom, group["nesterov"], split, *[p.grad for p in ps])
                    _muon_compiled(_muon_post, sig)(_ns_batched(X), numbers[0], numbers[1], split, match, *ps)
                    continue
                G = torch.stack([p.grad for p in ps])
                buf.lerp_(G, 1 - mom)
                U = G.lerp_(buf, mom) if group["nesterov"] else buf
                if split:   # experts (24 Nov): orthogonalise each expert's piece on its own, as an MoE's own matrices
                    U, A, B = _expert_ns(U, *split)
                else:
                    U = _ns_batched(U).to(torch.float32, memory_format=torch.contiguous_format)
                    A, B = shape
                adj = lr * (0.2 * math.sqrt(max(A, B)) if group["adjust_lr_fn"] == "match_rms_adamw" else math.sqrt(max(1, A / B)))
                torch._foreach_mul_(ps, 1 - lr * wd)
                torch._foreach_add_(ps, list(U.unbind(0)), alpha=-adj)




def _check_wdensity():
    """CPU check of wdensity against the FAIR bar: the even turned-round slot with its step refit on (the 22 Nov density
    run's quick check compared against a frozen step, which made it look 4x better than it was)."""
    torch.set_num_threads(4)
    kw = dict(vocab=512, rope=True, qknorm=True, swiglu=True, layers=10, modern=False)
    x = torch.randint(0, 512, (4, 65))
    errs, models = {}, {}
    for name, extra in (("even", {}), ("wdensity", {"wdensity": True})):
        torch.manual_seed(1)
        mdl = base.make(Model, "1m", device="cpu", mode="slot", shared=4, private=11, start=0.5, every=1, **extra, **kw)
        with torch.no_grad():
            torch.manual_seed(2)
            for dd in mdl.loop_d.values():
                dd.normal_(0, 0.02)
            e0 = mdl.snap_all(fit=False, clamp=False)
            for _ in range(25):
                mdl.snap_all(fit=True, clamp=False)
            e1 = mdl.snap_all(fit=False, clamp=False)
        errs[name] = (e0["err"] / e0["energy"], e1["err"] / e1["energy"])
        models[name] = mdl
    print(f"rounding error, start -> after 25 refits: even {errs['even'][0]:.5f} -> {errs['even'][1]:.5f}; "
          f"wdensity {errs['wdensity'][0]:.5f} -> {errs['wdensity'][1]:.5f}")
    assert abs(errs["even"][0] - errs["wdensity"][0]) < 1e-6 * max(1.0, errs["even"][0]) + 1e-9   # same start
    assert errs["wdensity"][1] < errs["even"][1]                                                  # beats the fair bar
    d = models["wdensity"]
    v = d.wlev_0_up[0].flatten().sort().values                       # loop 1: all 44 possible weights, row sizes
    g, mid = v[1:] - v[:-1], (v[1:] + v[:-1]) / 2
    near, far = float(g[mid.abs() < 0.5].mean()), float(g[mid.abs() > 1.0].mean())
    print(f"loop 1 possible weights: average gap near zero {near:.3f}, beyond 1 row size {far:.3f} (row sizes)")
    assert near < far                                                 # packed where the weights crowd
    opts = d.make_optimizers("muon", 8e-3)
    first = None
    for step in range(6):
        with torch.no_grad():
            d.before_step(x, step + 1, (step + 1) / 8)
        loss, _ = d.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        first = first or loss.item()
    assert loss.item() < first
    d.eval()
    L, rms = d.wlev_1_o, torch.stack([d.loop_m["1_o"] + d.loop_d[f"1_o_{p}"] for p in range(4)]).mean(0).pow(2).mean(1, keepdim=True).sqrt()
    W = torch.stack([d.weight(1, "o", p) for p in range(4)]).detach()
    vals = (L.view(4, 1, 1, -1) * rms.view(1, -1, 1, 1))              # every allowed value per loop and row
    assert float((W.unsqueeze(-1) - vals).abs().min(-1).values.max()) < 1e-5   # scoring uses only allowed values
    print(f"wdensity trains: loss {first:.3f} -> {loss.item():.3f}; probe {d.probe()}")
    print("wdensity OK")


def _check_wfast(layers=26, stored=6, refits=10, double=False):
    """FastWSnap = the slow _wsnap path: same values, codes, clamped shadows and fixes after several Lloyd refits.
    double=True removes float32 summation-order noise (index_add over a stacked batch adds in a different order, which
    can flip a near-tie code and then drift a little over refits), so any remaining difference would be a logic error."""
    import time
    torch.set_num_threads(8)
    kw = dict(vocab=512, rope=True, qknorm=True, swiglu=True, layers=layers, modern=False)
    a = dict(mode="slot", shared=4, private=11, start=0.5, every=1, wdensity=True, stored=stored, passes=4)
    torch.manual_seed(1)
    slow = base.make(Model, "1m", device="cpu", **a, **kw)
    with torch.no_grad():
        torch.manual_seed(2)
        for dd in slow.loop_d.values():
            dd.normal_(0, 0.02)
    fast = base.make(Model, "1m", device="cpu", **a, **kw)
    if double:
        slow, fast = slow.double(), fast.double()
    fast.load_state_dict(slow.state_dict())
    fw = FastWSnap(fast)
    t_slow = t_fast = 0.0
    with torch.no_grad():
        for _ in range(refits):
            t0 = time.time(); slow.snap_all(fit=True, clamp=True); t_slow += time.time() - t0
            t0 = time.time(); fw(fit=True, clamp=True); t_fast += time.time() - t0
    worst = {}
    for k in slow.loop_m:
        for name in (f"wlev_{k}", f"fix_{k}"):
            worst[name.split("_")[0]] = max(worst.get(name.split("_")[0], 0.0), float((getattr(slow, name) - getattr(fast, name)).abs().max()))
        for p in range(4):
            worst["shadow"] = max(worst.get("shadow", 0.0), float((slow.loop_d[f"{k}_{p}"] - fast.loop_d[f"{k}_{p}"]).abs().max()))
    used = {k: max(float(v.abs().max()) for v in (getattr(slow, f"{k}_{key}") for key in slow.loop_m)) for k in ("wlev", "fix")}
    print(f"fast vs slow after {refits} refits: largest difference in values {worst['wlev']:.1e} (values up to {used['wlev']:.2f}), "
          f"in fixes {worst['fix']:.1e}, in shadows {worst['shadow']:.1e}; time per refit {t_slow / refits * 1000:.0f} -> {t_fast / refits * 1000:.0f} ms (CPU)")
    tol = 1e-9 if double else 1e-2   # float32: near-tie codes may flip; a logic error shows up in double
    assert worst["wlev"] < tol and worst["fix"] < tol and worst["shadow"] < tol, worst
    print("wfast OK")


if __name__ == "__main__":   # CPU checks for the two speed options
    import time
    torch.set_num_threads(4)
    kw = dict(vocab=512, rope=True, qknorm=True, swiglu=True, layers=10, modern=False)
    x = torch.randint(0, 512, (4, 65))
    T411 = dict(mode="slot", shared=4, private=11, start=0.5, every=1)
    Q4 = dict(mode="own", bits=4)
    # 1. batched Muon = torch Muon on identical gradients (the optimiser alone; a training comparison would also flip
    #    rounded codes from tiny differences)
    for name, a in (("T411", T411), ("Q4", Q4)):
        torch.manual_seed(1)
        m0 = base.make(Model, "1m", device="cpu", **a, **kw)
        torch.manual_seed(1)
        m1 = base.make(Model, "1m", device="cpu", fast_muon=True, **a, **kw)
        m1.load_state_dict(m0.state_dict())
        o0, o1 = m0.make_optimizers("muon", 8e-3), m1.make_optimizers("muon", 8e-3)
        assert isinstance(o1[0], FastMuon) and not isinstance(o0[0], FastMuon)
        assert sum(len(g["params"]) for o in o1 for g in o.param_groups) == sum(1 for _ in m1.parameters())
        g = torch.Generator().manual_seed(5)
        t_slow = t_fast = 0.0
        for step in range(3):
            for p0, p1 in zip(m0.parameters(), m1.parameters()):
                p0.grad = torch.randn(p0.shape, generator=g) * 0.01
                p1.grad = p0.grad.clone()
            t0 = time.time(); o0[0].step(); t_slow += time.time() - t0
            t0 = time.time(); o1[0].step(); t_fast += time.time() - t0
        mats = o0[0].param_groups[0]["params"]
        ids = {id(q) for q in mats}
        diff = max(float((p0 - p1).detach().abs().max()) for p0, p1 in zip(m0.parameters(), m1.parameters()) if id(p0) in ids)
        moved = max(float((p0 - q0).detach().abs().max()) for p0, q0 in zip(m0.parameters(), base.make(Model, "1m", device="cpu", **a, **kw).parameters()) if id(p0) in ids)
        print(f"{name}: batched Muon vs torch Muon on the same gradients: largest difference {diff:.1e} after 3 updates "
              f"(the updates moved weights by up to {moved:.1e}); optimiser time on CPU {t_slow * 1000:.0f} -> {t_fast * 1000:.0f} ms")
        assert diff < 0.02 * moved, (name, diff, moved)
    # 2. late rounding: precise weights before round_from, rounded after; scoring always rounded
    torch.manual_seed(1)
    m = base.make(Model, "1m", device="cpu", round_from=0.5, **T411, **kw)
    with torch.no_grad():
        for d in m.loop_d.values():
            d.normal_(0, 0.01)
        m.before_step(x, 5, 0.2)
        assert all(float(getattr(m, f"fix_{k}").abs().max()) == 0 for k in m.loop_m)
        w = m.weight(0, "up", 1)
        assert torch.equal(w, m.loop_m["0_up"] + m.loop_d["0_up_1"])      # precise
        m.before_step(x, 6, 0.6)
        assert any(float(getattr(m, f"fix_{k}").abs().max()) > 0 for k in m.loop_m)   # rounded
    torch.manual_seed(1)
    q = base.make(Model, "1m", device="cpu", round_from=0.5, **Q4, **kw)
    torch.manual_seed(1)
    plain = base.make(Model, "1m", device="cpu", mode="own", **kw)
    q.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        q.train(); plain.train()
        q.before_step(x, 5, 0.2)
        assert torch.allclose(q.features(x[:, :-1]).float(), plain.features(x[:, :-1]).float())   # precise while training early
        q.eval()
        r = q.features(x[:, :-1]).float()
        assert not torch.allclose(r, plain.eval().features(x[:, :-1]).float())                   # scoring is rounded
        q.train()
        q.before_step(x, 6, 0.6)
        assert torch.allclose(q.features(x[:, :-1]).float(), r)                                   # rounded from then on
    # 3. density spacing: levels move to where the values are, which lowers the rounding error, and the runs train
    torch.manual_seed(1)
    d = base.make(Model, "1m", device="cpu", mode="slot", shared=4, private=11, start=1.0, every=1, density=True, **kw)
    assert d.probe()["likeness"] > 0.9999   # identical loops at the start
    with torch.no_grad():
        for dd in d.loop_d.values():
            dd.normal_(0, 0.004)
        e0 = d.snap_all(fit=False, clamp=False)
        for _ in range(25):
            d.snap_all(fit=True, clamp=False)
        e1 = d.snap_all(fit=False, clamp=False)
    pl = d.plev_0_up[0]
    gaps = pl[1:] - pl[:-1]
    print(f"slot density: rounding error {e0['err'] / e0['energy']:.5f} -> {e1['err'] / e1['energy']:.5f} after 25 refits; "
          f"loop 1 levels {[round(float(v), 2) for v in pl]} (gap near zero {float(gaps[4:6].mean()):.2f}, at the ends {float(gaps[[0, -1]].mean()):.2f})")
    assert e1["err"] < e0["err"] and float(gaps[4:6].mean()) < float(gaps[[0, -1]].mean())
    opts = d.make_optimizers("muon", 8e-3)
    first = None
    for step in range(6):
        with torch.no_grad():
            d.before_step(x, step + 1, (step + 1) / 8)
        loss, _ = d.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        first = first or loss.item()
    assert loss.item() < first
    d.eval()
    st = snap(d.loop_m["1_o"].data, [d.loop_d[f"1_o_{p}"].data for p in range(4)], d.alpha_1_o, d.lb, d.lm, False, None,
              slev=d.slev_1_o, plev=d.plev_1_o)[0]
    assert torch.allclose(torch.stack([d.weight(1, "o", p) for p in range(4)]), st, atol=1e-6)   # scoring = stored weights
    print(f"slot density trains: loss {first:.3f} -> {loss.item():.3f}; probe {d.probe()}")
    # Q4 with learned levels: 16 levels per matrix, closer near zero after refits, lower error than even 4-bit
    torch.manual_seed(1)
    qd = base.make(Model, "1m", device="cpu", mode="own", bits=4, density=True, **kw)
    with torch.no_grad():
        qd.before_step(x, 0, 0.0)
        for _ in range(25):
            qd.q4_density_refit()
    w = qd.blocks[3].up.weight
    r = w.abs().amax(1, keepdim=True)
    err_even = float((round_rows(w, 16) - w).pow(2).mean())
    err_dens = float((nearest_level(w / r, qd.qlev_3_up) * r - w).pow(2).mean())
    lv = qd.qlev_3_up
    g = lv[1:] - lv[:-1]
    print(f"Q4 density: rounding error {err_even:.2e} (even) -> {err_dens:.2e} (learned); gap near zero {float(g[7]):.2f}, at the ends {float(g[[0, -1]].mean()):.2f}")
    assert err_dens <= err_even * 1.0001 and float(g[7]) < float(g[[0, -1]].mean())
    opts = qd.make_optimizers("muon", 8e-3)
    first = None
    for step in range(6):
        with torch.no_grad():
            qd.before_step(x, step + 1, (step + 1) / 8)
        loss, _ = qd.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        first = first or loss.item()
    assert loss.item() < first
    print(f"Q4 density trains: loss {first:.3f} -> {loss.item():.3f}")
    print("loopslot5 OK")
