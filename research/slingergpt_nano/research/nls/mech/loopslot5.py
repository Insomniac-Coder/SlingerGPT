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


def conv_shift(out, weight):
    """arch.Engram's short convolution (nn.Conv1d(C, C, 4, groups=C, padding=3), its first t outputs) as 4 shifted
    multiply-adds (30 Nov, engram_conv_shift): y[t] = sum over j of weight[:, 0, j] x out[t - 3 + j], zeros before the
    start. On the GPU as the routine runs under autocast: 16-bit inputs, 32-bit sums, a 16-bit result."""
    t, lo = out.shape[1], torch.bfloat16 if out.is_cuda else out.dtype
    xp = nn.functional.pad(out.to(lo), (0, 0, 3, 0)).float()   # (b, t + 3, C): 3 zeros in front of the text
    w = weight[:, 0, :].to(lo).float()                        # (C, 4)
    return (w[:, 0] * xp[:, 0:t] + w[:, 1] * xp[:, 1:t + 1] + w[:, 2] * xp[:, 2:t + 2] + w[:, 3] * xp[:, 3:t + 3]).to(lo)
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


# 30 Nov (owner): the owner's 4-bit slots (oslot=True) in place of 4+11. A 16-bit block = 4 slots of 4 bits, one per
# loop version of a weight; each slot on its own is 2:2 (2-bit code, 2-bit multiplier choice) or 3:1 (3-bit code,
# 1-bit multiplier choice); the 4 split bits per block sit in a separate array (5 bits per weight; owner: "stored in a
# separate array"). weight = code value x multiplier. Code values and multipliers are learned, one set per stored matrix
# and loop (olev, P x 18: 2:2 codes 4 | 2:2 multipliers 4 | 3:1 codes 8 | 3:1 multipliers 2), so every weight takes the
# nearest of 32 values. No shared base and nothing held back: each loop's weight is rounded on its own and its precise
# copy moves freely (owner: "not allowed to drift apart" was the problem). CPU check: work/scratch/tools/owner_slot_cpu.py.
OSLOT_C2, OSLOT_C3 = (-1.5, -0.5, 0.5, 1.5), (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)   # starting code values


def carry_source(gate, nl):
    """engram_carry "line" (1 Dec, the helper's definition): per position, the earlier position in its own line (after
    its last line break) with the highest gate, or -1 for none. gate (b, t) float32; nl (b, t) bool, the line-break
    pieces. One cummax: key = gate (0 on line breaks) + 2 x line breaks so far, shifted right by one (strictly
    earlier); a source that is a line break, or none at all, gives -1."""
    key = gate.masked_fill(nl, 0.0) + 2.0 * torch.cumsum(nl.to(gate.dtype), 1)
    key = torch.cat([torch.full_like(key[:, :1], -1.0), key[:, :-1]], 1)
    src = torch.cummax(key, 1).indices - 1
    bad = (src < 0) | nl.gather(1, src.clamp_min(0))
    return torch.where(bad, torch.full_like(src, -1), src)


def oslot_values(prm):   # (P, 18) -> (P, 32): the 16 products of 2:2, then the 16 of 3:1
    c2, m2, c3, m1 = prm[:, :4], prm[:, 4:8], prm[:, 8:16], prm[:, 16:18]
    return torch.cat([(c2.unsqueeze(2) * m2.unsqueeze(1)).flatten(1), (c3.unsqueeze(2) * m1.unsqueeze(1)).flatten(1)], 1)


def oslot_sorted(V):   # (P, 32) -> the values sorted, their places in V, the 31 midpoints between neighbours
    s, order = V.sort(1)
    return s, order, ((s[:, 1:] + s[:, :-1]) / 2).contiguous()


def oslot_nearest(x, V):   # x (P, N), V (P, 32) -> (P, N): each weight's nearest value (index into V)
    s, order, mid = oslot_sorted(V)
    return order.gather(1, torch.searchsorted(mid, x.contiguous()))


def oslot_sums(x, V):
    """Per loop and value of V: the sum of the weights nearest to it and how many there are, (P, 32) each. One search
    and two counts over the weights (30 Nov speed-up: the refit's sums came from ~16 passes with 4-8-way scatters)."""
    P = x.shape[0]
    s, order, mid = oslot_sorted(V)
    flat = (torch.searchsorted(mid, x.contiguous()) + 32 * torch.arange(P, device=x.device).view(-1, 1)).flatten()
    S = torch.bincount(flat, weights=x.flatten(), minlength=32 * P).view(P, 32).to(x.dtype)
    n = torch.bincount(flat, minlength=32 * P).view(P, 32).to(x.dtype)
    return torch.zeros_like(S).scatter_(1, order, S), torch.zeros_like(n).scatter_(1, order, n)


def oslot_refit(x, prm):
    """One refit of one matrix's lists, x (P, N) its precise weights: every weight to its nearest value, then each kind's
    code values (multipliers held), then its multipliers (code values held), by least squares. Never raises the error.
    The least squares need only each value's sum and count: code i's best value is sum_j S_ij m_j / sum_j n_ij m_j^2."""
    return oslot_refit_sums(prm, *oslot_sums(x, oslot_values(prm)))


def oslot_refit_sums(prm, S, n):   # the refit from each value's sum and count, (P, 32) each, in V's order
    out = prm.clone()
    for base, c0, nc, m0, nm in ((0, 0, 4, 4, 4), (16, 8, 8, 16, 2)):
        Sb, nb = S[:, base:base + nc * nm].view(-1, nc, nm), n[:, base:base + nc * nm].view(-1, nc, nm)   # [code, multiplier]
        c, m = out[:, c0:c0 + nc], out[:, m0:m0 + nm]
        num, den = (Sb * m.unsqueeze(1)).sum(2), (nb * m.unsqueeze(1) ** 2).sum(2)
        c = torch.where(den > 0, num / den.clamp_min(1e-30), c)
        num, den = (Sb * c.unsqueeze(2)).sum(1), (nb * c.unsqueeze(2) ** 2).sum(1)
        out[:, c0:c0 + nc], out[:, m0:m0 + nm] = c, torch.where(den > 0, num / den.clamp_min(1e-30), m)
    return out


def oslot_lloyd_sums(lev, S, n):   # oslot_free's refit: each of the 32 values to the average of its weights (empty: kept)
    return torch.where(n > 0, S / n.clamp_min(1), lev)


def oslot_pad(lev):   # a free list of K <= 32 values -> the 32 the search routines take: +inf after them (never nearest)
    K = lev.shape[1]
    return lev if K == 32 else torch.cat([lev, torch.full((lev.shape[0], 32 - K), float("inf"), device=lev.device, dtype=lev.dtype)], 1)


def oslot_free_start(x, K=32):   # x (P, N): oslot_free's starting lists at equal shares of the weights, then 20 Lloyd steps
    a = x[:, :: max(1, x.shape[1] // 200_000)].float()
    lev = torch.quantile(a, (torch.arange(K, device=x.device, dtype=a.dtype) + 0.5) / K, dim=1).T.contiguous()
    for _ in range(20):
        S, n = oslot_sums(x, oslot_pad(lev))
        lev = oslot_lloyd_sums(lev, S[:, :K], n[:, :K])
    return lev


def oslot_start(x):   # x (P, N): starting lists where the weights are (as owner_slot_cpu.py), then 20 refits
    a = x.abs()[:, :: max(1, x.shape[1] // 200_000)].float()
    q = lambda v: torch.quantile(a, torch.tensor(v, device=x.device), dim=1).T            # (P, len(v))
    c2 = torch.tensor(OSLOT_C2, device=x.device).expand(x.shape[0], 4)
    c3 = torch.tensor(OSLOT_C3, device=x.device).expand(x.shape[0], 8)
    prm = torch.cat([c2, q([0.25, 0.5, 0.75, 0.95]) / 1.5, c3, q([0.6, 0.995]) / 3.5], 1)
    for _ in range(20):
        prm = oslot_refit(x, prm)
    return prm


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
        if m.fp4:   # 1 Dec: NVFP4 / MXFP4 in place of the slot; nothing held back
            for k in m.loop_m:
                m._nvfp4(k, P)
            if m.gate4:   # (2 Dec) the 4-bit attention gates with the stored matrices
                m._gate4()
            return next(iter(m.loop_m.values())).is_cuda
        if m.oslot:   # 30 Nov (owner): the owner's 4-bit slots; nothing held back, so no clamp
            gpu = not self.ROUND_EAGER and next(iter(m.loop_m.values())).is_cuda
            for k in m.loop_m:
                m._oslot(k, P, fit, fast=gpu)
            return gpu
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
                 pack16=False, oslot=False, oslot_free=False, loops_own=False, precise=False, engram_rows_once=False, engram_conv_shift=False, engram_conv_once=False,
                 engram_carry=None, nvfp4=False, mxfp4=False, fp4_bwd=False, stream16=False, ns_steps=5, attn8=False, sw_keep=0.0, sw_fast=False, experts_fast4=False, **kw):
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
        # 30 Nov (the owner's Engram tests): with the Engram read in loop 1 only, reader_rate / reader_wd set the one
        # reader's (the Engram's own k, v, qn, kn) rate and decay, in groups of their own (make_optimizers)
        assert reader_rate is None or engram_readers or not engram_loops, "reader_rate needs engram_readers (or the Engram in loop 1 only)"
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
        # engram_rows_once (owner, 30 Nov: "cheaper Engram lookups"): the Engram's table rows (the hashes of the pieces
        # and the rows they pick) are looked up once per forward pass and used by every loop that reads the Engram,
        # instead of once per loop. Each loop keeps its own reader. The same numbers going forward; going back, the
        # table's gradient adds the loops' parts before the one lookup's gradient, not after (a last-bit difference).
        # Off by default: plans without it run the old code.
        self.engram_rows_once = bool(engram_rows_once)
        assert not self.engram_rows_once or (c.engram and self.engram_reads > 1), "engram_rows_once: the Engram in more than one loop"
        # engram_conv_shift (owner, 30 Nov: "cheaper Engram lookups"; timed: the Engram's short convolution was about 15
        # of the 26 ms that reading the Engram in loops 2-4 costs): the convolution (4 steps back along the text, one
        # weight per channel and step) worked out as 4 shifted multiply-adds instead of the GPU's convolution routine.
        # The same sums (in 32-bit, from 16-bit inputs, as the routine does under autocast), in every loop that reads
        # the Engram, loop 1 included. Off by default: plans without it run the old code.
        self.engram_conv_shift = bool(engram_conv_shift)
        assert not self.engram_conv_shift or c.engram, "engram_conv_shift: needs the Engram"
        # engram_conv_once (owner, 30 Nov: "test all of them"; the helper's change 1): loops 2-4 still read the Engram,
        # each with its own reader, but add gate x v without the short convolution (the smoothing step); loop 1 keeps
        # it. The convolution's weights are shared, so the weights are the same. Off by default: plans without it run
        # the old code.
        self.engram_conv_once = bool(engram_conv_once)
        assert not self.engram_conv_once or (c.engram and self.engram_reads > 1), "engram_conv_once: the Engram in more than one loop"
        # engram_carry (1 Dec, the owner: "test idea 2 and let a helper be the judge"; the helper's step B): "line" = at
        # the one Engram read, each position also gets the pre-convolution gate x v of the earlier position in its own
        # line (after the last line break) with the highest gate; a line break is never a source; no source = nothing.
        # A look-back by design (told to the owner). No new weights. Off by default: plans without it run the old code.
        self.engram_carry = engram_carry
        assert engram_carry in (None, "line")
        if engram_carry:
            assert c.engram and self.engram_reads == 1 and not engram_readers and not engram_conv_shift and not engram_rows_once
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(str(Path(__file__).resolve().parents[3] / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
            assert tk.get_vocab_size() == c.vocab, "engram_carry: the 4,096-piece list"
            self.register_buffer("carry_nl", torch.tensor(["\n" in tk.decode([i]) for i in range(c.vocab)]), persistent=False)
        if self.engram_readers:
            assert c.engram and self.engram_reads == self.passes and loop_sched and d_rate, "readers: every loop, loop_sched, d_rate"
            e = self.engram["1"]
            self.eng_read = nn.ModuleList()
            for _ in range(1, self.passes):
                r = nn.Module()
                r.k, r.v, r.qn, r.kn = (copy.deepcopy(m) for m in (e.k, e.v, e.qn, e.kn))
                if loops_own:   # 1 Dec: each loop's reader starts from its own random values (same size), not a copy
                    with torch.no_grad():
                        for lin in (r.k, r.v):
                            lin.weight.copy_(torch.randn_like(lin.weight) * lin.weight.std())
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
        # oslot (owner, 30 Nov): the owner's 4-bit slots (oslot_values above) instead of 4+11; the value tables go unused.
        self.oslot, self._oslot_ready = bool(oslot), {}
        assert not oslot or (slot and wdensity and not exact_share and not pack16), "oslot replaces the wdensity 4+11 slot"
        # oslot_free (1 Dec, the helper's Run 3 fallback): the same 5 bits per weight (4 in the block, 1 in the separate
        # array), but each loop's weight takes the nearest of 32 FREE learned values per matrix and loop (no code x
        # multiplier rule); the refit is one Lloyd step (each value to the average of its weights). Off by default.
        # 1 Dec 04:40: oslot_free = 16 is the true 16-bit design (4 bits per loop, 16 per position, no separate array);
        # true or 32 the 5-bit one. self.oslot_free = the list's length (0: off).
        # loops_own (1 Dec, the owner: "I WANT MY DESIGN TO BE IMPLEMENTED PROPERLY"): each loop's weight is its own
        # number, trained only by that loop: the shared part loop_m is 0 and out of every optimiser group, each loop's
        # difference starts from its own random values (no half-alike start) and is never copied from another loop when
        # loops switch on. With d_wd = the plan's wd it gets the normal decay (towards 0), at d_rate x lr. Off by default.
        self.loops_own = bool(loops_own)
        # nvfp4 (1 Dec, the owner: "find a way to train MXFP4 here" -> NVFP4, the helper's stage 1): the stored
        # matrices are NVFP4 (research/nvfp4_train.py: 4-bit FP4 numbers, an 8-bit multiplier per 16, one 32-bit per
        # matrix and loop) in place of the owner's slot; the forward multiply runs in FP4 (both sides), the backward
        # in 16-bit straight-through. Converted once per update in the rounding step. Off by default.
        # mxfp4 (1 Dec, the owner: "why are you using NVFP4 when I said you use MXFP4" -> "Yes go ahead"): the same, in
        # MXFP4 (research/mxfp4_train.py: FP4 numbers, one power-of-two multiplier per 32, the multiply on Triton's
        # dot_scaled). self.fp4 = the format's module (None: off); weight() stays the plain weight, _layer_w() hands the
        # forward pass the converted form.
        # fp4_bwd (1 Dec, owner: "Yes now" to the backward multiplies in 4-bit): with mxfp4, both backward multiplies
        # in MXFP4 too (mxfp4_train stage 2); a second converted copy of each weight, transposed, made by the rounding.
        self.nvfp4, self.mxfp4, self.fp4_bwd = bool(nvfp4), bool(mxfp4), bool(fp4_bwd)
        # Loss checks (1 Dec, owner: "Check the last 3 and let me know how much loss each causes"), all off by default:
        # stream16 = the running sum through the layers kept in 16-bit (32-bit now); ns_steps = Muon's Newton-Schulz
        # rounds (5); attn8 = 8-bit attention IMITATED (research/attn8.py; slow, for the loss only).
        global NS_STEPS
        self.stream16, NS_STEPS = bool(stream16), int(ns_steps)
        if attn8 == "fp8":   # (1 Dec night, owner's task list) the real 8-bit attention, both passes (attn8_triton)
            import attn8_triton as _a8
        else:
            import attn8 as _a8   # set both ways: several models are built in one process (queues, checks)
        arch.ATTN8 = _a8.attend8 if attn8 else None
        assert not (nvfp4 and mxfp4) and (not fp4_bwd or mxfp4 or nvfp4)   # 1 Dec: NVFP4 stage 2 too
        # sw_keep (1 Dec, owner: "Just add super weights and see whether that restores facts" -> "a small
        # percentage"): with mxfp4 + fp4_bwd, that share of each matrix's largest weights (by size, re-picked every
        # update) kept exact in 16-bit, out of the 4-bit copies (so their blocks' multipliers follow the other weights).
        self.sw_keep = float(sw_keep)
        assert not sw_keep or fp4_bwd
        # sw_fast (1 Dec): the kept weights computed inside the 4-bit multiply (mxfp4_train._mm_sw); off: the slow way
        self.sw_fast = bool(sw_fast)
        assert not sw_fast or sw_keep
        # (2 Dec) the attention gate is allowed: loopslot.run_block multiplies its rows on their own when qkv is 4-bit
        assert not (nvfp4 or mxfp4) or (slot and wdensity and not oslot and not exact_share and not pack16), "fp4 replaces the slot"
        self.fp4 = None
        if nvfp4 or mxfp4:
            import importlib
            self.fp4 = importlib.import_module("nvfp4_train" if nvfp4 else "mxfp4_train")
            loopslot.LINEAR4 = self.fp4.linear
            if nvfp4 and torch.cuda.is_available():   # (1 Dec) tables made before any CUDA-graph recording
                self.fp4.prepare("cuda")
        # gate4 (2 Dec, owner: the attention gate "4-bit like everything else", no shortcuts): each 4-bit layer's gate
        # rows (heads x width) as an NVFP4 matrix of their own, filled with zero rows to GATE_ROWS (the 4-bit
        # multiply's sizes), converted at every rounding with the stored matrices (forward copy and the transposed
        # copy for the input gradient); gfix = converted - precise, so the forward multiply uses the converted rows and
        # the gradient reaches ogate.weight (straight-through, as fix_ does for the stored matrices).
        self.gate4 = bool(self.fp4 is not None and c.attn_gate and slot)
        if self.gate4:
            assert nvfp4 and fp4_bwd, "the 4-bit gate: NVFP4 with both passes in 4-bit"
            for i in self.slot:
                sz, szt = self.fp4.scale_size(GATE_ROWS, c.width), self.fp4.scale_size(c.width, GATE_ROWS)
                self.register_buffer(f"gfix_{i}", torch.zeros(GATE_ROWS, c.width), persistent=False)
                self.register_buffer(f"gq4_{i}", torch.zeros(GATE_ROWS, c.width // 2, dtype=torch.uint8), persistent=False)
                self.register_buffer(f"gs4_{i}", torch.zeros(sz, dtype=torch.uint8), persistent=False)
                self.register_buffer(f"gg4_{i}", torch.zeros(()), persistent=False)
                self.register_buffer(f"gqt4_{i}", torch.zeros(c.width, GATE_ROWS // 2, dtype=torch.uint8), persistent=False)
                self.register_buffer(f"gst4_{i}", torch.zeros(szt, dtype=torch.uint8), persistent=False)
                self.register_buffer(f"ggt4_{i}", torch.zeros(()), persistent=False)
        # experts_fast4 (1 Dec, owner: "go ahead" / "choose New, today's word grouping"): the NVFP4 middle layers'
        # experts through research/nvfp4_experts.py: only each word's chosen experts calculated, blocks of 16 inside
        # one expert (h, the down columns, the backward through the up rows), the weight gradients grouped as today.
        # Their own 4-bit copies of the up rows and down columns (x4*_ buffers) replace the cuBLAS ones (q4_ ...).
        self.experts_fast4 = bool(experts_fast4)
        assert not experts_fast4 or (nvfp4 and fp4_bwd and c.experts), "experts_fast4: NVFP4, both passes, experts"
        loopslot.FAST4 = experts_fast4 or False   # set both ways (several models in one process); "own_words": a check
        assert not loops_own or (slot and (oslot or self.fp4)), "loops_own: the owner's slot (or fp4)"
        self.oslot_free = 32 if oslot_free is True else int(oslot_free or 0)
        assert self.oslot_free in (0, 16, 32) and (not self.oslot_free or oslot), "oslot_free: 16 or 32 values, a kind of oslot"
        # precise (29 Nov, the no-rounding run): every loop's weight is the shared weight plus that loop's difference,
        # m + d, with no rounding and no cap, in training (round_from >= 1), scoring and after the every-5% statistics.
        self.precise = bool(precise)
        assert not precise or (slot and round_from >= 1 and not pack16), "precise: slot mode, round_from >= 1"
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
            if oslot:   # the owner's slot lists (all 0 = not set yet: set from the weights at the first rounding)
                self.register_buffer(f"olev_{key}", torch.zeros(self.passes, self.oslot_free or 18))
            if mxfp4:   # each loop's matrix in MXFP4 as the multiply reads it (set by every rounding; not saved)
                import mxfp4_train
                kp = mxfp4_train.padded(m.shape[1])
                self.register_buffer(f"q4_{key}", torch.zeros(self.passes, m.shape[0], kp // 2, dtype=torch.uint8), persistent=False)
                self.register_buffer(f"s4_{key}", torch.zeros(self.passes, m.shape[0], kp // 32, dtype=torch.uint8), persistent=False)
                if sw_keep:   # the kept weights: rows, columns, exact values (set by every rounding; not saved)
                    nk = max(1, round(sw_keep * m.numel()))
                    self.register_buffer(f"swr_{key}", torch.zeros(self.passes, nk, dtype=torch.long), persistent=False)
                    self.register_buffer(f"swc_{key}", torch.zeros(self.passes, nk, dtype=torch.long), persistent=False)
                    self.register_buffer(f"swv_{key}", torch.zeros(self.passes, nk), persistent=False)
                    if sw_fast:   # the same, packed for the fast way (mxfp4_train.sw_pack)
                        self.register_buffer(f"swi_{key}", torch.zeros(self.passes, mxfp4_train.sw_pack_len(nk, *m.shape), dtype=torch.int32), persistent=False)
                        self.register_buffer(f"swf_{key}", torch.zeros(self.passes, 2 * nk), persistent=False)
                if fp4_bwd:   # the transposed copy (blocks along the output side) for the input-gradient multiply
                    np_ = mxfp4_train.padded(m.shape[0])
                    self.register_buffer(f"qt4_{key}", torch.zeros(self.passes, m.shape[1], np_ // 2, dtype=torch.uint8), persistent=False)
                    self.register_buffer(f"st4_{key}", torch.zeros(self.passes, m.shape[1], np_ // 32, dtype=torch.uint8), persistent=False)
            if nvfp4:   # each loop's matrix in NVFP4 as the FP4 multiply reads it (set by every rounding; not saved)
                import nvfp4_train
                self.register_buffer(f"q4_{key}", torch.zeros(self.passes, m.shape[0], m.shape[1] // 2, dtype=torch.uint8), persistent=False)
                self.register_buffer(f"s4_{key}", torch.zeros(self.passes, nvfp4_train.scale_size(*m.shape), dtype=torch.uint8), persistent=False)
                self.register_buffer(f"g4_{key}", torch.zeros(self.passes), persistent=False)
                if fp4_bwd:   # the transposed copy (blocks of 16 along the output side) for the input-gradient multiply
                    self.register_buffer(f"qt4_{key}", torch.zeros(self.passes, m.shape[1], m.shape[0] // 2, dtype=torch.uint8), persistent=False)
                    self.register_buffer(f"st4_{key}", torch.zeros(self.passes, nvfp4_train.scale_size(m.shape[1], m.shape[0]), dtype=torch.uint8), persistent=False)
                    self.register_buffer(f"gt4_{key}", torch.zeros(self.passes), persistent=False)
            if self.experts_fast4 and key.split("_", 1)[1] in ("up", "down"):   # the experts' own 4-bit copies
                E_, up_ = c.experts, key.endswith("_up")
                W_, F_ = (m.shape[1], m.shape[0] // (2 * E_)) if up_ else (m.shape[0], m.shape[1] // E_)
                H_ = -(-F_ // 16) * 16
                shapes = (((E_, 2 * H_, W_ // 2), (E_, 2 * H_, W_ // 16), (E_, W_, H_), (E_, W_, 2 * H_ // 16)) if up_
                          else ((E_, W_, H_ // 2), (E_, W_, H_ // 16), (E_, H_, W_ // 2), (E_, H_, W_ // 16)))
                for name, sh in zip(("x4q", "x4s", "x4tq", "x4ts"), shapes):
                    self.register_buffer(f"{name}_{key}", torch.zeros(self.passes, *sh, dtype=torch.uint8), persistent=False)
                self.register_buffer(f"x4g_{key}", torch.zeros(self.passes), persistent=False)
                self.register_buffer(f"x4tg_{key}", torch.zeros(self.passes), persistent=False)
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
            if loops_own:   # 1 Dec (owner): each loop's weight is its own, from its own random start (the block's
                size = m.detach().std()   # starting size); the shared part is 0 and never trained (see _make_optimizers)
                for p in range(self.passes):
                    self.loop_d[f"{key}_{p}"].data = torch.randn_like(m) * size
                m.data.zero_()
                m.requires_grad_(False)
            elif start < 1.0:   # half-alike start: every loop step = sqrt(h) x shared start + sqrt(1 - h) x a start of its own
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
        if not self.precise:   # (precise: the fix buffers stay 0)
            self.snap_all(fit=False, clamp=False)

    # ---- the slot: all rounding once per update, outside the compiled forward pass ----
    @torch.no_grad()
    def snap_all(self, fit, clamp=True):
        if self._fast is not None:
            self._fast.sync_alphas()
        stats = {"err": 0.0, "energy": 0.0, "edge": 0, "n": 0}
        if self.gate4:   # (2 Dec) the 4-bit attention gates with the stored matrices (as FastWSnap)
            self._gate4()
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
        if self.fp4:   # NVFP4 / MXFP4; "end levels" not counted
            T, q = self._nvfp4(key, len(ds))
            stats["err"] += float((q - T).pow(2).sum())
            stats["energy"] += float(T.pow(2).sum())
            stats["n"] += q.numel()
            return
        if self.oslot:   # the owner's 4-bit slots; "end levels" here = stored at the biggest value (either sign)
            T, q = self._oslot(key, len(ds), fit)
            stats["err"] += float((q - T).pow(2).sum())
            stats["energy"] += float(T.pow(2).sum())
            top = oslot_values(getattr(self, f"olev_{key}")[:len(ds)]).abs().amax(1).view(-1, 1, 1)
            stats["edge"] += int((q.abs() >= top * 0.999).sum())
            stats["n"] += q.numel()
            return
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

    @torch.no_grad()
    def _oslot(self, key, P, fit, fast=False):
        """The owner's 4-bit slots for one stored matrix's first P loops: lists set from the weights the first time,
        one refit on fit, each weight to its nearest of the 32 values; fix = stored - precise and the 16-bit weights the
        forward pass uses (w16 = m + d + fix). Nothing is held back. Returns (precise, stored); with fast (the GPU
        while training: research/oslot_round.py's Triton routines, the same weights) it returns nothing."""
        m = self.loop_m[key].data
        ds = [self.loop_d[f"{key}_{p}"].data for p in range(P)]
        lev = getattr(self, f"olev_{key}")
        free = self.oslot_free   # 1 Dec: the 32 (or 16) values are the list itself, refitted by one Lloyd step
        values = oslot_pad if free else oslot_values
        refit_sums = (lambda lv, S, n: oslot_lloyd_sums(lv, S[:, :free], n[:, :free])) if free else oslot_refit_sums
        if self._oslot_ready.get(key, 0) < P:   # once per loop count (30 Nov speed-up: not a GPU wait every step)
            new = ~lev[:P].any(1)                # loops whose lists are not set yet (all 0)
            if bool(new.any()):
                x0 = torch.stack([m + d for d in ds]).float().flatten(1)[new]
                lev[:P][new] = oslot_free_start(x0, free) if free else oslot_start(x0)
            self._oslot_ready[key] = P
        if fast:
            import oslot_round   # Triton: GPU only
            if fit:   # each value's sum and count by sorted place, put back in the lists' own order
                s, order, _ = oslot_sorted(values(lev[:P]))
                S, n = oslot_round.sums(m, ds, s.contiguous())
                lev[:P].copy_(refit_sums(lev[:P], torch.zeros_like(S).scatter_(1, order, S), torch.zeros_like(n).scatter_(1, order, n)))
            oslot_round.store(m, ds, oslot_sorted(values(lev[:P]))[0].contiguous(), getattr(self, f"fix_{key}"), getattr(self, f"w16_{key}"))
            return None
        T = torch.stack([m + d for d in ds]).float()   # (P, R, C)
        x = T.flatten(1)
        if fit:
            lev[:P].copy_(refit_sums(lev[:P], *oslot_sums(x, values(lev[:P]))))
        s, _, mid = oslot_sorted(values(lev[:P]))
        q = s.gather(1, torch.searchsorted(mid, x)).view_as(T)   # each weight's nearest of its loop's 32 values
        fix = q - T
        getattr(self, f"fix_{key}")[:P].copy_(fix)
        getattr(self, f"w16_{key}")[:P].copy_(T + fix)
        return T, q

    @torch.no_grad()
    def _nvfp4(self, key, P):
        """NVFP4 for one stored matrix's first P loops: each loop's precise weight converted (its own 32-bit
        multiplier); the FP4 form for the forward multiply (q4, s4, g4), fix = converted - precise and w16 = the
        converted weight in 16-bit (the backward pass's weight). Returns (precise, converted). On the CPU (plan checks
        only: no Triton there) the precise weights stand in."""
        m = self.loop_m[key].data
        T = torch.stack([m + self.loop_d[f"{key}_{p}"].data for p in range(P)]).float()   # (P, R, C)
        if not T.is_cuda:
            getattr(self, f"fix_{key}")[:P].zero_()
            getattr(self, f"w16_{key}")[:P].copy_(T)
            return T, T
        if self.experts_fast4 and key.split("_", 1)[1] in ("up", "down"):   # the experts' own copies instead
            import nvfp4_experts
            copies, deq = (nvfp4_experts.up_copies if key.endswith("_up") else nvfp4_experts.down_copies)(T, self.c.experts)
            for name, t in zip(("x4q", "x4s", "x4g", "x4tq", "x4ts", "x4tg"), copies):
                getattr(self, f"{name}_{key}")[:P].copy_(t)
            getattr(self, f"fix_{key}")[:P].copy_(deq - T)
            getattr(self, f"w16_{key}")[:P].copy_(deq)
            return T, deq
        T_all = T
        if self.sw_keep:   # super weights: the largest share kept exact, taken out of the 4-bit copies
            C_ = T.shape[2]
            idx = T.abs().flatten(1).topk(getattr(self, f"swv_{key}").shape[1], dim=1).indices      # (P, nk)
            vals = T.flatten(1).gather(1, idx)
            getattr(self, f"swr_{key}")[:P].copy_(idx // C_)
            getattr(self, f"swc_{key}")[:P].copy_(idx % C_)
            getattr(self, f"swv_{key}")[:P].copy_(vals)
            if self.sw_fast:   # all P copies packed at once
                si_, sf_ = self.fp4.sw_pack(idx // C_, idx % C_, vals, T.shape[1], C_)
                getattr(self, f"swi_{key}")[:P].copy_(si_)
                getattr(self, f"swf_{key}")[:P].copy_(sf_)
            T = T.flatten(1).scatter(1, idx, 0.0).view_as(T)
        deq = torch.empty_like(T)
        for name, t in zip(("q4", "s4", "g4"), self.fp4.quant(T, deq=deq)):   # MXFP4: no g4 (no matrix multiplier)
            getattr(self, f"{name}_{key}")[:P].copy_(t)
        if self.fp4_bwd:
            for name, t in zip(("qt4", "st4", "gt4"), self.fp4.quant(T.transpose(1, 2).contiguous())):   # MXFP4: no gt4
                getattr(self, f"{name}_{key}")[:P].copy_(t)
        if self.sw_keep:   # the weights in use: 4-bit everywhere but the kept ones, which are exact
            deq = deq.flatten(1).scatter(1, idx, vals).view_as(deq)
            T = T_all
        getattr(self, f"fix_{key}")[:P].copy_(deq - T)
        getattr(self, f"w16_{key}")[:P].copy_(deq)
        return T, deq

    def weight(self, g, n, p):
        if self.mode != "slot":
            return super().weight(g, n, p)
        m, d = self.loop_m[f"{g}_{n}"], self.loop_d[f"{g}_{n}_{p}"]
        if self._use_stored:
            w = _Stored.apply(m, d, getattr(self, f"w16_{g}_{n}")[p])
        else:
            w = m + d + getattr(self, f"fix_{g}_{n}")[p]   # = the stored weight
        return w

    @torch.no_grad()
    def _gate4(self):
        """gate4 (see __init__): every 4-bit layer's gate rows, filled with zero rows to GATE_ROWS, in NVFP4: the
        forward copy (gq4, gs4, gg4), the transposed copy for the input gradient (gqt4, gst4, ggt4) and gfix. On the
        CPU (plan checks, no Triton) nothing: run_block uses the precise gate there, as for the stored matrices."""
        for i in self.slot:
            w = self.blocks[i].ogate.weight.data
            if not w.is_cuda:
                return
            T = torch.cat([w.float(), w.new_zeros(GATE_ROWS - w.shape[0], w.shape[1], dtype=torch.float32)])
            deq = torch.empty_like(T)
            for name, t in zip(("gq4", "gs4", "gg4"), self.fp4.quant(T, deq=deq)):
                getattr(self, f"{name}_{i}").copy_(t)
            for name, t in zip(("gqt4", "gst4", "ggt4"), self.fp4.quant(T.t().contiguous())):
                getattr(self, f"{name}_{i}").copy_(t)
            getattr(self, f"gfix_{i}").copy_(deq - T)

    def _gate_w(self, i):
        """Layer i's gate as run_block multiplies it: (the padded rows + gfix = the converted value, carrying the
        gradient to ogate.weight, then the NVFP4 forms), as _layer_w hands over a stored matrix."""
        w = self.blocks[i].ogate.weight
        pad = torch.cat([w, w.new_zeros(GATE_ROWS - w.shape[0], w.shape[1])]) + getattr(self, f"gfix_{i}")
        return (pad, *(getattr(self, f"{name}_{i}") for name in ("gq4", "gs4", "gg4", "gqt4", "gst4", "ggt4")))

    def _layer_w(self, g, n, p):
        """The weight run_block multiplies with: weight(), or with NVFP4 / MXFP4 on the GPU the tuple (weight, its
        converted form) the FP4 multiply reads; the weight carries the gradient (straight-through). 1 Dec: weight()
        itself returned the tuple at first, which crashed probe() (every-5% statistics) 4 min into the NVFP4 run."""
        w = self.weight(g, n, p)
        if not (self.fp4 and w.is_cuda):
            return w
        k = f"{g}_{n}"
        if self.experts_fast4 and n in ("up", "down"):   # (weight, the experts' own 6 copies): loopslot._experts_fast4
            return (w, *(getattr(self, f"{name}_{k}")[p] for name in ("x4q", "x4s", "x4g", "x4tq", "x4ts", "x4tg")))
        names = (("q4", "s4", "g4", "qt4", "st4", "gt4") if self.fp4_bwd else ("q4", "s4", "g4")) if self.nvfp4 else \
            ("q4", "s4", "qt4", "st4") if self.fp4_bwd else ("q4", "s4")
        if self.sw_keep:
            names = names + (("swi", "swf") if self.sw_fast else ("swr", "swc", "swv"))
        return (w, *(getattr(self, f"{name}_{k}")[p] for name in names))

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
            S = getattr(self.c, "shared_experts", 0)   # (2 Dec) shared experts take no part in the balance
            move = EXPERT_BIAS_STEP * torch.sign(load[:, S:].mean(1, keepdim=True) - load)
            if S:
                move[:, :S] = 0
            torch._foreach_add_([blk.expert_bias for blk in self.blocks], list(move.unbind(0)))
            torch._foreach_zero_(loads)
        if self.grow:   # round_on_only: copy after rounding, so the copies equal the rounded loops (as rounding all 4)
            self._grow_to(share, copy=not self.loops_own and not (self.round_on_only and self.rounding))   # loops_own: never copied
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
        if self.grow and self.round_on_only and not self.loops_own:   # loops_own (1 Dec): never copied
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
            if self.precise:   # 29 Nov: scoring uses the precise weights, m + d (fix 0)
                for key in self.loop_m:
                    getattr(self, f"fix_{key}").zero_()
            elif self.grow and self.round_on_only:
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

    def _engram_read(self, x, idx, p, rows=None):
        """The Engram in front of block A in loop p: arch.Engram.forward with loop p's reader (the table and the short
        convolution are shared by all loops). rows: the table rows already looked up this pass (engram_rows_once)."""
        e = self.engram["1"]
        if self.engram_carry and p == 0:   # 1 Dec: arch.Engram.forward plus the carry (idea 2), the one read
            assert self.doc_end is None, "engram_carry: no document masks"
            rows = e.table(e.rows(idx)).flatten(2) if rows is None else rows
            k, v = e.k(rows), e.v(rows)
            gate = torch.sigmoid((e.qn(x) * e.kn(k)).sum(-1, keepdim=True) / math.sqrt(x.shape[-1]))
            out = gate * v
            full = out + e.conv(out.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
            src = carry_source(gate[..., 0].float(), self.carry_nl[idx])
            carry = out.gather(1, src.clamp_min(0).unsqueeze(-1).expand_as(out)) * (src >= 0).unsqueeze(-1).to(out.dtype)
            return x + full + carry
        plain = self.engram_conv_once and p > 0   # 30 Nov: loops 2-4 without the smoothing step
        if rows is None:
            if (not self.engram_readers or p == 0) and not self.engram_conv_shift and not plain:
                return e(x, idx)
            rows = e.table(e.rows(idx)).flatten(2)
        r = self.eng_read[p - 1] if self.engram_readers and p > 0 else e   # as arch.Engram.forward, with this reader
        k, v = r.k(rows), r.v(rows)
        gate = torch.sigmoid((r.qn(x) * r.kn(k)).sum(-1, keepdim=True) / math.sqrt(x.shape[-1]))
        out = gate * v
        if plain:
            return x + out
        if self.engram_conv_shift:
            out = out + conv_shift(out, e.conv.weight)
        else:
            out = out + e.conv(out.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        return x + out

    def _grow_features(self, idx):   # loopslot.Model.features, skipping loops not on yet and fading new ones in
        b, t = idx.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            if self.stream16 and x.is_cuda:   # 1 Dec: the running sum in 16-bit from the start (GPU: autocast handles the mixed types)
                x = x.to(torch.bfloat16)
            if self.places is not None:
                x = x + self.places(torch.arange(t, device=idx.device))
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            masks = self._masks if self._masks is not None else self._attention_masks(idx)   # (None: called directly)
            rows = None   # the Engram's table rows, looked up once if engram_rows_once
            for i, blk in enumerate(self.blocks):
                if i not in self.slot:
                    x = blk(x, cos, sin, mask=masks.get(blk.window))
                    if self.stream16 and x.is_cuda:
                        x = x.to(torch.bfloat16)
                    continue
                g, p = self.slot[i]
                if p >= self.loops_on:
                    continue
                if g == 0 and self.c.engram and p < self.engram_reads:   # Engram in front of block A (26 Nov: first n loops)
                    if self.engram_rows_once and rows is None:   # 30 Nov: the table rows once for every loop
                        rows = self.engram["1"].table(self.engram["1"].rows(idx)).flatten(2)
                    if p == 0:
                        x = self._engram_read(x, idx, 0, rows)
                        xin = x
                    else:   # later loops: inside the faded part, so it fades in with its loop
                        xin = self._engram_read(x, idx, p, rows)   # 27 Nov: with loop p's own reader if engram_readers
                else:
                    xin = x
                W = {n: self._layer_w(g, n, p) for n in NAMES}
                if self.gate4 and isinstance(W["qkv"], tuple):   # (2 Dec) the gate's own 4-bit rows
                    W["ogate"] = self._gate_w(i)
                y = run_block(blk, self.c, xin, cos, sin, W, mask=masks.get(blk.window))
                x = y if p == 0 else x + self.grow_fade[p].to(x.dtype) * (y - x)
                if self.stream16 and x.is_cuda:
                    x = x.to(torch.bfloat16)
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
        opts = self._make_optimizers_all(kind, lr)
        if self.loops_own:   # 1 Dec: the shared part stays 0: out of every group (a zero matrix must not reach Muon)
            mid = {id(q) for q in self.loop_m.values()}
            for o in opts:
                for g in o.param_groups:
                    g["params"] = [q for q in g["params"] if id(q) not in mid]
        return opts

    def _make_optimizers_all(self, kind, lr):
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
                elif self.reader_rate is not None and self.c.engram:
                    # 30 Nov (the owner's Engram tests): the Engram read in loop 1 only, so one reader (the Engram's own
                    # k, v, qn, kn). It keeps the readers' rate and decay, as loop 1's reader has with engram_readers:
                    # k and v in a Muon group of their own, qn and kn in an AdamW group of their own (no decay). Without
                    # this they would learn as main matrices (k, v) and small weights (qn, kn).
                    e = self.engram["1"]
                    one, scales = [e.k.weight, e.v.weight], [e.qn.weight, e.kn.weight]
                    oid, sid = {id(q) for q in one}, {id(q) for q in scales}
                    muon.param_groups[0]["params"] = [q for q in muon.param_groups[0]["params"] if id(q) not in oid]
                    muon.add_param_group({"params": one, "lr": lr * self.reader_rate, "fixed_wd": True,
                                          "weight_decay": self.reader_wd if self.reader_wd is not None else extra.get("weight_decay", 0.0)})
                    muon.param_groups[-1]["base_lr"] = lr * self.reader_rate
                    adam = opts[-1]
                    for g in adam.param_groups:
                        g["params"] = [q for q in g["params"] if id(q) not in sid]
                    adam.add_param_group({"params": scales, "lr": lr * self.reader_rate, "weight_decay": 0.0})
                    adam.param_groups[-1]["base_lr"] = lr * self.reader_rate
        return opts

    def probe(self):
        if self.mode != "slot":
            return super().probe()
        if self.precise:   # 29 Nov: nothing is rounded; the likeness is that of the precise weights (fix 0)
            for key in self.loop_m:
                getattr(self, f"fix_{key}").zero_()
        else:
            s = self.snap_all(fit=False, clamp=False)   # (the statistics, like the rounding, cover the loops that are on)
        on = self._loops_rounded()
        mats = [[self.weight(g, n, p).detach() for p in range(on)] for g in range(self.stored) for n in NAMES]
        # how alike the loops in use are (a single loop has nothing to be compared with: 1)
        alike = 1.0 if on == 1 else sum(loopslot.likeness(m) * m[0].numel() for m in mats) / sum(m[0].numel() for m in mats)
        out = {"likeness": round(alike, 4)}
        if self.precise:
            return out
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




NS_STEPS = 5   # Newton-Schulz rounds (Model ns_steps; 5 = torch's Muon)


def _ns_batched(G, steps=None, eps=1e-7, coeffs=(3.4445, -4.7750, 2.0315)):
    """torch.optim._muon._zeropower_via_newtonschulz for a stack (n, rows, cols) of same-shape matrices."""
    steps = NS_STEPS if steps is None else steps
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
GATE_ROWS = 32            # gate4: the gate's rows (one per head) filled with zero rows to this many (4-bit multiply sizes)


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
