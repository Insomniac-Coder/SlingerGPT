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
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base  # noqa: E402
import loopslot  # noqa: E402
from loopslot import NAMES, round_rows, run_block  # noqa: E402

SHARED_STEP = {2: 1.596, 4: 0.996}   # best even spacing for 2 / 4 levels on a bell-shaped row, in row sizes (RMS)
START = {4: 0.25, 8: 0.17, 11: 0.12, 13: 0.10, 16: 0.08}   # first private step in row sizes; re-measured from then on


def nearest_level(x, lev):
    """Each number of x rounded to the nearest value of the sorted 1-D tensor lev."""
    return lev[torch.bucketize(x, (lev[1:] + lev[:-1]) / 2)]


def snap(m, ds, alpha, lb, lm, sized=False, levels=None):
    """m (rows, cols): shared shadow weight; ds: the 4 shadow differences; alpha (4,) or (4, rows): private step of each
    loop step (per matrix or per row) in row sizes; levels: private levels in step units (None = evenly spaced).
    Returns the 4 stored weights q (4, rows, cols), the shared value, the private codes (in step units), the size, the
    row size."""
    T = torch.stack([m + d for d in ds])
    rms = T.mean(0).pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    unit = alpha.view(4, -1, 1) * rms
    half = (lm - 1) / 2
    lev = None if levels is None else torch.tensor(levels, dtype=T.dtype, device=T.device)

    def private(shared, size=1.0):   # leftover-first: each code rounds what the shared value left over
        if lev is None:
            code = torch.clamp(torch.round((T - shared) / (unit * size) + half), 0, lm - 1) - half
        else:
            code = nearest_level((T - shared) / (unit * size), lev)
        return shared + code * unit * size, code

    if lb <= 4:      # a small shared part: try every shared value, keep the one with the smallest total error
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


class Model(loopslot.Model):
    def __init__(self, c, mode="own", bits=None, shared=16, private=8, sized=False, start=1.0, every=10, clamp=True,
                 d_rate=None, fast=True, cut=None, per_row=False, levels=None, **kw):
        slot = mode == "slot"
        if slot:
            assert shared * private ** 4 * (4 if sized else 1) <= 65536, "does not fit one 16-bit slot"
            kw.setdefault("like", 0.5)   # unused: only lets the parent build loop_m / loop_d as in mode 'pulled'
        super().__init__(c, mode="pulled" if slot else mode, **kw)
        self.bits, self.lb, self.lm, self.sized, self.every, self.d_rate, self.clamp = bits, shared, private, sized, every, d_rate, clamp
        self.use_fast, self._fast = fast and not sized, None
        assert levels is None or (len(levels) == private and list(levels) == sorted(levels) and not sized)
        assert (cut is None or 0 < cut < 0.5) and not (per_row and sized) and not (per_row and cut)
        self.cut, self.per_row = cut, per_row
        self.levels = None if levels is None else [float(v) for v in levels]
        # how far a shadow may drift, in step units: half a step beyond the last level
        self.reach_units = private / 2 if levels is None else self.levels[-1] + (self.levels[-1] - self.levels[-2]) / 2
        self.top_level = (private - 1) / 2 if levels is None else self.levels[-1]
        if not slot:
            return
        self.mode = "slot"
        for key, m in self.loop_m.items():
            self.register_buffer(f"fix_{key}", torch.zeros(self.passes, *m.shape))     # stored weight minus shadow weight
            shape = (self.passes, m.shape[0]) if per_row else (self.passes,)
            self.register_buffer(f"alpha_{key}", torch.full(shape, START[private]))
            if start < 1.0:   # half-alike start: every loop step = sqrt(h) x shared start + sqrt(1 - h) x a start of its own
                size = m.detach().std()
                m.data *= math.sqrt(start)
                for p in range(self.passes):
                    self.loop_d[f"{key}_{p}"].data = torch.randn_like(m) * size * math.sqrt(1 - start)
        self.snap_all(fit=False, clamp=False)

    # ---- the slot: all rounding once per update, outside the compiled forward pass ----
    @torch.no_grad()
    def snap_all(self, fit, clamp=True):
        if self._fast is not None:
            self._fast.sync_alphas()
        stats = {"err": 0.0, "energy": 0.0, "edge": 0, "n": 0}
        for key, m in self.loop_m.items():
            ds = [self.loop_d[f"{key}_{p}"] for p in range(self.passes)]
            alpha = getattr(self, f"alpha_{key}")
            q, shared, code, size, rms = snap(m.data, [d.data for d in ds], alpha, self.lb, self.lm, self.sized, self.levels)
            T = torch.stack([m.data + d.data for d in ds])
            if fit:   # least-squares step for the codes in use (x reach), blended half and half with the old one
                r, u = (T - shared) / rms, code * size
                if self.per_row:
                    num, den = (r * u).sum(2), u.pow(2).sum(2)
                else:
                    num, den = (r * u).flatten(1).sum(1), u.pow(2).flatten(1).sum(1)
                new = torch.where(den > 0, num / den.clamp_min(1e-12), alpha)
                if self.cut:   # suggestion 1: the step at which only `cut` of the leftovers lies beyond the last level
                    new = torch.quantile(r.abs().flatten(1), 1 - self.cut, dim=1) / self.top_level
                alpha.copy_(0.5 * alpha + 0.5 * new)
                q, shared, code, size, rms = snap(m.data, [d.data for d in ds], alpha, self.lb, self.lm, self.sized, self.levels)
            if clamp:  # reach clamp: a shadow weight may not drift beyond the last private level (+ half a step)
                reach = self.reach_units * alpha.view(self.passes, -1, 1) * rms * (8.0 if self.sized else 1.0)
                for p, d in enumerate(ds):
                    d.data.copy_(torch.minimum(torch.maximum(T[p], shared - reach[p]), shared + reach[p]) - m.data)
                T = torch.stack([m.data + d.data for d in ds])
            getattr(self, f"fix_{key}").copy_(q - T)
            stats["err"] += float((q - T).pow(2).sum())
            stats["energy"] += float(T.pow(2).sum())
            top = (self.lm - 1) / 2 if self.levels is None else self.levels[-1]
            stats["edge"] += int((code.abs() >= top - 1e-6).sum())
            stats["n"] += code.numel()
        if self._fast is not None and fit:   # keep the fast path's step table in step with a slow refit
            self._fast.load_alphas()
        return stats

    def weight(self, g, n, p):
        if self.mode != "slot":
            return super().weight(g, n, p)
        return self.loop_m[f"{g}_{n}"] + self.loop_d[f"{g}_{n}_{p}"] + getattr(self, f"fix_{g}_{n}")[p]   # = the stored weight

    def before_step(self, idx, step, share):
        if self.mode != "slot":
            return super().before_step(idx, step, share)
        fit = step > 0 and step % self.every == 0 and share < 0.9   # no refit on the harness's warm-up passes at step 0
        if self.use_fast:
            if self._fast is None:
                self._fast = FastSnap(self)
            self._fast(fit=fit, clamp=self.clamp)
        else:
            self.snap_all(fit=fit, clamp=self.clamp)

    def train(self, mode=True):   # scoring (eval) always sees exactly the stored weights of the current shadows
        super().train(mode)
        if not mode and getattr(self, "mode", None) == "slot":
            self.snap_all(fit=False, clamp=False)
        return self

    def features(self, idx, patch=1):
        if self.mode != "own" or not self.bits:
            return super().features(idx, patch)
        b, t = idx.shape   # Q4: own layers, the 8 middle ones rounded to 2^bits even steps per row
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.tokens(idx)
            cos, sin = self.cos[:t].to(x.dtype), self.sin[:t].to(x.dtype)
            for i, blk in enumerate(self.blocks):
                if i in self.slot:
                    x = run_block(blk, self.c, x, cos, sin, {n: round_rows(getattr(blk, n).weight, 2 ** self.bits) for n in NAMES})
                else:
                    x = blk(x, cos, sin)
            return self.norm(x).to(torch.bfloat16)

    def make_optimizers(self, kind, lr):
        opts = super().make_optimizers(kind, lr)
        if self.d_rate and kind == "muon":   # the differences get their own (lower) rate under the same Muon rule
            muon = opts[0]
            ds = list(self.loop_d.values())
            ids = {id(p) for p in ds}
            muon.param_groups[0]["params"] = [p for p in muon.param_groups[0]["params"] if id(p) not in ids]
            muon.add_param_group({"params": ds, "lr": lr * self.d_rate})
            muon.param_groups[-1]["base_lr"] = lr * self.d_rate
        return opts

    def probe(self):
        if self.mode != "slot":
            return super().probe()
        s = self.snap_all(fit=False, clamp=False)
        mats = [[self.weight(g, n, p).detach() for p in range(self.passes)] for g in range(self.stored) for n in NAMES]
        out = {"likeness": round(sum(loopslot.likeness(m) * m[0].numel() for m in mats) / sum(m[0].numel() for m in mats), 4)}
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


if __name__ == "__main__":   # CPU checks for the four suggestions
    import time
    torch.set_num_threads(4)
    kw = dict(vocab=512, rope=True, qknorm=True, swiglu=True, layers=10, modern=False)
    x = torch.randint(0, 512, (4, 65))
    LEV = [-5, -3, -1.75, -1, -0.5, 0, 0.5, 1, 1.75, 3, 5]
    arms = {"T411 as tested": dict(shared=4, private=11, start=0.5, every=1),
            "1 cut 2.5%": dict(shared=4, private=11, start=0.5, every=1, cut=0.025),
            "2 per row": dict(shared=4, private=11, start=0.5, every=1, per_row=True),
            "3 uneven levels": dict(shared=4, private=11, start=0.5, every=1, levels=LEV),
            "4 two x 13": dict(shared=2, private=13, start=0.5, every=1)}
    for name, a in arms.items():
        torch.manual_seed(1)
        m = base.make(Model, "1m", device="cpu", mode="slot", **a, **kw)
        # fast and slow rounding store the same weights (no fit, no clamp), from random shadows
        with torch.no_grad():
            for d in m.loop_d.values():
                d.normal_(0, 0.01)
        m.snap_all(fit=False, clamp=False)
        slow = {k: getattr(m, f"fix_{k}").clone() for k in m.loop_m}
        FastSnap(m)(fit=False, clamp=False)
        assert all(torch.allclose(slow[k], getattr(m, f"fix_{k}"), atol=1e-6) for k in m.loop_m), name
        # every stored code is one of the allowed levels
        key = "0_up"
        q, shared, code, size, rms = snap(m.loop_m[key].data, [m.loop_d[f"{key}_{p}"].data for p in range(4)],
                                          getattr(m, f"alpha_{key}"), m.lb, m.lm, m.sized, m.levels)
        allowed = torch.tensor(m.levels) if m.levels else torch.arange(m.lm) - (m.lm - 1) / 2
        assert torch.isin(code, allowed).all(), name
        assert m.lb * m.lm ** 4 <= 65536
        # suggestion 1: after a refit only about `cut` of the leftovers lies beyond the last level
        if a.get("cut"):
            for _ in range(30):   # the half-old / half-new blend converges in a few dozen refits
                m.snap_all(fit=True, clamp=False)
            T = torch.stack([m.loop_m[key].data + m.loop_d[f"{key}_{p}"].data for p in range(4)])
            q, shared, code, size, rms = snap(m.loop_m[key].data, [m.loop_d[f"{key}_{p}"].data for p in range(4)],
                                              getattr(m, f"alpha_{key}"), m.lb, m.lm, m.sized, m.levels)
            beyond = (((T - shared) / (getattr(m, f"alpha_{key}").view(4, 1, 1) * rms)).abs() > m.top_level).float().mean()
            assert float(beyond) < 0.05, (name, float(beyond))
            print(f"   cut check: {float(beyond):.3f} of leftovers beyond the last level after refits")
        # per-row steps: one per row and loop step, and they differ between rows after training
        opts = m.make_optimizers("muon", 8e-3)
        first, t0 = None, time.time()
        for step in range(8):
            with torch.no_grad():
                m.before_step(x, step, step / 8)
            loss, _ = m.loss(x[:, :-1], x[:, 1:])
            loss.backward()
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            first = first or loss.item()
        m.eval()
        if a.get("per_row"):
            al = getattr(m, f"alpha_{key}")
            assert al.shape == (4, m.loop_m[key].shape[0]) and float(al.std()) > 0, name
        stored = snap(m.loop_m["1_qkv"].data, [m.loop_d[f"1_qkv_{p}"].data for p in range(4)], getattr(m, "alpha_1_qkv"),
                      m.lb, m.lm, m.sized, m.levels)[0]
        assert torch.allclose(torch.stack([m.weight(1, "qkv", p) for p in range(4)]), stored, atol=1e-6), name
        assert loss.item() < first, name
        print(f"{name:16s}: loss {first:.3f} -> {loss.item():.3f} ({time.time() - t0:.1f} s); probe {m.probe()}")
    print("loopslot4 OK")
