"""Loop-slot tests, round 3 (research/redesign/round3/judge.md, laptop tests 1-8). Built on loopslot.py; the code is the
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


def snap(m, ds, alpha, lb, lm, sized=False):
    """m (rows, cols): shared shadow weight; ds: the 4 shadow differences; alpha (4,): private step of each loop step in
    row sizes. Returns the 4 stored weights q (4, rows, cols), the shared value, the private codes, the size, the row size."""
    T = torch.stack([m + d for d in ds])
    rms = T.mean(0).pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    unit = alpha.view(4, 1, 1) * rms
    half = (lm - 1) / 2

    def private(shared, size=1.0):   # leftover-first: each code rounds what the shared value left over
        code = torch.clamp(torch.round((T - shared) / (unit * size) + half), 0, lm - 1) - half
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
            alpha = torch.stack([getattr(model, f"alpha_{k}") for k in ks], 1).clone()   # (4, n_keys)
            self.groups.append(dict(keys=ks, rows=rows, row_key=row_key, alpha=alpha))

    @torch.no_grad()
    def __call__(self, fit, clamp=True):
        m, P, lb, lm = self.m, self.m.passes, self.m.lb, self.m.lm
        half = (lm - 1) / 2
        for gr in self.groups:
            ks = gr["keys"]
            M = torch.cat([m.loop_m[k].data for k in ks])                                      # (R, C)
            D = torch.cat([m.loop_d[f"{k}_{p}"].data for p in range(P) for k in ks]).view(P, *M.shape)
            T = M + D                                                                           # (4, R, C)
            rms = T.mean(0).pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)                # (R, 1)
            unit = gr["alpha"][:, gr["row_key"]].unsqueeze(-1) * rms                            # (4, R, 1)
            if lb <= 4:   # every shared value at once: (L, 4, R, C)
                lev = (torch.arange(lb, dtype=T.dtype, device=T.device) - (lb - 1) / 2).view(lb, 1, 1, 1)
                cand = lev * (SHARED_STEP[lb] * rms)                                             # (L, 1, R, 1)
                code = torch.clamp(torch.round((T - cand) / unit + half), 0, lm - 1) - half
                err = (T - (cand + code * unit)).pow(2).sum(1)                                   # (L, R, C)
                best, k = err[0], torch.zeros_like(err[0], dtype=torch.long)
                for i in range(1, lb):
                    better = err[i] < best
                    best, k = torch.where(better, err[i], best), torch.where(better, i, k)
                code = code.gather(0, k.expand(1, P, *k.shape)).squeeze(0)
                shared = (k - (lb - 1) / 2) * (SHARED_STEP[lb] * rms)
            else:
                shared = round_rows(M, lb)
                code = torch.clamp(torch.round((T - shared) / unit + half), 0, lm - 1) - half
            q = shared + code * unit
            if fit:   # least-squares step for the codes just chosen, half old / half new; used from the next update
                num = torch.zeros_like(gr["alpha"]).index_add_(1, gr["row_key"], ((T - shared) / rms * code).sum(2))
                den = torch.zeros_like(gr["alpha"]).index_add_(1, gr["row_key"], code.pow(2).sum(2))
                gr["alpha"].mul_(0.5).add_(0.5 * num / den.clamp_min(1e-12))
            if clamp:
                reach = (lm / 2) * unit
                T = torch.minimum(torch.maximum(T, shared - reach), shared + reach)
                Dn = (T - M).view(P * M.shape[0], -1)
                torch._foreach_copy_([m.loop_d[f"{k}_{p}"].data for p in range(P) for k in ks], list(Dn.split(gr["rows"] * P)))
            fix = q - T
            for k, part in zip(ks, fix.split(gr["rows"], 1)):
                getattr(m, f"fix_{k}").copy_(part)

    def sync_alphas(self):   # copy the step table back into the model's per-matrix buffers
        for gr in self.groups:
            for i, k in enumerate(gr["keys"]):
                getattr(self.m, f"alpha_{k}").copy_(gr["alpha"][:, i])


class Model(loopslot.Model):
    def __init__(self, c, mode="own", bits=None, shared=16, private=8, sized=False, start=1.0, every=10, clamp=True,
                 d_rate=None, fast=True, **kw):
        slot = mode == "slot"
        if slot:
            assert shared * private ** 4 * (4 if sized else 1) <= 65536, "does not fit one 16-bit slot"
            kw.setdefault("like", 0.5)   # unused: only lets the parent build loop_m / loop_d as in mode 'pulled'
        super().__init__(c, mode="pulled" if slot else mode, **kw)
        self.bits, self.lb, self.lm, self.sized, self.every, self.d_rate, self.clamp = bits, shared, private, sized, every, d_rate, clamp
        self.use_fast, self._fast = fast and not sized, None
        if not slot:
            return
        self.mode = "slot"
        for key, m in self.loop_m.items():
            self.register_buffer(f"fix_{key}", torch.zeros(self.passes, *m.shape))     # stored weight minus shadow weight
            self.register_buffer(f"alpha_{key}", torch.full((self.passes,), START[private]))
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
            q, shared, code, size, rms = snap(m.data, [d.data for d in ds], alpha, self.lb, self.lm, self.sized)
            T = torch.stack([m.data + d.data for d in ds])
            if fit:   # least-squares step for the codes in use, blended half and half with the old one
                r, u = (T - shared) / rms, code * size
                alpha.copy_(0.5 * alpha + 0.5 * (r * u).flatten(1).sum(1) / u.pow(2).flatten(1).sum(1).clamp_min(1e-12))
                q, shared, code, size, rms = snap(m.data, [d.data for d in ds], alpha, self.lb, self.lm, self.sized)
            if clamp:  # reach clamp: a shadow weight may not drift beyond the last private level (+ half a step)
                reach = (self.lm / 2) * alpha.view(-1, 1, 1) * rms * (8.0 if self.sized else 1.0)
                for p, d in enumerate(ds):
                    d.data.copy_(torch.minimum(torch.maximum(T[p], shared - reach[p]), shared + reach[p]) - m.data)
                T = torch.stack([m.data + d.data for d in ds])
            getattr(self, f"fix_{key}").copy_(q - T)
            stats["err"] += float((q - T).pow(2).sum())
            stats["energy"] += float(T.pow(2).sum())
            stats["edge"] += int((code.abs() == (self.lm - 1) / 2).sum())
            stats["n"] += code.numel()
        if self._fast is not None and fit:   # keep the fast path's step table in step with a slow refit
            for gr in self._fast.groups:
                gr["alpha"].copy_(torch.stack([getattr(self, f"alpha_{k}") for k in gr["keys"]], 1))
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
        out["step_in_row_sizes"] = round(float(torch.stack([getattr(self, f"alpha_{k}") for k in self.loop_m]).mean()), 4)
        return out


def pack(shared_idx, codes, size_idx, lb, lm, sized):
    """One whole number per slot (mixed radix): shared digit, then the 4 private digits, then the size."""
    n = torch.zeros_like(shared_idx)
    for digit, radix in [(size_idx, 4 if sized else 1)] + [(codes[p], lm) for p in (3, 2, 1, 0)] + [(shared_idx, lb)]:
        n = n * radix + digit
    return n


if __name__ == "__main__":   # CPU checks
    import time
    torch.set_num_threads(4)
    kw = dict(vocab=512, rope=True, qknorm=True, swiglu=True, layers=10, modern=False)
    x = torch.randint(0, 512, (4, 65))
    # 1. Q4 with 16-bit 'rounding' is the plain own model; with 4 bits every middle weight has <= 16 values per row
    torch.manual_seed(1)
    own = base.make(Model, "1m", device="cpu", mode="own", **kw).eval()
    torch.manual_seed(1)
    q16 = base.make(Model, "1m", device="cpu", mode="own", bits=16, **kw).eval()
    assert torch.allclose(own.features(x[:, :-1]).float(), q16.features(x[:, :-1]).float(), atol=2e-2)
    w = round_rows(own.blocks[3].up.weight, 16)
    assert max(len((r / r.abs().max()).round(decimals=4).unique()) for r in w) <= 16
    # 2. slot arms: identical steps at the start; the slot packs into 16 bits and unpacks exactly; it trains;
    #    the fast rounding gives the same stored weights as the slow one
    for name, a in {"owner 8+4x2": dict(shared=256, private=4), "4+4x3": dict(shared=16, private=8),
                    "turned 4,11": dict(shared=4, private=11)}.items():
        torch.manual_seed(1)
        m = base.make(Model, "1m", device="cpu", mode="slot", **a, **kw)
        ws = [m.weight(0, "up", p) for p in range(4)]
        assert all(torch.equal(ws[0], w_) for w_ in ws), name
        with torch.no_grad():
            for d in m.loop_d.values():
                d.normal_(0, 0.01)
        key = "0_up"
        mm, ds, alpha = m.loop_m[key].data, [m.loop_d[f"{key}_{p}"].data for p in range(4)], getattr(m, f"alpha_{key}")
        q, shared, code, size, rms = snap(mm, ds, alpha, m.lb, m.lm, m.sized)
        half = (m.lm - 1) / 2
        if m.lb <= 4:
            sidx = torch.round(shared / (SHARED_STEP[m.lb] * rms) + (m.lb - 1) / 2).long()
        else:
            st = mm.abs().amax(1, keepdim=True) / (m.lb // 2)
            sidx = (torch.round(shared / st - 0.5) + m.lb // 2).long()
        n = pack(sidx, (code + half).round().long(), size.log2().round().long(), m.lb, m.lm, m.sized)
        assert int(n.min()) >= 0 and int(n.max()) < 65536, (name, int(n.max()))
        r = n.clone()
        back_s = r % m.lb
        r //= m.lb
        back = []
        for p in range(4):
            back.append(r % m.lm)
            r //= m.lm
        sv = ((back_s - (m.lb - 1) / 2) * SHARED_STEP[m.lb] * rms) if m.lb <= 4 else (back_s - m.lb // 2 + 0.5) * st
        q2 = torch.stack([sv + (back[p] - half) * alpha[p] * rms for p in range(4)])
        assert torch.allclose(q, q2, atol=1e-6), name
        # fast and slow rounding store the same weights (no fit, no clamp)
        m.snap_all(fit=False, clamp=False)
        slow = {k: getattr(m, f"fix_{k}").clone() for k in m.loop_m}
        FastSnap(m)(fit=False, clamp=False)
        assert all(torch.allclose(slow[k], getattr(m, f"fix_{k}"), atol=1e-6) for k in m.loop_m), name
        # it trains, with the fast path, and scoring uses exactly the stored weights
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
        key = "1_qkv"
        stored = snap(m.loop_m[key].data, [m.loop_d[f"{key}_{p}"].data for p in range(4)], getattr(m, f"alpha_{key}"), m.lb, m.lm, m.sized)[0]
        assert torch.allclose(torch.stack([m.weight(1, "qkv", p) for p in range(4)]), stored, atol=1e-6), name
        print(f"{name:12s}: loss {first:.3f} -> {loss.item():.3f} ({time.time() - t0:.1f} s); probe {m.probe()}")
        assert loss.item() < first, name
    # 3. size-matched rate: the differences sit in their own Muon group at 0.3 x the rate
    torch.manual_seed(1)
    s = base.make(Model, "1m", device="cpu", mode="pulled", like=0.9, d_rate=0.3, **kw)
    opts = s.make_optimizers("muon", 8e-3)
    assert [round(g["base_lr"], 5) for g in opts[0].param_groups] == [0.008, 0.0024] and len(opts[0].param_groups[1]["params"]) == 32
    assert sum(len(g["params"]) for o in opts for g in o.param_groups) == sum(1 for _ in s.parameters())
    # 4. Q4 trains
    torch.manual_seed(3)
    q4 = base.make(Model, "1m", device="cpu", mode="own", bits=4, **kw)
    opts = q4.make_optimizers("muon", 8e-3)
    first = None
    for step in range(8):
        loss, _ = q4.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        first = first or loss.item()
    assert loss.item() < first
    print(f"Q4 (own, 4-bit middle layers): loss {first:.3f} -> {loss.item():.3f}")
    print("loopslot3 OK")
