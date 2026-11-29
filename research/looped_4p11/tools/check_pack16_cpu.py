"""CPU check (29 Nov, the owner's 16-bit packing, Downloads/weight-packing-16bit.md, in place of 4+11): the 3.7% run's
plan with only pack16 added. The owner's choices: one 16-bit slot = the 4 loops of one weight; the base = the one of the
16 closest to the biggest of the 4 (the doc's text); the precise weights capped at +-0.39 while training.
    python -P work/scratch/tools/check_pack16_cpu.py"""
import importlib.util
import json
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
import torch  # noqa: E402
common, L5 = hb.common, hb.loopslot5
OLD = "loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s1"
NEW = "loop14x476_whole_engloopmatched_dense_ownrates_looprates_pack16_text2qa_s1"
BACKUP = r"D:\Code_secondary\llm-demo\work\fixes_backup\before_pack16_20261129_171310\loopslot5.py"
ok = True


def report(what, good):
    global ok
    ok &= bool(good)
    print(f"{'OK   ' if good else 'WRONG'} {what}", flush=True)


# 1. the list and the bit count
B = L5.PACK16_BASES
ratios = [B[i + 1] / B[i] for i in range(15)]
report(f"16 bases {B[0]:.4f} ... {B[-1]:.4f}, each x{ratios[0]:.4f}; first four rounded {[round(b, 3) for b in B[:4]]} "
       f"(doc: 0.029, 0.034, 0.041, 0.049); 16 x 8^4 = {16 * 8 ** 4:,} codes",
       len(B) == 16 and abs(B[0] - 0.029) < 1e-12 and abs(B[-1] - 0.39) < 1e-12 and max(ratios) - min(ratios) < 1e-12
       and [round(b, 3) for b in B[:4]] == [0.029, 0.034, 0.041, 0.049] and 16 * 8 ** 4 == 65536)

# 2. the doc's example as the 4 loops of one weight: biggest 0.031, closest base 0.029
T = torch.tensor([0.012, -0.031, 0.004, 0.019], dtype=torch.float64).view(4, 1, 1)
q = L5.pack16(T).flatten().tolist()
want = [0.029 / 2, -0.029, 0.029 / 8, 0.029 / 2]   # 0.012: 0.0145 is 0.0025 away, 0.00725 is 0.00475 away
report(f"doc example 0.012, -0.031, 0.004, 0.019 -> {[round(x, 6) for x in q]} (base 0.029: 0.0145, -0.029, 0.003625, 0.0145)",
       max(abs(a - b) for a, b in zip(q, want)) < 1e-15)

# 3. random weights from 0.001 to 3 (beyond the list at both ends), both signs: the same as trying everything
g = torch.Generator().manual_seed(1)
T = torch.randn(4, 300, 200, generator=g, dtype=torch.float64) * torch.logspace(-3, 0.5, 200, dtype=torch.float64)
bases = torch.tensor(B, dtype=torch.float64)
b = bases[(T.abs().amax(0).unsqueeze(-1) - bases).abs().argmin(-1)]                       # closest base, plain distance
vals = torch.stack([b, b / 2, b / 4, b / 8, -b, -b / 2, -b / 4, -b / 8], -1).unsqueeze(0).expand(4, -1, -1, -1)
brute = vals.gather(-1, (T.unsqueeze(-1) - vals).abs().argmin(-1, keepdim=True)).squeeze(-1)  # nearest of the 8
report("240,000 random loop weights: stored values equal trying all 16 bases and all 8 values", torch.equal(L5.pack16(T), brute))

# 4. the plan: the 3.7% run's, only the name and pack16 changed
po, pn = (json.loads((common.TEST50 / f"run_{n}.json").read_text(encoding="utf-8"))[0] for n in (OLD, NEW))
for p in (po, pn):
    p.pop("name"), p["config"].pop("save")
pk = pn["config"]["args"].pop("pack16")
report("plan: same as the 3.7% run's except the name and pack16 = true", pk is True and po == pn)

# 5. the 4+11 path is untouched: the 3.7% plan, new code against the backup, one rounding step, bit for bit
spec = importlib.util.spec_from_file_location("loopslot5_before", BACKUP)
before = importlib.util.module_from_spec(spec)
spec.loader.exec_module(before)
x = torch.randint(0, 4096, (2, 64), generator=g)
y = torch.randint(0, 4096, (2, 64), generator=g)
cfg_old = common.plan(OLD)
a, c = hb.build(cfg_old, device="cpu", seed=1), hb.build(cfg_old, model=before.Model, device="cpu", seed=1)
for mm in (a, c):
    mm.train()
    mm.before_step(x, 1, 0.6)
sa, sc = a.state_dict(), c.state_dict()
same = sa.keys() == sc.keys() and all(torch.equal(sa[k], sc[k]) for k in sa)
la, lc = a.loss(x, y)[0], c.loss(x, y)[0]
report(f"3.7% plan, 4+11: every weight and buffer the same as the old code after a rounding step, loss {float(la):.6f} = {float(lc):.6f}",
       same and torch.equal(la, lc))


def groups(m, cfg):   # every optimiser group's (rate, decay, switch-on), as check_loop_wd_cpu.py
    out = []
    for o in m.make_optimizers("muon", cfg["lr"]):
        for gr in o.param_groups:
            wd = cfg["wd"] if gr.get("weight_decay", 0) > 0 and not gr.get("fixed_wd") else gr["weight_decay"]
            out.append((round(gr["base_lr"], 6), round(wd, 6), gr.get("loop_start"), len(gr["params"])))
    return out


# 6. the new plan, built as training builds it
cfg = common.plan(NEW)
m = hb.build(cfg, device="cpu", seed=1)
report("optimiser groups (rate, decay, switch-on, size) the same as the 3.7% plan's", groups(m, cfg) == groups(a, cfg_old))
del a, c
m.train()
keys = list(m.loop_m)
k0 = keys[0]
m.loop_d[f"{k0}_0"].data[:3, :3] += 1.0    # precise weights pushed beyond +0.39 ...
m.loop_d[f"{k0}_1"].data[:3, :3] -= 1.0    # ... and beyond -0.39
pre = {k: torch.stack([m.loop_m[k].data + m.loop_d[f"{k}_{p}"].data for p in range(4)]) for k in keys}
d_pre = {k: [m.loop_d[f"{k}_{p}"].data.clone() for p in range(4)] for k in keys}
m.before_step(x, 1, 0.95)                  # all 4 loops on; the training rounding with the cap
held = sum(int((pre[k].abs() > L5.PACK16_TOP).sum()) for k in keys)
top = max(float((m.loop_m[k].data + m.loop_d[f"{k}_{p}"].data).abs().max()) for k in keys for p in range(4))
kept = all(torch.equal(m.loop_d[f"{k}_{p}"].data[pre[k][p].abs() <= L5.PACK16_TOP], d_pre[k][p][pre[k][p].abs() <= L5.PACK16_TOP])
           for k in keys for p in range(4))
report(f"cap: {held:,} precise weights were beyond +-0.39, the biggest is now {top:.6f}; all the others kept bit for bit",
       held >= 18 and top <= L5.PACK16_TOP + 1e-6 and kept)


def used(k):   # the weights the forward pass uses (CPU: m + d + fix, as weight() adds them)
    g_, n_ = k.split("_", 1)
    return torch.stack([m.weight(int(g_), n_, p).detach() for p in range(4)])


def wrong(W, T, b):   # per weight (R, C): a loop not one of +-b, b/2, b/4, b/8, or not the precise weight's sign
    r = W.double().abs() / b
    far = (r - 1).abs().min((r - 0.5).abs()).min((r - 0.25).abs()).min((r - 0.125).abs()) > 1e-5
    return (far | (torch.sign(W) != torch.where(T < 0, -1.0, 1.0))).any(0)


worst, off, ties, w16ok = 0.0, 0, 0, True
for k in keys:
    T = torch.stack([m.loop_m[k].data + m.loop_d[f"{k}_{p}"].data for p in range(4)])
    W = used(k)
    worst = max(worst, float((W - L5.pack16(T)).abs().max()))
    dist = (T.double().abs().amax(0).unsqueeze(-1) - bases).abs()            # (R, C, 16): the biggest's distance to each base
    ds_, order = dist.sort(-1)
    tie = ds_[..., 1] - ds_[..., 0] < 1e-7   # two bases equally close at float32 precision (the training numbers): either is closest
    bad = wrong(W, T, bases[order[..., 0]]) & ~(tie & ~wrong(W, T, bases[order[..., 1]]))
    off += int(bad.sum())
    ties += int(tie.sum())
    w16ok &= torch.equal(getattr(m, f"w16_{k}"), (T + getattr(m, f"fix_{k}")).to(torch.bfloat16))
n = sum(m.loop_m[k].numel() for k in keys)
report(f"all {n:,} weights x 4 loops used: the packing of their precise weights (largest gap {worst:.1e}); the 4 loops of each "
       f"weight are +-base, /2, /4, /8 of one base, the closest to their biggest, with the precise weights' signs ({off} not; "
       f"{ties} weights sit halfway between two bases within float32 precision, either counts as closest there)", worst < 1e-6 and off == 0)
report("the 16-bit weights the GPU's forward pass uses (w16) are exactly m + d + fix", w16ok)
loss = m.loss(x, y)[0]
loss.backward()
gm = [m.loop_m[k].grad for k in keys]
gd = [m.loop_d[f"{k}_{p}"].grad for k in keys for p in range(4)]
fine = all(t is not None and bool(torch.isfinite(t).all()) and float(t.abs().sum()) > 0 for t in gm + gd)
report(f"loss {float(loss):.3f}, finite; the gradient reaches the precise weights of all 12 matrices and all 4 loops", bool(torch.isfinite(loss)) and fine)
Wt = {k: used(k) for k in keys}
m.eval()                                   # scoring: rounded again, without the cap, from the same precise weights
same = all(torch.equal(used(k), Wt[k]) for k in keys)
m.train()
report("scoring uses exactly the weights training used", same)
pr = m.probe()
report(f"probe (the harness's every-5% statistics) runs: {pr}", "rounding_error" in pr)

# 7. two loops on (25-50% of the run): loops 3-4 are copies of loop 2, so the 4-loop slot gets the same base as loops 1-2 alone
m.zero_grad()
m.before_step(x, 2, 0.3)
two = all(torch.equal(m.loop_d[f"{k}_{p}"].data, m.loop_d[f"{k}_1"].data) for k in keys for p in (2, 3))
gap = 0.0
for k in keys:
    T = torch.stack([m.loop_m[k].data + m.loop_d[f"{k}_{p}"].data for p in range(4)])
    gap = max(gap, float((used(k)[:2] - L5.pack16(T[:2])).abs().max()), float((L5.pack16(T)[:2] - L5.pack16(T[:2])).abs().max()))
report(f"2 loops on: loops 3-4 copy loop 2, and loops 1-2 are packed the same with or without the copies (gap {gap:.1e})",
       m.loops_on == 2 and two and gap < 1e-6)

print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
