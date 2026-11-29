"""CPU check (28 Nov, the owner: no slow fade, late loops continue the main rate, as UpLoop): in the new plan a late
loop's groups learn at 0 before it switches on and at the main rate after, and the loop is used fully at once; every
group's rate and decay are the same as in the owner's-rates plan, and that plan still climbs and fades as before.
    python -P work/scratch/tools/check_loop_continue_cpu.py"""
import math
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common

SHARES = [0.1, 0.249, 0.25, 0.26, 0.28, 0.3, 0.49, 0.5, 0.52, 0.6, 0.74, 0.75, 0.77, 0.9, 0.99]


def main_rate(share):   # the harness's factor after its 2% warm-up (nls_lab.py): cosine over the whole run
    return 0.5 * (1 + math.cos(math.pi * share))


def look(name):
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu", seed=1)
    opts = m.make_optimizers("muon", cfg["lr"])
    groups = [g for o in opts for g in o.param_groups]
    rates = sorted((round(g["base_lr"], 6), round(g.get("weight_decay", 0), 6), g.get("loop_start") or 0) for g in groups)
    per = {}
    for s in SHARES:
        m._share = s
        m._grow_to(s, copy=False)
        f = main_rate(s)
        per[s] = ({g["loop_start"]: m.group_lr_factor(g, f) for g in groups if g.get("loop_start")}, m.grow_fade.tolist(), f)
    return rates, per


ok = True
new_rates, new = look("loop14x476_whole_engloopmatched_dense_ownrates_nofade_cont_text2qa_s1")
old_rates, old = look("loop14x476_whole_engloopmatched_dense_ownrates_text2qa_s1")
good = new_rates == old_rates
ok &= good
print(f"every group's rate, decay and switch-on the same as the owner's-rates plan ({len(new_rates)} groups): {good}")
print("share | main rate | new: loops 2-4 rate factor, how much each loop is used | old: the same")
for s in SHARES:
    fac, fade, f = new[s]
    want = {s0: (f if s >= s0 else 0.0) for s0 in fac}
    want_fade = [1.0] + [1.0 if s >= s0 else 0.0 for s0 in (0.25, 0.5, 0.75)]
    g1 = all(abs(fac[k] - want[k]) < 1e-12 for k in fac) and fade == want_fade
    ofac, ofade, _ = old[s]   # the old plan: a climb over 5% of the run and its own cosine; a 5% fade-in
    wo = {s0: (0.0 if s < s0 else min(1.0, (s - s0) / 0.05) * 0.5 * (1 + math.cos(math.pi * (s - s0) / (1 - s0)))) for s0 in ofac}
    wof = [1.0] + [min(1.0, max(0.0, (s - s0) / 0.05)) for s0 in (0.25, 0.5, 0.75)]
    g2 = all(abs(ofac[k] - wo[k]) < 1e-12 for k in ofac) and all(abs(a - b) < 1e-6 for a, b in zip(ofade, wof))
    ok &= g1 and g2
    print(f"{s:5} | {f:.3f} | {[round(fac[k], 3) for k in sorted(fac)]} {fade} | "
          f"{[round(ofac[k], 3) for k in sorted(ofac)]} {[round(x, 2) for x in ofade]}  {'OK' if g1 and g2 else 'WRONG'}")
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
