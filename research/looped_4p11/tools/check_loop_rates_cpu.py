"""CPU check (28 Nov, the owner's per-loop multipliers): each loop's own changes get 0.0055 x 1 / 1.2 / 1.5 / 2, with
decay 0.15 and loops 2-4 on their switch-on schedule; every other group as in the owner's-rates run; the owner's-rates
plan itself is unchanged.
    python -P work/scratch/tools/check_loop_rates_cpu.py"""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common


def loop_groups(name):
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu", seed=1)
    opts = m.make_optimizers("muon", cfg["lr"])
    loopd = {id(q): k for k, q in m.loop_d.items()}
    out, other = {}, set()
    for o in opts:
        for g in o.param_groups:
            ks = {loopd[id(p)].rsplit("_", 1)[1] for p in g["params"] if id(p) in loopd}
            if ks:
                assert len(ks) == 1, "one loop per group"
                out[int(ks.pop())] = (round(g["base_lr"], 6), round(g["weight_decay"], 6), g.get("loop_start"))
            else:
                other.add((round(g["base_lr"], 6), round(g["weight_decay"], 6)))
    return out, other


ok = True
new, new_other = loop_groups("loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s1")
old, old_other = loop_groups("loop14x476_whole_engloopmatched_dense_ownrates_text2qa_s1")
want = {0: 0.0055, 1: 0.0066, 2: 0.00825, 3: 0.011}
for p in range(4):
    good = abs(new[p][0] - want[p]) < 1e-9 and new[p][1] == 0.15 and new[p][2] == old[p][2]
    ok &= good
    print(f"loop {p + 1}: rate {new[p][0]} (want {want[p]}), decay {new[p][1]}, switches on at {new[p][2]}  {'OK' if good else 'WRONG'}")
good = all(old[p][0] == 0.0055 for p in range(4)) and new_other == old_other
ok &= good
print(f"the owner's-rates plan: every loop at {sorted({old[p][0] for p in range(4)})}; all other groups the same in both: {new_other == old_other}  {'OK' if good else 'WRONG'}")
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
