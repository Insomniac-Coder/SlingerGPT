"""CPU check (29 Nov, the owner: decay scaled down by the push): in the new plan loop p's own changes get rate
0.0055 x m and decay 0.15 / m (m = 1, 1.2, 1.5, 2), so rate x decay is the same in every loop; every other group is as
in the gentle-push plan, and that plan still has decay 0.15 on every loop.
    python -P work/scratch/tools/check_loop_wd_cpu.py"""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common


def groups(name):
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu", seed=1)
    opts = m.make_optimizers("muon", cfg["lr"])
    for o in opts:   # the harness's wd rule (nls_lab.py): a decayed group without its own decay gets cfg["wd"]
        for g in o.param_groups:
            if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):
                g["weight_decay"] = cfg["wd"]
    loopd = {id(q): k for k, q in m.loop_d.items()}
    loops, other = {}, []
    for o in opts:
        for g in o.param_groups:
            ks = {loopd[id(p)].rsplit("_", 1)[1] for p in g["params"] if id(p) in loopd}
            row = (round(g["base_lr"], 6), round(g["weight_decay"], 6), g.get("loop_start"))
            if ks:
                assert len(ks) == 1, "one loop per group"
                loops[int(ks.pop())] = row
            else:
                other.append(row)
    return loops, sorted(other, key=str)


ok = True
new, new_other = groups("loop14x476_whole_engloopmatched_dense_ownrates_looprates_wdscaled_text2qa_s1")
old, old_other = groups("loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s1")
want = {0: (0.0055, 0.15), 1: (0.0066, 0.125), 2: (0.00825, 0.1), 3: (0.011, 0.075)}
for p in range(4):
    r, d, s = new[p]
    good = abs(r - want[p][0]) < 1e-9 and abs(d - want[p][1]) < 1e-9 and s == old[p][2] and abs(r * d - 0.000825) < 1e-9
    ok &= good
    print(f"loop {p + 1}: rate {r}, decay {d}, rate x decay {r * d:.6f}, switches on at {s}  {'OK' if good else 'WRONG'}"
          f"   (gentle-push plan: rate {old[p][0]}, decay {old[p][1]})")
good = all(old[p][1] == 0.15 for p in range(4)) and new_other == old_other and [new[p][0] for p in range(4)] == [old[p][0] for p in range(4)]
ok &= good
print(f"gentle-push plan decay 0.15 on every loop, same loop rates, and all {len(new_other)} other groups identical: {good}")
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
