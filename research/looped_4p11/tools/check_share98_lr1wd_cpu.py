"""Before the Engram-rate test (owner, 27 Nov: the Engram at the same rate as the rest of the model, with weight decay,
on 512 + sink + Engram every loop at Engram share 9.8%): each new plan must be number 2's plan of the same seed with
only engram_lr 10 -> 1 and engram_decay added; built on the CPU as training builds it, the size, Engram and expert width
unchanged, and the Engram tables at the main rate (0.011) with the main weight decay (0.15, after the harness's "wd" rule)."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
ok = True
for s in ("", "_s2"):
    a, b = common.plan("sink512_engram_share98_lr10" + s), common.plan("sink512_engram_share98_lr1wd" + s)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    m = hb.build(b, device="cpu", seed=b["seed"])
    size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
    eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
    wide = m.loop_m["0_up"].shape[0] // 32
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    opts = m.make_optimizers("muon", b["lr"])
    for o in opts:   # nls_lab.py's rule: every group with decay > 0 (and no fixed decay of its own) gets cfg["wd"]
        for g in o.param_groups:
            if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):
                g["weight_decay"] = b["wd"]
    eng_groups = [(round(g["lr"], 6), g["weight_decay"]) for o in opts for g in o.param_groups if any(id(p) in tables for p in g["params"])]
    good = (diff == ["engram_decay", "engram_lr", "save"] and b["engram_lr"] == 1.0 and b["engram_decay"] is True
            and b["seed"] == a["seed"] and (size, eng, wide) == (48_904_604, 4_798_208, 64) and eng_groups == [(0.011, 0.15)])
    ok &= good
    print(f"sink512_engram_share98_lr1wd{s}: differs from number 2 only in {diff} | seed {b['seed']} | size {size:,} | "
          f"Engram {eng:,} | each expert {wide} wide | Engram tables (rate, decay) {eng_groups} | {'OK' if good else 'WRONG'}",
          flush=True)
    del m, opts
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
