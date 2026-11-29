"""Before the seed check of the top 2 (owner, 27 Nov: "Yes, start them"): each seed-2 plan must be its seed-1 plan with
only the seed changed: same size, Engram, expert width and Engram rate, built on the CPU as training builds it."""
import json
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
ok = True
for base, (w_size, w_eng, w_wide) in (("sink512_engram_share118_lr10", (48_898_844, 5_752_576, 62)),
                                      ("sink512_engram_share98_lr10", (48_904_604, 4_798_208, 64))):
    a, b = common.plan(base), common.plan(base + "_s2")
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    m = hb.build(b, device="cpu", seed=b["seed"])
    size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
    eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
    wide = m.loop_m["0_up"].shape[0] // 32
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    rate = sorted({round(g["lr"], 6) for o in m.make_optimizers("muon", b["lr"]) for g in o.param_groups
                   if any(id(p) in tables for p in g["params"])})
    good = diff == ["save", "seed"] and b["seed"] == 2 and (size, eng, wide) == (w_size, w_eng, w_wide) and rate == [0.11]
    ok &= good
    print(f"{base}_s2: differs from seed 1 only in {diff} | seed {b['seed']} | size {size:,} | Engram {eng:,} | "
          f"each expert {wide} wide | Engram rate {rate} | {'OK' if good else 'WRONG'}", flush=True)
    del m
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
