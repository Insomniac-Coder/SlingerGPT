"""Before 512 + sink + Engram every loop with the Engram rate at 0.08 (owner, 27 Nov: "the champion with 0.08 learning rate"): build both plans on the CPU as
training builds them (model and optimisers) and read the Engram tables' rate, and check the size is unchanged."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
ok = True
for name, want_lr in (("sink512_engram_loops", 5 * 0.011), ("sink512_engram_lr08", 0.08)):
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu")
    size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    opts = m.make_optimizers("muon", cfg["lr"])
    rates = sorted({round(g["lr"], 6) for o in opts for g in o.param_groups if any(id(p) in tables for p in g["params"])})
    main = sorted({round(g["lr"], 6) for o in opts for g in o.param_groups if not any(id(p) in tables for p in g["params"])})
    good = size == 48_907_100 and rates == [round(want_lr, 6)] and len(tables) == 1
    ok &= good
    print(f"{name:22} size {size:,} (want 48,907,100) | Engram table rate {rates} (want {want_lr:.3f}) | "
          f"other groups {main} | look back {m.c.local_window} | Engram every loop {m.engram_loops} | {'OK' if good else 'WRONG'}")
    del m, opts
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
