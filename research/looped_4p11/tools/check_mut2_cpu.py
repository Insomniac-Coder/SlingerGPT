"""Before two mutations of number 1 (owner, 27 Nov: "run both one after the other"): number 1, its bigger Engram share
(experts 62 wide, 10,463 rows) and its Engram rate 0.095, built on the CPU as training builds them (model and
optimisers): size, Engram, expert width, the Engram tables' rate, and the loops that read the Engram."""
import sys
import torch
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
want = {   # plan: (size, Engram weights, each expert's width, Engram tables' rate)
    "sink512_engram_share98_lr10": (48_904_604, 4_798_208, 64, 0.11),      # number 1 (must not have changed)
    "sink512_engram_share118_lr10": (48_898_844, 5_752_576, 62, 0.11),     # bigger Engram share
    "sink512_engram_share98_lr095": (48_904_604, 4_798_208, 64, 0.095),    # Engram rate 0.095
}
print("10,463 rows prime:", all(10463 % k for k in range(2, 103)))
ok = all(10463 % k for k in range(2, 103))
for name, (w_size, w_eng, w_wide, w_rate) in want.items():
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu")
    size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
    eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
    wide = m.loop_m["0_up"].shape[0] // 32
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    groups = [g for o in m.make_optimizers("muon", cfg["lr"]) for g in o.param_groups]
    rate = sorted({round(g["lr"], 6) for g in groups if any(id(p) in tables for p in g["params"])})
    other = sorted({round(g["lr"], 6) for g in groups if not any(id(p) in tables for p in g["params"])})
    calls = []
    h = m.engram["1"].register_forward_hook(lambda *_: calls.append(1))
    m.loops_on = m.passes
    with torch.no_grad():
        m.eval()
        m.features(torch.randint(0, 4096, (1, 64)))
    h.remove()
    good = (size, eng, wide, len(calls)) == (w_size, w_eng, w_wide, 4) and rate == [w_rate] and other == [0.011, 0.022]
    ok &= good
    print(f"{name:30} size {size:,} (want {w_size:,}) | Engram {eng:,} ({100 * eng / size:.1f}%) | each expert {wide} wide | "
          f"Engram rate {rate} (want {w_rate}) | other rates {other} | Engram read in {len(calls)} loops | "
          f"{'OK' if good else 'WRONG'}", flush=True)
    del m
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
