"""Before tweaks 2 and 3 on 512 + sink + Engram every loop (owner, 26 Nov, night): build each plan on the CPU as training
builds it (model and optimisers), count it, read the Engram rate, and count how many loops read the Engram in one pass."""
import sys
import torch
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
want = {   # plan: (size, Engram weights, loops that read the Engram, each expert's width)
    "sink512_engram_loops": (48_907_100, 3_360_512, 4, 67),     # the 512 model as it is (must not have changed)
    "sink_engram_once": (48_907_100, 3_360_512, 1, 67),         # an Engram-once plan (must not have changed)
    "sink512_engram_reads2": (48_907_100, 3_360_512, 2, 67),    # tweak 2: loops 1 and 2 only
    "sink512_engram_share98": (48_904_604, 4_798_208, 4, 64),   # tweak 3: experts 64 wide, 8,599 rows
}
ok = True
for name, (w_size, w_eng, w_reads, w_wide) in want.items():
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu")
    size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
    eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
    wide = m.loop_m["0_up"].shape[0] // 32
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    rate = sorted({round(g["lr"], 6) for o in m.make_optimizers("muon", cfg["lr"]) for g in o.param_groups
                   if any(id(p) in tables for p in g["params"])})
    calls = []
    h = m.engram["1"].register_forward_hook(lambda *_: calls.append(1))
    m.loops_on = m.passes   # all 4 loops on, as at the end of training
    with torch.no_grad():
        m.eval()
        m.features(torch.randint(0, 4096, (1, 64)))
    h.remove()
    good = (size, eng, len(calls), wide) == (w_size, w_eng, w_reads, w_wide) and rate == [0.055]
    ok &= good
    print(f"{name:24} size {size:,} (want {w_size:,}) | Engram {eng:,} (want {w_eng:,}) | Engram read in "
          f"{len(calls)} loops (want {w_reads}) | each expert {wide} wide (want {w_wide}) | Engram rate {rate} | "
          f"look back {m.c.local_window} | {'OK' if good else 'WRONG'}", flush=True)
    del m
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
