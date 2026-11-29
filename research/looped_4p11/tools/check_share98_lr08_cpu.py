"""Before Engram share 9.8% with the Engram rate at 0.08 (owner, 27 Nov: "run the engram rate 0.08 one"): build both plans on the CPU as training builds them
(model and optimisers), count them, read the Engram tables' rate, and count the loops that read the Engram."""
import sys
import torch
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
ok = True
for name, w_rate in (("sink512_engram_share98", 0.055), ("sink512_engram_share98_lr08", 0.08)):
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
    good = (size, eng, wide, len(calls)) == (48_904_604, 4_798_208, 64, 4) and rate == [w_rate]
    ok &= good
    print(f"{name:28} size {size:,} | Engram {eng:,} | each expert {wide} wide | Engram read in {len(calls)} loops | "
          f"Engram rate {rate} (want {w_rate}) | other rates {other} | {'OK' if good else 'WRONG'}", flush=True)
    del m
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
