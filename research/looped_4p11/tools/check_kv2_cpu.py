"""Before 'experts back, room from attention' (owner, 27 Nov: "Experts back first"): build the champion, the contender
and the new plan on the CPU as training builds them (model and optimisers) and compare their parts."""
import sys
import torch
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
want = {   # plan: (size, Engram weights, each expert's width, key/value heads)
    "sink512_engram_loops": (48_907_100, 3_360_512, 67, 3),     # champion
    "sink512_engram_share98": (48_904_604, 4_798_208, 64, 3),   # contender
    "sink512_engram_kv2": (48_906_844, 4_641_536, 67, 2),       # experts back, room from attention
}
print("8,293 rows prime:", all(8293 % k for k in range(2, 92)))
ok = True
for name, (w_size, w_eng, w_wide, w_kv) in want.items():
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu")
    size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
    eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
    wide = m.loop_m["0_up"].shape[0] // 32
    qkv = tuple(m.loop_m["0_qkv"].shape)
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    rate = sorted({round(g["lr"], 6) for o in m.make_optimizers("muon", cfg["lr"]) for g in o.param_groups
                   if any(id(p) in tables for p in g["params"])})
    calls = []
    h = m.engram["1"].register_forward_hook(lambda *_: calls.append(1))
    m.loops_on = m.passes
    with torch.no_grad():
        m.eval()
        m.features(torch.randint(0, 4096, (1, 64)))
    h.remove()
    good = (size, eng, wide, m.c.kv_heads, len(calls)) == (w_size, w_eng, w_wide, w_kv, 4) and rate == [0.055] \
        and qkv == ((m.c.heads + 2 * w_kv) * 64, 384)
    ok &= good
    print(f"{name:24} size {size:,} (want {w_size:,}) | Engram {eng:,} (want {w_eng:,}) | each expert {wide} wide | "
          f"query heads {m.c.heads}, key/value heads {m.c.kv_heads} (qkv {qkv}) | Engram read in {len(calls)} loops | "
          f"Engram rate {rate} | look back {m.c.local_window} | {'OK' if good else 'WRONG'}", flush=True)
    del m
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
