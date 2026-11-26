"""Step 2: build each plan on the CPU as training builds it and count it."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
want = {"B2_s2": 48_906_880, "D": 48_907_036, "whole_engram_once": 48_906_944, "whole_engram_loops": 48_906_944,
        "sink_engram_once": 48_907_100, "sink_engram_loops": 48_907_100}
ok = True
for name, target in want.items():
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu")
    tot = sum(p.numel() for p in m.parameters())
    size = tot - sum(p.numel() for p in m.loop_m.values())
    eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
    up = m.loop_m["0_up"].shape
    good = size == target and (eng == 3_360_512) == ("engram" in name)
    ok &= good
    print(f"{name:20} size {size:,} (want {target:,}) | Engram {eng:,} | Engram every loop {m.engram_loops} | "
          f"experts in {tuple(up)} -> each expert {up[0] // 32} wide | sink {cfg.get('attn_sink', False)} | seed {cfg['seed']} | "
          f"{'OK' if good else 'WRONG'}", flush=True)
    del m
print("ALL OK" if ok else "SOMETHING WRONG")
