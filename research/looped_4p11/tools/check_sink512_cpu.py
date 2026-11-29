"""Before 512 + sink + Engram every loop (owner, 26 Nov): build it on the CPU as training builds it and count it."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
cfg = common.plan("sink512_engram_loops")
m = hb.build(cfg, device="cpu")
size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
up = m.loop_m["0_up"].shape
win = getattr(m.c, "local_window", None)
ok = size == 48_907_100 and eng == 3_360_512 and m.engram_loops and win == 512 and cfg.get("attn_sink")
print(f"512 + sink + Engram every loop: size {size:,} (want 48,907,100) | Engram {eng:,} (want 3,360,512) | "
      f"Engram every loop {m.engram_loops} | each expert {up[0] // 32} wide | look back {win} | sink {cfg.get('attn_sink')} | "
      f"seed {cfg['seed']}")
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
