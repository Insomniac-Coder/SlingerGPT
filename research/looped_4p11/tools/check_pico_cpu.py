"""Before the pico-style 50M: build it on the CPU as training builds it, count it, and check the 4+11 count is unchanged."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
ok = True
m = hb.build(common.plan("B2_s2"), device="cpu")
size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
print(f"whole text (4+11): {size:,} (want 48,906,880)", "OK" if size == 48_906_880 else "WRONG"); ok &= size == 48_906_880
del m
cfg = common.plan("pico50")
m = hb.build(cfg, model=common.base.Model, device="cpu")
tot = sum(p.numel() for p in m.parameters())
eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
f8 = [n for n, mod in m.named_modules() if type(mod).__name__ == "Float8Linear"]
print(f"pico-style 50M: {tot:,} (want 48,901,504) | Engram {eng:,} | layers {len(m.blocks)} | width {m.c.width} | heads {m.c.heads} | "
      f"ffn {m.c.ffn} | 8-bit layers {len(f8)} (want 13 x 4 = 52) | class {type(m).__name__}")
ok &= tot == 48_901_504 and len(f8) == 52
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
