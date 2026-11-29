"""How much each plan stores (a file at 16 bits per stored number): the 4+11 slots (one 16-bit number holds a weight
for all 4 loops), the plain weights (piece table, unlooped layers, norms, Engram), and the Engram's part."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
for name in ("sink512_engram_loops", "sink512_engram_share98_lr10", "sink512_engram_share118_lr10"):
    m = hb.build(common.plan(name), device="cpu")
    allp = sum(p.numel() for p in m.parameters())
    slots = sum(p.numel() for p in m.loop_m.values())
    per_loop = sum(p.numel() for p in m.loop_d.values())
    plain = allp - slots - per_loop
    eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
    size = allp - slots
    print(f"{name:30} count {size:,} | stored: slots {slots:,} + plain {plain:,} = {slots + plain:,} numbers = "
          f"{2 * (slots + plain) / 1e6:.1f} MB | Engram {eng:,} = {2 * eng / 1e6:.1f} MB "
          f"({100 * eng / size:.1f}% of the count, {100 * eng / (slots + plain):.1f}% of the file)", flush=True)
    del m
