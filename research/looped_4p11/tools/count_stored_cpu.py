"""How many numbers each 50M model really keeps (29 Nov, owner: "is there a design flaw in looppack?"). Builds each plan
on the CPU as training does and splits its weights into: the size count (as check_plan_cpu.py: each looped block once
per loop) and what the finished model stores, as LOOPED_4P11_DESIGN.md section 7 counts it for the 492M: the looped
blocks' matrices once (one 16-bit slot holds all 4 loops' values), everything else once.
    python -P work/scratch/tools/count_stored_cpu.py PLAN [PLAN ...]"""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common

for name in sys.argv[1:]:
    cfg = {**common.plan(name), "fp8": False}
    m = hb.build(cfg, device="cpu", seed=1)
    named = dict(m.named_parameters())
    total = sum(p.numel() for p in named.values())
    if not hasattr(m, "loop_m"):
        print(f"{name}: plain model, {total:,} numbers, every one stored (size count = stored)")
        continue
    shadow = sum(p.numel() for p in m.loop_m.values())          # one shared base per looped weight: the slot
    diffs = sum(p.numel() for p in m.loop_d.values())           # each loop's change, folded into the same slot
    looped_ids = {id(getattr(m.blocks[i], n).weight) for i in m.slot for n in ("qkv", "o", "up", "down")
                  if hasattr(m.blocks[i], n) and hasattr(getattr(m.blocks[i], n), "weight")}
    looped_block_mats = sum(p.numel() for p in named.values() if id(p) in looped_ids)
    size = total - shadow
    stored = total - shadow - diffs - looped_block_mats + shadow   # every matrix of a looped block once (its slot)
    print(f"  parts: all parameters {total:,}, shared bases {shadow:,}, per-loop changes {diffs:,}, looped blocks' own matrices {looped_block_mats:,}")
    print(f"{name}: size count {size:,} | looped-block matrices {shadow:,} slots (x{m.passes} loops in the count) | "
          f"stored numbers {stored:,} = {100 * stored / size:.0f}% of the size count | loops {m.passes}, stored blocks {m.stored}")
