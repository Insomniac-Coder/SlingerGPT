"""Group a saved 50M test model's parameters by name (CPU only, no GPU)."""
import os, re, sys
from collections import defaultdict
os.environ["EVAL_CPU"] = "1"
sys.path.insert(0, "D:/Code_secondary/llm-demo/research/492m/test50m")
sys.argv = ["x"]
import evals
for name in sys.argv_names if hasattr(sys, "argv_names") else ["t50_B2_s2", "t50_D_local_sink", "t50_E_engram_once_s2"]:
    m, cfg = evals.load(name)
    groups = defaultdict(lambda: [0, set()])
    for n, p in m.named_parameters():
        key = re.sub(r"\.\d+\.", ".#.", n)
        key = re.sub(r"\.\d+$", ".#", key)
        groups[key][0] += p.numel()
        groups[key][1].add(tuple(p.shape))
    total = sum(p.numel() for p in m.parameters())
    print(f"== {name}: total {total:,}")
    for k, (c, shapes) in sorted(groups.items(), key=lambda x: -x[1][0]):
        print(f"  {c:>12,}  {k}  {sorted(shapes)[:3]}{' ...' if len(shapes) > 3 else ''}")
    print("  slot map:", getattr(m, "slot", None))
    del m
