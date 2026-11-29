"""CPU check (29 Nov, owner: "just add experts, look back and sink" to the gentle-push design): build both plans as
training does, apply the harness's decay rule, and list every kind of weight with its rate and decay. Every weight the
two plans share must learn the same in both; the new ones (experts, pickers, sink) are listed with what they get.
    python -P work/scratch/tools/check_experts_back_cpu.py"""
import re
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common


def kinds(name):
    cfg = {**common.plan(name), "fp8": False}
    m = hb.build(cfg, device="cpu", seed=1)
    opts = m.make_optimizers("muon", cfg["lr"])
    where = {}
    for o in opts:
        for g in o.param_groups:
            if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):   # the harness's rule (nls_lab.py)
                g["weight_decay"] = cfg["wd"]
            for p in g["params"]:
                where[id(p)] = (round(g["base_lr"], 6), round(g["weight_decay"], 6), g.get("loop_start"), type(o).__name__)
    out = {}
    for n, p in m.named_parameters():
        k = re.sub(r"\.\d+\.", ".#.", re.sub(r"_\d+$", "_#", n))
        out.setdefault(k, set()).add(where[id(p)])
    return out, m


ok = True
new, m = kinds("loop14x476_lb512_engloopmatched_ownrates_looprates_text2qa_s1")
old, _ = kinds("loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s1")
print(f"experts per layer: {getattr(m.blocks[0], 'experts', None) is not None}; look back {m.c.local_window}; sink {m.c.attn_sink}")
print("weights in both plans that learn differently:")
diff = [k for k in new if k in old and new[k] != old[k]]
for k in diff:
    print(f"  {k}: new {sorted(new[k], key=str)}  old {sorted(old[k], key=str)}")
ok &= not diff
print("  none" if not diff else "  WRONG")
print("weights only in the new plan (rate, decay, switch-on, optimiser):")
for k in sorted(set(new) - set(old)):
    print(f"  {k}: {sorted(new[k], key=str)}")
gone = sorted(set(old) - set(new))
print("weights only in the old plan:", gone if gone else "none")
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
