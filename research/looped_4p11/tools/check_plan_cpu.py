"""Generic CPU check before an overnight run (27 Nov): build each plan on the CPU exactly as training builds it and check
that it is sane: the size count within a few percent of the 50M test bed (owner: "you can go up or down in size by a
little bit"), the optimiser builds with every weight in exactly one group, and a forward and backward pass gives a
finite loss with all loops on.
    python -P work/scratch/tools/check_plan_cpu.py PLAN [PLAN ...]     (PLAN = research/492m/test50m/run_<PLAN>.json)"""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
import torch  # noqa: E402
common = hb.common
ok = True
BASE = 48.9e6
for name in sys.argv[1:]:
    cfg = common.plan(name)
    if cfg.get("fp8"):   # 28 Nov: 8-bit multiplies run on the GPU only; the size count and the groups do not change
        cfg = {**cfg, "fp8": False}
    m = hb.build(cfg, device="cpu", seed=cfg.get("seed", 1))
    size = sum(p.numel() for p in m.parameters()) - (sum(p.numel() for p in m.loop_m.values()) if hasattr(m, "loop_m") else 0)
    opts = m.make_optimizers("muon" if cfg.get("muon") else "adamw", cfg["lr"]) if hasattr(m, "make_optimizers") else None
    one_group = opts is None or sum(len(g["params"]) for o in opts for g in o.param_groups) == len(list(m.parameters()))
    m.train()
    if hasattr(m, "_grow_to"):
        m._grow_to(1.0, copy=True)
    x = torch.randint(0, 4096, (2, 64))
    loss = m.loss(x, torch.randint(0, 4096, (2, 64)))[0]
    loss.backward()
    finite = bool(torch.isfinite(loss))
    near = abs(size / BASE - 1) <= 0.05
    good = near and one_group and finite
    ok &= good
    print(f"{name}: size count {size:,} ({100 * (size / BASE - 1):+.1f}% of 48.9M) | every weight in one group {one_group} | "
          f"loss {float(loss):.3f} | seed {cfg.get('seed', 1)} | {'OK' if good else 'WRONG'}", flush=True)
    del m, opts
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
