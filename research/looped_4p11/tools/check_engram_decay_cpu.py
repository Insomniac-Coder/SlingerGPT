"""Engram at the same rate as the rest + weight decay (owner, 27 Nov): build the champion as training builds it, once as
it is and once with engram_lr 1.0 + engram_decay, apply the harness's "wd" rule (nls_lab.py lines 105-109), and read the
Engram tables' rate and decay next to the word-piece table's (the rest of the model's AdamW group)."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common
ok = True
for label, extra, want in (("champion as it is", {}, (0.11, 0.0)),
                           ("champion, same rate + decay", {"engram_lr": 1.0, "engram_decay": True}, (0.011, 0.15))):
    cfg = common.plan("sink512_engram_share118_lr10")
    cfg.update(extra)
    m = hb.build(cfg, device="cpu")
    opts = m.make_optimizers("muon", cfg["lr"])
    for o in opts:   # the same rule as nls_lab.py: every group with decay > 0 (and no fixed decay of its own) gets cfg["wd"]
        for g in o.param_groups:
            if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):
                g["weight_decay"] = cfg["wd"]
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    tok = id(dict(m.named_parameters())["tokens.weight"])
    eng = [(round(g["lr"], 6), g["weight_decay"]) for o in opts for g in o.param_groups if any(id(p) in tables for p in g["params"])]
    rest = [(round(g["lr"], 6), g["weight_decay"]) for o in opts for g in o.param_groups if any(id(p) == tok for p in g["params"])]
    size = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.loop_m.values())
    good = eng == [want] and size == 48_898_844
    ok &= good
    print(f"{label:28} Engram tables (rate, decay) {eng} want {want} | word-piece table {rest} | size {size:,} | "
          f"{'OK' if good else 'WRONG'}")
    del m, opts
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
