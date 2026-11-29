"""CPU check (28 Nov): "engram_decay": false gives the loop-matched Engram table no weight decay; the earlier
loop-matched plans (engram_decay true) keep the loops' 0.075. Builds each plan as training does and reads the
optimiser group that holds the table.
    python -P work/scratch/tools/check_engram_nodecay_cpu.py"""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common

ok = True
for name, want in (("loop14x476_lb512_engloopmatched_dense_text2qa_s1", 0.075),
                   ("loop14x476_whole_engloopmatched_dense_nodecay_text2qa_s1", 0.0)):
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu", seed=cfg.get("seed", 1))
    opts = m.make_optimizers("muon", cfg["lr"])
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    got = [g["weight_decay"] for o in opts for g in o.param_groups if any(id(p) in tables for p in g["params"])]
    good = len(got) == 1 and abs(got[0] - want) < 1e-12
    ok &= good
    print(f"{name}: table weight decay {got} (want {want}) {'OK' if good else 'WRONG'}", flush=True)
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
