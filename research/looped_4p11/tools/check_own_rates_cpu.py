"""CPU check (28 Nov, the owner's own rates): build the plan as training does, then read every optimiser group and
check each kind of weight gets exactly the owner's rate and decay. Also checks an earlier loop-matched plan is unchanged.
    python -P work/scratch/tools/check_own_rates_cpu.py"""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
common = hb.common


def kinds(m):
    """param id -> kind, by what the weight is."""
    names = {id(p): n for n, p in m.named_parameters()}
    tables = {id(p) for n, p in m.named_parameters() if n in m.table_params()}
    readers, scales = set(), set()
    for p in range(m.passes):
        r = m._reader(p)
        readers |= {id(r.k.weight), id(r.v.weight)}
        scales |= {id(r.qn.weight), id(r.kn.weight)}
    loopd = {id(q) for q in m.loop_d.values()}
    out = {}
    for pid, n in names.items():
        out[pid] = ("engram table" if pid in tables else "engram reader matrices" if pid in readers
                    else "engram reader scale values" if pid in scales else "each loop's changes" if pid in loopd
                    else "word-piece embeddings" if n in ("tokens.weight", "out.weight", "places.weight") else None)
    return out, names


def groups(name, wd):
    cfg = common.plan(name)
    m = hb.build(cfg, device="cpu", seed=1)
    opts = m.make_optimizers("muon", cfg["lr"])
    for o in opts:   # the harness's wd rule (nls_lab.py): every decayed group without its own decay gets cfg["wd"]
        for g in o.param_groups:
            if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):
                g["weight_decay"] = wd
    kind, names = kinds(m)
    seen = {}
    for o in opts:
        muon = type(o).__name__ != "AdamW"
        for g in o.param_groups:
            for p in g["params"]:
                k = kind[id(p)] or ("main matrices" if muon else "norms and other small")
                seen.setdefault(k, set()).add((round(g["base_lr"], 6), round(g["weight_decay"], 6)))
    return seen


WANT = {"main matrices": (0.0055, 0.15), "each loop's changes": (0.0055, 0.15), "word-piece embeddings": (0.011, 0.15),
        "engram table": (0.0055, 0.0), "engram reader matrices": (0.011, 0.15), "engram reader scale values": (0.011, 0.0),
        "norms and other small": (0.011, 0.0)}
ok = True
seen = groups("loop14x476_whole_engloopmatched_dense_ownrates_text2qa_s1", 0.15)
print("the new plan (rate / decay):")
for k, want in WANT.items():
    got = seen.get(k, set())
    good = got == {want}
    ok &= good
    print(f"  {k:28} {sorted(got)}  want {want}  {'OK' if good else 'WRONG'}")
extra = set(seen) - set(WANT)
if extra:
    ok = False
    print("  kinds not in the owner's list:", extra)
old = groups("loop14x476_lb512_engloopmatched_dense_text2qa_s1", 0.15)   # an earlier plan: must be as before
good = old["main matrices"] == {(0.011, 0.15)} and old["engram reader matrices"] == {(0.022, 0.075)} and old["engram table"] == {(0.022, 0.075)}
ok &= good
print(f"an earlier loop-matched plan unchanged: main {sorted(old['main matrices'])}, readers {sorted(old['engram reader matrices'])}, "
      f"table {sorted(old['engram table'])}  {'OK' if good else 'WRONG'}")
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
