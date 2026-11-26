"""Build 50M test configs on the CPU (no GPU, no training) and count their parameters three ways."""
import json, os, sys
os.environ["EVAL_CPU"] = "1"
R = "D:/Code_secondary/llm-demo/research"
for p in ("", "/nls", "/nls/mech"):
    sys.path.insert(0, R + p)
import arch, base, loopslot5
T = R + "/492m/test50m/"

def build(cfg):
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=cfg.get("ctx", 256), modern=False, engram=tuple(cfg.get("engram") or ()), vocab=4096,
              **{k: v for k, v in cfg.items() if k in fields and k != "context"})
    return base.make(loopslot5.Model, "1m", device="cpu", **kw, **{k: v for k, v in cfg["args"].items() if k != "fast_muon"},
                     fast_muon=cfg["args"].get("fast_muon", False))

def counts(cfg):
    m = build(cfg)
    tot = sum(p.numel() for p in m.parameters())
    lm = sum(p.numel() for p in m.loop_m.values())
    ld = sum(p.numel() for p in m.loop_d.values())
    eng = sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram"))
    return dict(training=tot, like500=tot - lm, file=tot - ld, engram=eng)

cfg = lambda plan: json.load(open(T + plan + ".json"))[0]["config"]
base_whole, base_sink = cfg("run_B2_s2"), cfg("run_D")
for name, c in (("whole", base_whole), ("sink", base_sink)):
    print(name, c["ffn"], counts(c))
mode = sys.argv[1] if len(sys.argv) > 1 else "scan"
if mode == "scan":
    for ffn in (1072,):
        c = dict(base_whole, ffn=ffn, engram=[1], engram_slots=1, engram_hashes=4, engram_dim=64)
        print("ffn", ffn, "engram with 1 slot", counts(c))
else:
    ffn, slots = int(sys.argv[2]), int(sys.argv[3])
    for name, c in (("whole", base_whole), ("sink", base_sink)):
        for loops in (False, True):
            e = dict(c, ffn=ffn, engram=[1], engram_slots=slots, engram_hashes=4, engram_dim=64,
                     args=dict(c["args"], **({"engram_loops": True} if loops else {})))
            print(name, "every loop" if loops else "once", counts(e))
