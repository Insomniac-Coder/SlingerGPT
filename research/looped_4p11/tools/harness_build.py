"""The model of a run plan, built exactly as the training harness builds it (nls_lab.one, lines 97-101):
the Engram comes in when the plan has "engram", with the size entry's layer list, as in training."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\research\492m\test50m\audit\tests")
import common  # noqa: E402  (paths, GPU memory cap)
import torch  # noqa: E402
arch, base, lab, loopslot5 = common.arch, common.base, common.lab, common.loopslot5


def build(cfg, model=None, device="cuda", seed=1):
    s = dict(lab.SETUPS["1m"], body="1m", cfg={"vocab": 4096})   # the "1m-bpe4096-1g" size entry (nls_lab.one)
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=cfg["ctx"], modern=False, engram=s["engram"] if cfg.get("engram") else (), **s["cfg"])
    kw.update({k: v for k, v in cfg.items() if k in fields})
    torch.manual_seed(seed)
    if model is None:   # 28 Nov: a plan without "mech" is the plain model, as in nls_lab.one (the pico-style design)
        model = loopslot5.Model if cfg.get("mech") else base.Model
    return base.make(model, s["body"], device=device, **kw, **cfg.get("args", {}))


common.build = build   # time_update.py and the tests then build Engram plans with their Engram
