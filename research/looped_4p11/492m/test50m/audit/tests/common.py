"""Shared set-up for the speed-fix tests in this folder (24 Nov). Each test is a script: `python -P test_<name>.py`
prints what it measured and ends with "... OK", or stops at a failed assert. GPU tests run one at a time.

audit/original holds the files as they were before the fixes; original("research_arch") imports one of them under
another name, so a test can run the old code and the new code side by side.
"""
import copy
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
AUDIT = Path(__file__).resolve().parents[1]
TEST50 = AUDIT.parent
ROOT = AUDIT.parents[3]
for p in ("research", "research/nls", "research/nls/mech"):
    sys.path.insert(0, str(ROOT / p))
import lab  # noqa: E402,F401  (on import: the per-process GPU memory cap, so nothing spills into shared system memory)
import arch  # noqa: E402
import base  # noqa: E402
import loopslot5  # noqa: E402


def original(name, **uses):
    """The file audit/original/<name>.py (e.g. "research_nls_mech_loopslot5") as a module named <name>.
    uses: imports to answer with other original files while it loads, e.g. grouped_mm="research_grouped_mm"."""
    if name not in sys.modules:
        swapped = {k: sys.modules.get(k) for k in uses}
        sys.modules.update({k: original(v) for k, v in uses.items()})
        try:
            spec = importlib.util.spec_from_file_location(name, AUDIT / "original" / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        finally:
            for k, v in swapped.items():
                if v is None:
                    del sys.modules[k]
                else:
                    sys.modules[k] = v
    return sys.modules[name]


def plan(name, small=False):
    """Run <name>'s settings (run_<name>.json). small: the same options on a 10-layer, 128-wide model, for the CPU."""
    cfg = copy.deepcopy(json.loads((TEST50 / f"run_{name}.json").read_text())[0]["config"])
    if small:
        cfg.update(layers=10, width=128, heads=2, kv_heads=1, ffn=352, ctx=64)
        cfg["args"]["stored"] = 2
    return cfg


def build(cfg, model=None, device="cuda", seed=1):
    """The model of a run plan, built as the harness (nls_lab.one) builds it."""
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=cfg["ctx"], modern=False, engram=(), vocab=4096)
    kw.update({k: v for k, v in cfg.items() if k in fields})
    torch.manual_seed(seed)
    return base.make(model or loopslot5.Model, "1m", device=device, **kw, **cfg["args"])


def optimizers(model, cfg):
    """The run's optimisers with its weight decay, at the full learning rate."""
    opts = model.make_optimizers("muon", cfg["lr"])
    for o in opts:
        for g in o.param_groups:
            if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):
                g["weight_decay"] = cfg["wd"]
    return opts


def no_waits(fn):
    """Runs fn() with PyTorch set to raise an error if the processor ever waits for the GPU."""
    torch.cuda.set_sync_debug_mode("error")
    try:
        return fn()
    finally:
        torch.cuda.set_sync_debug_mode(0)
