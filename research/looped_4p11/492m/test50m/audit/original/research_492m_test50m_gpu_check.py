"""Short GPU check (24 Nov) before the 50M test runs B-G: FlexAttention's gradients (local layers, sink) against the
written-out maths, then a few compiled training steps of each run's model at full 50M size, with their speed.

    python -P research/492m/test50m/gpu_check.py [B C D E F G]
"""
import json
import math
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
for p in ("research", "research/nls", "research/nls/mech"):
    sys.path.insert(0, str(ROOT / p))
import arch  # noqa: E402
import base  # noqa: E402
import lab  # noqa: E402,F401  (GPU memory cap)
import loopslot5  # noqa: E402

HERE = Path(__file__).resolve().parent


class Blk:
    pass


def flex_grads():
    # full float32 multiplies (no TF32, which alone gives gaps of about 3e-3); restored afterwards
    old = torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    worst = 0.0
    for window, use_sink in ((256, False), (256, True), (0, True)):
        q, k, v = (torch.randn(2, 6, 1024, 64, device="cuda", requires_grad=True) for _ in range(3))
        sink = torch.randn(6, device="cuda", requires_grad=True) if use_sink else None
        blk = Blk()
        blk.window = window
        if use_sink:
            blk.sink = sink
        a = torch.compile(arch.attend)(blk, q, k, v)
        r = arch.masked_attention(q, k, v, window, sink)
        wrt = [q, k, v] + ([sink] if use_sink else [])
        ga = torch.autograd.grad(a.float().square().sum(), wrt)
        gr = torch.autograd.grad(r.float().square().sum(), wrt)
        rel = max(float((x - y).abs().max() / y.abs().max()) for x, y in zip(ga, gr))
        out = float((a - r).abs().max())
        worst = max(worst, rel)
        print(f"flex look-back {window or 'all'}, sink {use_sink}: output {out:.1e}, gradients (largest gap / largest value) {rel:.1e}")
    torch.backends.cuda.matmul.allow_tf32 = old[0]
    torch.set_float32_matmul_precision(old[1])
    assert worst < 1e-4, worst


def experts_check():
    """The GPU's grouped 16-bit expert multiply (with padding to a multiple of 8) against the CPU one-expert-at-a-time
    version in 32-bit: outputs and gradients, at the 50M test model's expert width (74) and the 500M's (248)."""
    torch.backends.cuda.matmul.allow_tf32 = False   # the picker in true 32-bit on both sides
    for w, ffn in ((384, 1184), (512, 16 * 248)):
        c = arch.Cfg(**{**arch.CONFIGS["1m"], "vocab": 512, "width": w, "heads": w // 64, "ffn": ffn, "experts": 16,
                        "expert_k": 4, "modern": False, "rope": True, "qknorm": True, "swiglu": True})
        torch.manual_seed(0)
        blk = arch.Block(c)
        for p in blk.parameters():
            torch.nn.init.normal_(p, std=0.05)
        x = torch.randn(4, 256, w)
        outs, grads = [], []
        for dev in ("cpu", "cuda"):
            b2 = blk.to(dev)
            xi = x.to(dev).requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                y = arch.experts_ffn(b2, xi, b2.up.weight, b2.up.bias, b2.down.weight, b2.down.bias)
            gr = torch.autograd.grad(y.float().square().sum(), [xi, b2.up.weight, b2.up.bias, b2.down.weight, b2.down.bias, b2.router.weight])
            outs.append(y.float().cpu())
            grads.append([t.float().cpu() for t in gr])
        d = float((outs[0] - outs[1]).abs().max() / outs[0].abs().max())
        dg = max(float((a - b).abs().max() / a.abs().max()) for a, b in zip(*grads))
        print(f"experts, width {ffn // 16}: GPU grouped 16-bit vs CPU 32-bit: output {d:.1e}, gradients {dg:.1e} (gap / largest value)")
        assert d < 3e-2 and dg < 5e-2
    torch.backends.cuda.matmul.allow_tf32 = True


def sync_check():
    """The experts' forward and backward must never make the processor wait for the GPU."""
    c = arch.Cfg(**{**arch.CONFIGS["1m"], "vocab": 512, "width": 384, "heads": 6, "ffn": 1184, "experts": 16,
                    "expert_k": 4, "modern": False, "rope": True, "qknorm": True, "swiglu": True})
    blk = arch.Block(c).cuda()
    x = torch.randn(8, 1024, 384, device="cuda", requires_grad=True)
    for _ in range(2):   # the first call compiles the Triton routines (which may wait once); the second must not
        torch.cuda.set_sync_debug_mode("error" if _ else 0)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = arch.experts_ffn(blk, blk.n2(x), blk.up.weight, blk.up.bias, blk.down.weight, blk.down.bias)
            y.float().square().mean().backward()
        finally:
            torch.cuda.set_sync_debug_mode(0)
    print("experts: no step waits for the processor (forward and backward)")


def steps(name, cfg, n=6):
    s = dict(lab.SETUPS["1m"])
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=cfg["ctx"], modern=False, engram=(1,) if cfg.get("engram") else (), vocab=4096)
    kw.update({k: v for k, v in cfg.items() if k in fields})
    torch.manual_seed(1)
    model = base.make(loopslot5.Model, "1m", **kw, **cfg["args"])
    opts = model.make_optimizers("muon", cfg["lr"])
    import os   # GC_MODE=reduce-overhead: CUDA graphs (the GPU jobs recorded once, then replayed with one launch)
    model.compiled_features = torch.compile(model.features, mode=os.environ.get("GC_MODE") or None)
    batch = s["batch"] * s["ctx"] // cfg["ctx"]
    x = torch.randint(0, 4096, (batch, cfg["ctx"] + 1), device="cuda")
    times = []
    for i in range(n):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            model.before_step(x[:, :-1], i, 0.8)   # all 4 loops on
        tot = 0.0
        for xs in x.chunk(cfg["accum"]):
            if os.environ.get("GC_MODE"):
                torch.compiler.cudagraph_mark_step_begin()   # a new replay: the last one's outputs may be reused
            loss, _ = model.loss(xs[:, :-1], xs[:, 1:])
            (loss / cfg["accum"]).backward()
            if os.environ.get("GC_MODE") and xs.data_ptr() == x.data_ptr():   # first chunk: gradients out of the
                for p_ in model.parameters():                                    # recorded memory (CUDA graphs)
                    if p_.grad is not None:
                        p_.grad = p_.grad.clone()
            tot += loss.item() / cfg["accum"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        assert math.isfinite(tot), f"{name}: loss {tot}"
    per = sum(times[2:]) / len(times[2:])
    if getattr(model, "exact_share", 0):   # exact copies: their share of all stored slots after the last step
        n_exc = sum(int(getattr(model, f"exc_{k}").sum()) for k in model.loop_m)
        num = sum(getattr(model, f"exc_{k}").numel() for k in model.loop_m)
        print(f"run {name}: exact copies {n_exc:,} of {num:,} slots = {100 * n_exc / num:.3f}% (allowed {100 * model.exact_share:.3f}%)")
    print(f"run {name}: {n} compiled steps OK, loss {tot:.3f}, {per:.2f} s per update after compiling "
          f"(8,000 updates = {per * 8000 / 60:.0f} min), peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    del model, opts
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    flex_grads()
    experts_check()
    sync_check()
    for name in sys.argv[1:]:
        plan = json.loads((HERE / f"run_{name}.json").read_text())
        steps(name, plan[0]["config"])
