"""GPU: the speed changes of 25 Nov (third round). One short job per part, one at a time, each under `timeout 900`:

    python -P test_speed_phase_gpu.py gqa           FlexAttention reading 3 key/value heads for 6 query heads as they
                                                    are = the same attention on copies of them (output, gradients)
    python -P test_speed_phase_gpu.py ahead PLAN    Model.compile_ahead: builds the programs for 2, 3 and 4 loops
                                                    before the clock, changes nothing, and no later update compiles
    python -P test_speed_phase_gpu.py graphs PLAN CHUNKS    CUDA graphs (cfg "cuda_graphs"): one update's gradients
                                                    against the same update without graphs; memory held
    python -P test_speed_phase_gpu.py flow PLAN CHUNKS      a run's stages with CUDA graphs (compile_ahead, every
                                                    loop switch-on, scoring in between): memory held at each stage
"""
import gc
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.utils import calculate_time_spent

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets the GPU memory cap)
from common import arch, loopslot5  # noqa: E402

torch._dynamo.config.fail_on_recompile_limit_hit = True
STEP16 = 2 ** -8   # one 16-bit rounding step of a number, as a share of it (the largest; 2^-9 on average)


def gqa():
    torch.manual_seed(0)
    b, t, hd = 4, 1024, 64
    for window, sink in ((256, False), (0, True), (512, True)):
        blk = SimpleNamespace(window=window)
        if sink:
            blk.sink = torch.randn(6, device="cuda", requires_grad=True)
        q = torch.randn(b, 6, t, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k, v = (torch.randn(b, 3, t, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
        mask = arch.block_mask(t, window, "cuda")
        shared = torch.compile(lambda q, k, v: arch.attend(blk, q, k, v, mask))
        copied = torch.compile(lambda q, k, v: arch.attend(blk, q, *arch.per_query_head(q, k, v), mask))
        outs, grads = [], []
        for fn in (shared, copied):
            for x in (q, k, v):
                x.grad = None
            outs.append(fn(q, k, v))
            (outs[-1].float() * torch.linspace(-1, 1, hd, device="cuda")).sum().backward()
            grads.append([x.grad.float().clone() for x in (q, k, v)])
        gaps = [float((a - c).abs().max() / c.abs().max()) for a, c in zip(*grads)]
        out = float((outs[0].float() - outs[1].float()).abs().max())
        print(f"look-back {window or 'all'}, sink {sink}: output gap {out:.1e}; gradient gaps (largest difference / largest value) "
              f"q {gaps[0]:.1e}, k {gaps[1]:.1e}, v {gaps[2]:.1e}")
        # the output and the queries' gradient: the same sums. Keys and values: each shared head's gradient is the
        # sum over its 2 query heads, added inside the routine in 32-bit and rounded once; with copies, 2 rounded
        # 16-bit gradients are added. So up to about 2 rounding steps apart.
        assert out == 0 and gaps[0] == 0 and max(gaps[1:]) < 2 * STEP16
    print("shared key/value heads OK")


def versions():
    return len(_debug_get_cache_entry_list(loopslot5.Model.features.__code__))


def one_update(model, opts, x, chunks, step, share, before=True):
    if before:
        with torch.no_grad():
            model.before_step(x[:, :-1], step, share)
    for o in opts:
        for g in o.param_groups:
            g["lr"] = g["base_lr"] * model.group_lr_factor(g, 0.5)
    for xs in x.chunk(chunks):
        loss, per = model.loss(xs[:, :-1], xs[:, 1:])
        (loss / chunks).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for o in opts:
        o.step()
        o.zero_grad(set_to_none=True)
    return float(loss)


def ahead(plan):
    cfg = common.plan(plan)
    model = common.build(cfg)
    opts = common.optimizers(model, cfg)
    model.compiled_features = torch.compile(model.features)
    torch.manual_seed(0)
    x = torch.randint(0, 4096, (32, cfg["ctx"] + 1), device="cuda")
    chunks = cfg["accum"]
    one_update(model, opts, x, chunks, 0, 0.0)                       # the harness's first pass: 1 loop on
    with torch.no_grad():
        model.before_step(x[:, :-1], 0, 0.0)
    state = lambda: {name: t.detach().clone() for name, t in list(model.named_parameters()) + list(model.named_buffers())}
    was, built = state(), calculate_time_spent().get("total_wall_time", 0.0)
    xs = x.chunk(chunks)[0]
    model.compile_ahead(xs[:, :-1], xs[:, 1:])
    built = calculate_time_spent().get("total_wall_time", 0.0) - built
    now = state()
    changed = [name for name in was if not torch.equal(was[name], now[name])]
    grads = sum(p.grad is not None for p in model.parameters())
    print(f"run {plan}: compile_ahead built the programs for {model.passes - 1} more loop counts in {built:.0f} s; weights and buffers "
          f"changed: {len(changed)} of {len(was)} {changed[:4]}; gradients left: {grads}; loops on {model.loops_on}; versions {versions()}")
    assert not changed and not grads and model.loops_on == 1 and versions() == model.passes
    one_update(model, opts, x, chunks, 0, 0.0, before=False)         # the pass compile_ahead sits in
    for step, share in ((2000, 0.25), (4000, 0.5), (6000, 0.75), (6400, 0.8)):
        built = calculate_time_spent().get("total_wall_time", 0.0)
        loss = one_update(model, opts, x, chunks, step, share)
        built = calculate_time_spent().get("total_wall_time", 0.0) - built
        print(f"   share {share}: {model.loops_on} loops on, loss {loss:.3f}, seconds spent compiling in this update: {built:.2f}")
        assert built == 0 and versions() == model.passes
    print("compile ahead OK")


def graphs(plan, chunks):
    """One update's gradients (4 loops on, rounding on) from the same start on the same batch: twice without CUDA
    graphs, then with them: every gradient must have the same bits each time (since section 31; before, cuDNN's
    attention gradient and the piece table's did not repeat). Then with graphs but without the gradient clone, which
    must stop with PyTorch's error, not go on."""
    torch.cuda.set_per_process_memory_fraction(0.75)   # CUDA graphs keep memory to themselves: stay well inside the card
    cfg, chunks, card = common.plan(plan), int(chunks), torch.cuda.mem_get_info()[1]

    def gradients(mode, clone=True):
        model = common.build(cfg)
        model.compiled_features = torch.compile(model.features, mode=mode) if mode else torch.compile(model.features)
        torch.manual_seed(0)
        x = torch.randint(0, 4096, (32, cfg["ctx"] + 1), device="cuda")
        for step in (1, 2, 3):   # the third update's gradients: graphs warm up in the first pass, record in the second
            with torch.no_grad():
                model.before_step(x[:, :-1], step, 0.8)
            owned = set()
            for c, xs in enumerate(x.chunk(chunks)):
                loss, per = model.loss(xs[:, :-1], xs[:, 1:])
                (loss / chunks).backward()
                if mode and clone and c < chunks - 1:
                    loopslot5.base.own_gradients(model, owned)
            out = {name: p.grad.float().cpu() for name, p in model.named_parameters() if p.grad is not None}
            for p in model.parameters():   # no optimiser step: every update starts from the same weights
                p.grad = None
        held = torch.cuda.memory_reserved()
        assert held < 0.8 * card, held
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        return out, held / 2 ** 30

    def apart(a, b):
        gaps = sorted(float((a[k] - b[k]).abs().max() / a[k].abs().max().clamp_min(1e-30)) for k in a)
        same = sum(torch.equal(a[k], b[k]) for k in a)
        print(f"   same bits {same} of {len(a)}; gap (largest difference / largest value) median {gaps[len(gaps) // 2]:.1e}, worst {gaps[-1]:.1e}", flush=True)
        return gaps[-1]

    ref, held = gradients(None)
    print(f"run {plan}, {chunks} chunks, without graphs: PyTorch holds {held:.2f} GB; a second time against the first:", flush=True)
    spread = apart(ref, gradients(None)[0])
    out, held = gradients("reduce-overhead")
    print(f"with CUDA graphs (PyTorch holds {held:.2f} GB) against without:", flush=True)
    gap = apart(ref, out)
    assert spread == 0 and gap == 0, (spread, gap)
    try:
        gradients("reduce-overhead", clone=False)
    except RuntimeError as e:
        print(f"with CUDA graphs but without the gradient clone: stops with an error, as it must ({str(e)[:110]})")
    else:
        raise AssertionError("gradients left in a graph's memory were not caught")
    print("CUDA graphs OK")


def flow(plan, chunks):
    """A run's stages with CUDA graphs, as the harness goes through them (nls_lab.one with cuda_graphs): the first
    passes, compile_ahead, then updates before and after every loop's switch-on, with held-out scoring and the probe
    after each stage. The memory PyTorch holds is printed at every stage; the job stops if it passes 80% of the card.
    After compile_ahead no update may compile anything."""
    torch.cuda.set_per_process_memory_fraction(0.75)
    cfg, chunks, card = common.plan(plan), int(chunks), torch.cuda.mem_get_info()[1]
    model = common.build(cfg)
    opts = common.optimizers(model, cfg)
    model.compiled_features = torch.compile(model.features, mode="reduce-overhead")
    torch.manual_seed(0)
    x = torch.randint(0, 4096, (32, cfg["ctx"] + 1), device="cuda")
    val = torch.randint(0, 4096, (16, cfg["ctx"] + 1), device="cuda")
    spent = lambda: calculate_time_spent().get("total_wall_time", 0.0)

    def update(step, share, compile_ahead=False):
        with torch.no_grad():
            model.before_step(x[:, :-1], step, share)
        if compile_ahead:
            xs = x.chunk(chunks)[0]
            model.compile_ahead(xs[:, :-1], xs[:, 1:])
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * model.group_lr_factor(g, 0.5)
        owned = set()
        for n, xs in enumerate(x.chunk(chunks)):
            loss, per = model.loss(xs[:, :-1], xs[:, 1:])
            (loss / chunks).backward()
            if n < chunks - 1:
                loopslot5.base.own_gradients(model, owned)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        return float(loss)

    update(0, 0.0)
    update(0, 0.0, compile_ahead=True)
    print(f"run {plan}, {chunks} chunks, CUDA graphs: after the first passes and compile_ahead PyTorch holds "
          f"{torch.cuda.memory_reserved() / 2 ** 30:.2f} GB; versions {versions()}", flush=True)
    assert versions() == model.passes
    for step, share in ((800, 0.1), (1920, 0.24), (2080, 0.26), (4080, 0.51), (6080, 0.76), (6400, 0.8)):
        built = spent()
        for _ in range(4):
            loss = update(step, share)
        built = spent() - built
        model.eval()
        with torch.no_grad():
            score = model.loss(val[:, :-1], val[:, 1:])[0].item()
        model.train()
        model.probe()
        held = torch.cuda.memory_reserved()
        print(f"   share {share}: {model.loops_on} loops on, loss {loss:.3f}, held-out {score:.3f}; compiling during the updates "
              f"{built:.2f} s; PyTorch holds {held / 2 ** 30:.2f} GB", flush=True)
        assert held < 0.8 * card and built == 0 and versions() == model.passes
    print("a run's stages with CUDA graphs OK")


if __name__ == "__main__":
    {"gqa": gqa, "ahead": ahead, "graphs": graphs, "flow": flow}[sys.argv[1]](*sys.argv[2:])
