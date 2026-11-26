"""GPU: every text length of the 500M schedule (1,024 / 2,048 / 4,096 / 16,384), the rotary base switch and the
document mask of its long-document phase, on a small model with the 500M's options (local layers looking back 1,024,
global layers, sink, experts, exact copies, loop growing).

In parts, each in its own process, smallest first (the first version of this test hung the laptop at 16,384):

    python -P test_lengths_gpu.py                       all parts in order; stops at the first that fails
    python -P test_lengths_gpu.py tables                rotary tables (CPU): sized for 16,384; their error against a
                                                        64-bit reference; rewritten in place; carried by a saved state
    python -P test_lengths_gpu.py rope                  the rotary base switched mid-run: no compile, the same time
    python -P test_lengths_gpu.py masks                 the compiled block mask = the uncompiled one (1,024 and 2,048)
    python -P test_lengths_gpu.py attention LENGTH      the attention routine against the written-out maths: local
                                                        look-back, sink, document mask (16,384: 256 sampled positions)
    python -P test_lengths_gpu.py sink16                the sink's factor in 16-bit, new code against old ([20])
    python -P test_lengths_gpu.py layouts               every mix of sink / local layers / document mask compiles and
                                                        trains (1,024): run C's layout (local layers, no sink) and
                                                        document masks on layers without a sink failed to compile
                                                        while the masks were built inside the compiled forward pass
    python -P test_lengths_gpu.py model LENGTH          the whole model, compiled, 2 updates at that length
    python -P test_lengths_gpu.py switch                the model through the schedule up to 4,096 with updates: one
                                                        compile per (length, loops on), none for a new rotary base

Every step writes a line to lengths_progress.log before and after (flushed to disk), so a hang shows where.
"""
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets the GPU memory cap)
import replicas  # noqa: E402
from common import arch  # noqa: E402

LOOK = 1024
LOG = Path(__file__).with_name("lengths_progress.log")


def note(text):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {text}\n")
        f.flush()
        os.fsync(f.fileno())


def config():
    cfg = common.plan("G", small=True)
    cfg.update(ctx=16384, local_window=LOOK, global_layers=[2, 4, 6, 8, 9], attn_sink=True)
    return cfg


def tables():
    """The rotary tables: worked out in 64-bit since 25 Nov (owner). Error at every position up to 16,384 against a
    64-bit reference, new code and the code before the fixes (32-bit angles); rewritten in place; carried by a saved
    state; the time to build them."""
    old_arch = common.original("research_arch", grouped_mm="research_grouped_mm")
    cfg = config()
    small = common.build(cfg, device="cpu")
    cos, sin = small.cos, small.sin
    kw = {**old_arch.CONFIGS["1m"], "width": 128, "heads": 2, "context": 16384, "rope": True, "modern": False}
    old = old_arch.GPT(old_arch.Cfg(**kw))                                  # (the old code: base 10,000 only)
    for base in (1e4, 1e6):
        t0 = time.perf_counter()
        small.set_rope_base(base)
        build_ms = (time.perf_counter() - t0) * 1e3
        ang = torch.outer(torch.arange(16384, dtype=torch.float64), 1.0 / base ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
        new_err = max(float((small.cos.double() - ang.cos()).abs().max()), float((small.sin.double() - ang.sin()).abs().max()))
        ang32 = torch.outer(torch.arange(16384), 1.0 / base ** (torch.arange(0, 64, 2) / 64))   # the old way, at this base
        old_err = max(float((ang32.cos().double() - ang.cos()).abs().max()), float((ang32.sin().double() - ang.sin()).abs().max()))
        worst_at = int((ang32.cos().double() - ang.cos()).abs().amax(1).argmax())
        print(f"rotary tables, base {base:.0e}, positions 0-16,383: largest error against the 64-bit reference: now {new_err:.1e}, "
              f"worked out in 32-bit (before) {old_err:.1e} (worst at position {worst_at}); building them takes {build_ms:.1f} ms")
        assert new_err < 4e-8 and old_err > 20 * new_err and small.cos is cos and small.sin is sin
        if base == 1e4:
            assert torch.equal(ang32.cos(), old.cos) and torch.equal(ang32.sin(), old.sin)   # "before" is the old code's table
            first = float((small.cos[:1024] - old.cos[:1024]).abs().max())
            print(f"   the first 1,024 positions (the 50M runs' window) against the old table: largest change {first:.1e}")
    other = common.build(cfg, device="cpu")
    replicas.load_training_state(other, common.optimizers(other, cfg), replicas.training_state(small, common.optimizers(small, cfg)))
    carried = torch.equal(other.cos, small.cos) and other.c.rope_base == 1e6
    print(f"rotary tables {tuple(small.cos.shape)}, {small.cos.dtype}: rewritten in place: True; base carried by a saved state: {carried}")
    assert carried and small.cos.dtype == torch.float32


def masks():
    from torch.nn.attention.flex_attention import create_block_mask
    for t, window in ((1024, 256), (1024, 0), (2048, 1024)):
        def mask_mod(b, h, qi, kv):
            ok = kv <= qi
            if window:
                ok = ok & (qi - kv < window)
            return ok
        new, ref = arch.block_mask(t, window, "cuda"), create_block_mask(mask_mod, None, None, t, t, device="cuda")
        same = all((a is None and b is None) or (torch.is_tensor(a) and torch.equal(a, b)) or a == b
                   for a, b in zip(new.as_tuple()[:-1], ref.as_tuple()[:-1]))
        print(f"block mask, length {t}, look-back {window or 'all'}: compiled = uncompiled: {same}")
        assert same


def reference_rows(q, k, v, rows, window, sink, doc):
    """masked_attention's maths for the query positions `rows` only (a full table at 16,384 would not fit)."""
    t, d = q.shape[2], q.shape[3]
    s = (q[:, :, rows] @ k.transpose(-1, -2)).float() / math.sqrt(d)                       # (b, h, rows, t)
    j = torch.arange(t, device=q.device).view(1, -1)
    ok = (j <= rows.view(-1, 1)) & ((rows.view(-1, 1) - j < window) if window else True)
    ok = ok & (doc[:, rows][:, :, None] == doc[:, None, :]) if doc is not None else ok.expand(q.shape[0], -1, -1)
    s = s.masked_fill(~ok[:, None], float("-inf"))
    if sink is not None:
        s = torch.cat([sink.float().view(1, -1, 1, 1).expand(s.shape[0], -1, s.shape[2], 1), s], -1)
        v = torch.cat([v.new_zeros(v.shape[0], v.shape[1], 1, v.shape[3]), v], 2)
    return torch.softmax(s, -1).to(v.dtype) @ v


class Layer:
    pass


def attention(t):
    torch.backends.cuda.matmul.allow_tf32 = False       # 32-bit against 32-bit, as gpu_check.flex_grads
    torch.set_float32_matmul_precision("highest")
    attend = torch.compile(arch.attend)
    torch.manual_seed(0)
    for window, use_sink, docs in ((LOOK, True, False), (LOOK, True, True), (0, False, True), (0, True, False)):
        case = f"length {t:,}, look-back {window or 'all'}, sink {use_sink}, documents {docs}"
        note(f"start attention {case}")
        q, k, v = (torch.randn(1, 2, t, 64, device="cuda", requires_grad=True) for _ in range(3))
        sink = torch.randn(2, device="cuda", requires_grad=True) if use_sink else None
        idx = torch.randint(1, 4096, (1, t), device="cuda")
        idx[torch.rand(idx.shape, device="cuda") < 1 / 500] = 0
        end = (idx == 0).int()
        doc = end.cumsum(1) - end if docs else None
        blk = Layer()
        blk.window = window
        if use_sink:
            blk.sink = sink
        out = attend(blk, q, k, v, arch.document_mask(idx, window, 0) if docs else None)
        wrt = [q, k, v] + ([sink] if use_sink else [])
        ga = torch.autograd.grad(out.float().square().sum(), wrt)
        if t <= 4096:
            ref = arch.masked_attention(q, k, v, window, sink, arch.document_mask(idx.cpu(), window, 0).cuda() if docs else None)
            gr = torch.autograd.grad(ref.float().square().sum(), wrt)
            grads = max(float((x - y).abs().max() / y.abs().max()) for x, y in zip(ga, gr))
            gap = float((out - ref).abs().max())
        else:
            rows = torch.randperm(t, device="cuda")[:256].sort().values
            with torch.no_grad():
                gap = float((out[:, :, rows] - reference_rows(q, k, v, rows, window, sink, doc)).abs().max())
            grads = float("nan")   # (the backward pass ran; its values are checked up to 4,096)
        print(f"attention, {case}: output {gap:.1e}, gradients {grads:.1e}, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        note(f"done  attention {case}")
        assert gap < 2e-4 and not grads > 1e-4


def updates(model, opts, window, share, rope, masked, step):
    """2 updates at one setting; returns (loss, compiles on the 1st and 2nd update, peak GB, next step)."""
    graphs = lambda: torch._dynamo.utils.counters["stats"]["unique_graphs"]
    model.set_rope_base(rope)
    model.doc_end = 0 if masked else None
    torch.cuda.reset_peak_memory_stats()
    compiles = []
    for _ in range(2):
        note(f"start update {step + 1}: window {window}, share {share}, documents masked {masked}")
        x = torch.randint(1, 4096, (max(1, 4096 // window), window + 1), device="cuda", generator=torch.Generator(device="cuda").manual_seed(step))
        if masked:
            x[:, ::1500] = 0
        step += 1
        before = graphs()
        with torch.no_grad():
            model.before_step(x[:, :-1], step, share)
        loss, _ = model.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        compiles.append(graphs() - before)
        assert torch.isfinite(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        note(f"done  update {step}")
    return float(loss), compiles, torch.cuda.max_memory_allocated() / 2 ** 30, step


def build():
    torch._dynamo.config.recompile_limit = 10   # as research/492m/bench_cloud.py
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    cfg = config()
    model = common.build(cfg)
    model.compiled_features = torch.compile(model.features)
    return model, common.optimizers(model, cfg)


def model_at(window):
    model, opts = build()
    share, rope, masked = {1024: (0.12, 1e4, False), 2048: (0.4, 1e4, False), 4096: (0.86, 1e4, False), 16384: (0.99, 1e6, True)}[window]
    loss, compiles, peak, _ = updates(model, opts, window, share, rope, masked, 0)
    print(f"model, window {window:,}, {model.loops_on} loop(s), rotary base {rope:.0e}, documents masked {masked}: loss {loss:.3f}, "
          f"compiles on the 1st / 2nd update {compiles}, peak {peak:.2f} GB")
    assert compiles[0] > 0 and compiles[1] == 0
    if window == 1024:   # compiled against uncompiled on the same weights and text
        x = torch.randint(1, 4096, (4, 1025), device="cuda")
        with torch.no_grad():
            model.before_step(x[:, :-1], 3, share)
            a = float(model.loss(x[:, :-1], x[:, 1:])[0])
            model.compiled_features = None
            b = float(model.loss(x[:, :-1], x[:, 1:])[0])
        print(f"   compiled against uncompiled loss: {abs(a - b):.1e}")
        assert abs(a - b) < 2e-2


def layouts():
    for name, extra, docs in (("sink, documents", dict(attn_sink=True), True), ("local layers, no sink (run C's layout)", dict(local_window=256, global_layers=[2]), False),
                              ("local layers, no sink, documents", dict(local_window=256, global_layers=[2]), True), ("no sink, no local layers, documents", {}, True)):
        note(f"start layout {name}")
        torch._dynamo.reset()
        cfg = common.plan("B", small=True)
        cfg.update(ctx=1024, **extra)
        model = common.build(cfg)
        model.compiled_features = torch.compile(model.features)
        model.doc_end = 0 if docs else None
        x = torch.randint(1, 4096, (2, 1025), device="cuda")
        x[:, ::300] = 0
        with torch.no_grad():
            model.before_step(x[:, :-1], 1, 0.9)
        loss, _ = model.loss(x[:, :-1], x[:, 1:])
        loss.backward()
        with torch.no_grad():   # the document mask does change what the model sees
            model.doc_end = None if docs else 0
            other = float(model.loss(x[:, :-1], x[:, 1:])[0])
        print(f"layout: {name}: compiled, loss {float(loss):.4f}, every weight has a gradient: {all(p.grad is not None for p in model.parameters())}; "
              f"loss with the document mask {'off' if docs else 'on'} instead: {other:.4f}", flush=True)
        note(f"done  layout {name}")
        assert torch.isfinite(loss) and all(p.grad is not None for p in model.parameters()) and other != float(loss)


def rope():
    """The rotary base switched mid-run (window 1,024, 4 loops on): nothing compiled again, the same time per update."""
    model, opts = build()
    _, first, _, step = updates(model, opts, 1024, 0.86, 1e4, False, 0)
    times = {}
    for base in (1e4, 1e6):
        _, compiles, _, step = updates(model, opts, 1024, 0.86, base, False, step)
        assert compiles == [0, 0], compiles
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            _, compiles, _, step = updates(model, opts, 1024, 0.86, base, False, step)
        torch.cuda.synchronize()
        times[base] = (time.perf_counter() - t0) / 6
        assert compiles == [0, 0]
    print(f"rotary base switched from 1e4 to 1e6 mid-run: compiles at the start {first}, after the switch [0, 0]; time per update "
          f"{times[1e4] * 1e3:.1f} ms at 1e4, {times[1e6] * 1e3:.1f} ms at 1e6")


def switch():
    model, opts = build()
    step, seen = 0, set()
    for window, share, rope in ((1024, 0.12, 1e4), (1024, 0.28, 1e4), (2048, 0.4, 1e4), (2048, 0.56, 1e4), (4096, 0.68, 1e4),
                                (4096, 0.86, 1e4), (4096, 0.86, 1e6), (2048, 0.56, 1e4)):
        loss, compiles, peak, step = updates(model, opts, window, share, rope, False, step)
        new = (window, model.loops_on) not in seen
        seen.add((window, model.loops_on))
        print(f"switch to window {window:,}, {model.loops_on} loop(s), rotary base {rope:.0e}: loss {loss:.3f}, compiles on the 1st / 2nd "
              f"update {compiles}, peak {peak:.2f} GB", flush=True)
        assert compiles[1] == 0 and (compiles[0] > 0) == new, (compiles, new)


def sink16(t):
    """Finding [20] (owner, 24 Nov): the sink's factor multiplied in 32-bit and rounded once. In 16-bit, as training
    runs: the new attend() and the code before the change against the written-out maths in 32-bit; and their time."""
    old_arch = common.original("research_arch", grouped_mm="research_grouped_mm")
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, t, 64, device="cuda").bfloat16() for _ in range(3))
    blk = Layer()
    blk.window, blk.sink = LOOK, torch.randn(2, device="cuda")
    mask = arch.block_mask(t, LOOK, "cuda")
    rows = torch.arange(t, device="cuda") if t <= 4096 else torch.randperm(t, device="cuda")[:256].sort().values
    with torch.no_grad():
        ref = reference_rows(q.float(), k.float(), v.float(), rows, LOOK, blk.sink, None)
        gaps, times = {}, {}
        for label, fn in (("new", torch.compile(arch.attend)), ("old", torch.compile(old_arch.attend))):
            note(f"start sink in 16-bit, length {t}, {label} code")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(3):   # (the old code compiles twice: its one-time warning, see fix 10)
                    out = fn(blk, q, k, v, mask)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(20):
                    fn(blk, q, k, v, mask)
                torch.cuda.synchronize()
            times[label] = (time.perf_counter() - t0) * 50
            gaps[label] = float((out[:, :, rows].float() - ref).abs().mean())
            note(f"done  sink in 16-bit, length {t}, {label} code")
        if t == 1024:   # uncompiled (as scoring runs it)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gaps["new, uncompiled"] = float((arch.attend(blk, q, k, v, mask).float() - ref).abs().mean())
                gaps["old, uncompiled"] = float((old_arch.attend(blk, q, k, v, mask).float() - ref).abs().mean())
    print(f"sink in 16-bit, length {t:,}: average gap to the 32-bit written-out maths: " + ", ".join(f"{k_} {g:.3e}" for k_, g in gaps.items())
          + f"; time per call new {times['new']:.2f} ms, old {times['old']:.2f} ms", flush=True)
    assert gaps["new"] <= 1.02 * gaps["old"] and gaps.get("new, uncompiled", 0) <= 1.02 * gaps.get("old, uncompiled", 0)


PARTS = [["tables"], ["masks"], ["attention", "1024"], ["attention", "2048"], ["attention", "4096"], ["sink16"], ["layouts"], ["model", "1024"], ["model", "2048"],
         ["model", "4096"], ["rope"], ["switch"], ["attention", "16384"], ["model", "16384"]]

if __name__ == "__main__":
    part = sys.argv[1:]
    if not part:
        for one in PARTS:
            if subprocess.run([sys.executable, "-P", __file__, *one]).returncode:
                sys.exit(f"part {' '.join(one)} failed: stopped")
            time.sleep(20)
        print("text lengths OK")
    else:
        note(f"START part {' '.join(part)}")
        {"tables": tables, "masks": masks, "switch": switch, "rope": rope, "layouts": layouts, "attention": lambda: attention(int(part[1])),
         "sink16": lambda: [sink16(n) for n in (1024, 4096, 16384)],
         "model": lambda: model_at(int(part[1]))}[part[0]]()
        note(f"DONE  part {' '.join(part)}")
