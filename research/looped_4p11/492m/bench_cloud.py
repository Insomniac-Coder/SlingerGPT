"""Benchmark for the cloud test (24 Nov): the COMPLETE training update of the looped 4+11 model, timed at every
text length and number of loops of the real schedule, on all GPUs; and from the measured speeds, the time and cost of
the whole run. Nothing here is a stand-in: an update is

    model.before_step            the 4+11 rounding with its refit and reach clamp, the 16-bit weights for the forward
                                 pass, the picker balance (loads added up over the GPUs), loop growing
    forward + backward           compiled, in chunks, on this GPU's share of the batch
    replicas.average_gradients   the gradient of the whole batch on every GPU
    gradient clipping, FastMuon + AdamW on the 32-bit shadow weights

as research/nls/nls_lab.py and research/nls/mech/replicas.py run it. The text is random pieces (reading the real text
is not timed); in the long-document segment a document ends about every 3,000 pieces.

    torchrun --nproc_per_node 8 research/492m/bench_cloud.py                     the 500M plan on 8 GPUs (about 30 min)
    python -P research/492m/bench_cloud.py --config research/492m/test50m/run_B.json \\
        --pieces-per-update 32768 --chunk-pieces 16384 --updates 3               the 50M test model on one GPU

Segments (pieces from - to in billions of an 80B run, window, loops on); the loop fade-in after each switch runs
the new loop at full cost, so it needs no segment of its own. Each segment: warm-up updates (compiling, the experts'
tile timing), then timed updates. Reported per segment: pieces per second over all GPUs, peak memory per GPU, and the
useful maths per second against the GPUs' best matrix-multiply speed (attention counted over the pieces a piece
really looks at: its look-back, and with documents masked its own document); then the whole run's time and cost.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")   # the 16K crash of 18 Nov: a late compile found the helper pool closed

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
for p in ("research", "research/nls", "research/nls/mech"):
    sys.path.insert(0, str(ROOT / p))
import arch  # noqa: E402
import base  # noqa: E402
import loopslot5  # noqa: E402
import replicas  # noqa: E402

#           from, to (billions of 80), window, loops on, rotary base, documents masked
SEGMENTS = [(0, 20, 1024, 1, 1e4, False), (20, 25, 1024, 2, 1e4, False), (25, 40, 2048, 2, 1e4, False),
            (40, 50, 2048, 3, 1e4, False), (50, 60, 4096, 3, 1e4, False), (60, 78, 4096, 4, 1e4, False),
            (78, 80, 16384, 4, 1e6, True)]


def pieces_behind(x, masked):
    """For every piece of the windows x: how many pieces it may look at in a layer that looks all the way back: the
    pieces up to and including itself, in its own document only if documents are masked (a document ends with
    piece 0, which still belongs to it, as arch.document_mask has it)."""
    at = torch.arange(x.shape[1], device=x.device)
    if not masked:
        return (at + 1).expand_as(x)
    ended = torch.where(x == 0, at, -1).cummax(1).values        # the last document end at or before each piece
    return at - torch.nn.functional.pad(ended[:, :-1], (1, 0), value=-1)


def maths_per_piece(c, stored, loops, behind):
    """Useful multiply-adds x 2 (FLOP) of one piece's forward pass, averaged over a batch: the matrix multiplies and
    attention (counted as in the 24 Nov review: forward + backward = 3 x this). behind: pieces_behind() of the
    batch; a local layer looks at no more than its look-back of them."""
    w, hd = c.width, c.width // c.heads
    kv = c.kv_heads or c.heads
    feed = 6 * w * (c.ffn // c.experts * c.expert_k if c.experts else c.ffn)   # SwiGLU up (2 halves) and down
    total = 2 * w * c.vocab
    for i in [0] + list(range(1, 1 + stored * loops)) + [c.layers - 1]:
        look = c.local_window if c.local_window and i not in c.global_layers else 0
        seen = float((behind.clamp(max=look) if look else behind).float().mean())
        total += 2 * w * (w + 2 * kv * hd) + 2 * w * w + 4 * w * seen + feed
    return total


def best_tflops(device):
    """The GPU's best 16-bit matrix-multiply speed, measured (TFLOP per second)."""
    n = 8192
    a, b = (torch.randn(n, n, device=device, dtype=torch.bfloat16) for _ in range(2))
    best = 0.0
    for _ in range(5):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(4):
            a @ b
        torch.cuda.synchronize(device)
        best = max(best, 4 * 2 * n ** 3 / (time.perf_counter() - t0) / 1e12)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(Path(__file__).with_name("bench_500m.json")), help="a run plan (as test50m/run_B.json)")
    p.add_argument("--pieces-per-update", type=int, default=1 << 20, help="over all GPUs (the 500M plan: about 1M)")
    p.add_argument("--chunk-pieces", type=int, default=32768, help="pieces per forward/backward pass on one GPU (memory)")
    p.add_argument("--updates", type=int, default=6, help="timed updates per segment")
    p.add_argument("--warmup", type=int, default=3, help="untimed updates per segment (after the compile)")
    p.add_argument("--total-pieces", type=float, default=80e9, help="pieces in the whole run")
    p.add_argument("--price", type=float, default=4.39, help="$ per GPU-hour")
    p.add_argument("--segments", type=int, nargs="*", help="only these segments (1-7)")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--out", help="also write the results to this JSON file")
    a = p.parse_args()

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    cuda = a.device == "cuda"
    if world > 1:   # started by torchrun (or with RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT set by hand)
        dist.init_process_group("nccl" if cuda else "gloo")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True   # as research/lab.py sets for training
        free, total = torch.cuda.mem_get_info(device)   # and its memory cap: an update that does not fit stops with an
        torch.cuda.set_per_process_memory_fraction(max(0.1, (free - 0.5 * 2 ** 30) / total), device)   # error, it never spills
    # Versions torch.compile may keep of one function. Over the 500M schedule the forward pass needs 7 (one per
    # segment) and the mask builder 6 (measured: audit/tests/test_bench_versions_gpu.py), when every pass of an update
    # holds the same number of windows; an update whose last pass is smaller can need more. 10 leaves 3 spare, and
    # with the next line a function that needs more stops the benchmark with an error instead of running uncompiled.
    torch._dynamo.config.recompile_limit = 10
    torch._dynamo.config.fail_on_recompile_limit_hit = True   # never time an update that quietly ran uncompiled
    say = (lambda *s: print(*s, flush=True)) if rank == 0 else (lambda *s: None)

    plan = json.loads(Path(a.config).read_text())
    cfg = plan[0]["config"] if isinstance(plan, list) else plan
    segments = [s for i, s in enumerate(SEGMENTS, 1) if not a.segments or i in a.segments]
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=max(s[2] for s in segments), modern=False, engram=(1,) if cfg.get("engram") else (), vocab=4096)
    kw.update({k: v for k, v in cfg.items() if k in fields and k != "context"})
    torch.manual_seed(cfg.get("seed", 0))
    model = base.make(loopslot5.Model, "1m", device=device, **kw, **cfg["args"])
    c = model.c
    opts = model.make_optimizers("muon", cfg["lr"])
    for o in opts:
        for g in o.param_groups:
            if "wd" in cfg and g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):
                g["weight_decay"] = cfg["wd"]
    if cuda:
        model.compiled_features = torch.compile(model.features)
    peak_speed = best_tflops(device) if cuda else float("nan")
    say(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M trained numbers ({c.layers} layers, width {c.width}), {world} "
        f"process(es) on {a.device}" + (f" ({torch.cuda.get_device_name(device)}, best 16-bit multiply {peak_speed:.0f} TFLOP/s)" if cuda else ""))

    began, rows, step = time.time(), [], 0
    for lo, hi, window, loops, rope, masked in segments:
        share = (lo + hi) / 2 / 80
        windows = max(1, round(a.pieces_per_update / window / world))   # per GPU
        per_pass = max(1, a.chunk_pieces // window)
        chunks = math.ceil(windows / per_pass)
        model.set_rope_base(rope)
        model.doc_end = 0 if masked else None
        gen = torch.Generator(device=device).manual_seed(1000 * rank + lo)

        def batch():
            x = torch.randint(1, c.vocab, (windows, window + 1), device=device, generator=gen)
            if masked:
                x[torch.rand(x.shape, device=device, generator=gen) < 1 / 3000] = 0
            return x

        def update():
            nonlocal step
            x = batch()
            factor = 0.5 * (1 + math.cos(math.pi * share))
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = g["base_lr"] * model.group_lr_factor(g, factor)
            step += 1
            with torch.no_grad():
                model.before_step(x[:, :-1], step, share)
            total = 0.0
            for xs in x.split(per_pass):
                loss, _ = model.loss(xs[:, :-1], xs[:, 1:])
                (loss * (len(xs) / windows)).backward()
                total = total + loss.detach() * (len(xs) / windows)
            replicas.average_gradients(model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            return total

        def first_pass():   # compiles this segment's forward and settles the experts' tile sizes, for every size of
            #                 chunk an update has (its last chunk may be smaller); sends nothing
            for n in {min(per_pass, windows - at) for at in range(0, windows, per_pass)}:
                x = batch()[:n]
                model.loss(x[:, :-1], x[:, 1:])[0].backward()
            model.zero_grad(set_to_none=True)

        def wait():
            if cuda:
                torch.cuda.synchronize(device)
            if world > 1:
                dist.barrier()

        t0 = time.time()
        with torch.no_grad():   # on all replicas together (it adds up their picker loads): the loops of this segment on
            model.before_step(None, 0, share)
        replicas.same_tuning(first_pass)
        assert model.loops_on == loops, f"the plan's loop growing gives {model.loops_on} loops at {share:.0%} of the run, the schedule {loops}"
        for _ in range(a.warmup):
            loss = update()
        wait()
        setup = time.time() - t0
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t1 = time.perf_counter()
        for _ in range(a.updates):
            loss = update()
        wait()
        per_update = (time.perf_counter() - t1) / a.updates
        assert math.isfinite(float(loss)), f"loss {float(loss)}"
        memory = torch.tensor([torch.cuda.max_memory_allocated(device) / 2 ** 30 if cuda else 0.0])
        if world > 1:
            dist.all_reduce(memory, op=dist.ReduceOp.MAX)
        pieces = windows * window * world
        tflops = 3 * maths_per_piece(c, model.stored, loops, pieces_behind(batch()[:, :-1], masked)) * pieces / per_update / 1e12
        row = {"pieces_from_B": lo, "pieces_to_B": hi, "window": window, "loops_on": loops, "rotary_base": rope,
               "documents_masked": masked, "windows_per_gpu": windows, "passes_per_update": chunks,
               "seconds_per_update": round(per_update, 4), "pieces_per_second": round(pieces / per_update),
               "peak_GB_per_gpu": round(float(memory), 2),
               "tflop_per_second": round(tflops, 2),
               "share_of_best_multiply_speed": round(tflops / (peak_speed * world), 3) if cuda else None,
               "hours_for_segment": round((hi - lo) / 80 * a.total_pieces / (pieces / per_update) / 3600, 2)}
        rows.append(row)
        say(f"[{(time.time() - began) / 60:5.1f} min] {lo}-{hi}B, window {window}, {loops} loop(s){', documents masked, rotary base 1e6' if masked else ''}: "
            f"{windows} windows per GPU in {chunks} pass(es); compile and warm-up {setup:.0f} s; {per_update:.3f} s per update, "
            f"{row['pieces_per_second']:,} pieces/s, peak {row['peak_GB_per_gpu']} GB per GPU, {row['tflop_per_second']} TFLOP/s"
            + (f" ({100 * row['share_of_best_multiply_speed']:.0f}% of the GPUs' best)" if cuda else "") + f", loss {float(loss):.3f}; "
            f"this segment of the run: {row['hours_for_segment']} h")
    same = replicas.identical(model)
    say(f"all {world} replicas still hold the same model: {same}")
    assert same, "the replicas have drifted apart"
    hours = sum(r["hours_for_segment"] for r in rows)
    result = {"config": a.config, "processes": world, "pieces_per_update": a.pieces_per_update, "total_pieces": a.total_pieces,
              "segments": rows, "hours": round(hours, 2), "gpu_hours": round(hours * world, 1), "cost": round(hours * world * a.price, 2)}
    covered = sum(r["pieces_to_B"] - r["pieces_from_B"] for r in rows)
    say(f"whole run ({covered} of 80 parts of {a.total_pieces / 1e9:.0f}B pieces measured): {hours:.1f} hours on {world} GPU(s) = {hours * world:.0f} "
        f"GPU-hours = ${hours * world * a.price:,.0f} at ${a.price} per GPU-hour (training updates only: no scoring, saving or text reading)")
    if a.out and rank == 0:
        Path(a.out).write_text(json.dumps(result, indent=1))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
