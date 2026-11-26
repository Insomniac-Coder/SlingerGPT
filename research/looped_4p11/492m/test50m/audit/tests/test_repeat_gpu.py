"""GPU: a whole training update repeats bit for bit (25 Nov; fixes.md section 31).

    python -P test_repeat_gpu.py PLAN CHUNKS [graphs] [new]

10 updates as the harness makes them (rounding with refit, forward + backward in CHUNKS chunks, clipping, both
optimisers; all 4 loops on; a new batch every update), made twice in this process from the same start: the model is
built again and compiled again, with PyTorch's memory freed in between. After every update every gradient, every
weight and buffer and the optimisers' state are hashed (SHA-256 of the bytes). Update i of the second run starts from
the same weights, batch and state as update i of the first as long as everything before it matched, so the 10 updates
are 10 repeat pairs; all 10 must match in every tensor.
The first run's hashes are kept in work/test_results/repeat_PLAN_CHUNKS[_graphs].json. A later process compares its
own run against that file: 10 more pairs, each from two processes. `new` writes the file afresh (after a change of
the maths). `graphs`: CUDA graphs (memory cap 75%, stop at 80% held).
(With cuDNN's attention in the all-global layers, or with the compiler's own piece-table gradient, this test fails
at the first update: work/exp/p3/rep_B2_2_cudnn.log, rep_B2_2_oldtable.log.)
The compile cache folder (work/cache) is part of the state: a process that compiles into another or an empty folder
may get other last bits (the compiler times alternatives on the GPU and keeps the winner there; section 31).
REPEAT_TAG=name in the environment: the hashes go to a file of their own (..._name.json), e.g. to compare processes
that each start with an empty compile cache.
"""
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets the GPU memory cap)
from common import loopslot5  # noqa: E402

UPDATES = 10


def sha(t):
    return hashlib.sha256(t.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def tensors(x, name=""):
    """Every tensor inside an optimiser's state (nested dicts and lists), with a name."""
    if torch.is_tensor(x):
        yield name, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from tensors(v, f"{name}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from tensors(v, f"{name}.{i}")


def run(cfg, chunks, graphs, card):
    model = common.build(cfg)
    opts = common.optimizers(model, cfg)
    model.compiled_features = torch.compile(model.features, mode="reduce-overhead") if graphs else torch.compile(model.features)
    gen = torch.Generator(device="cuda").manual_seed(0)
    out = []
    for step in range(1, UPDATES + 1):
        x = torch.randint(0, 4096, (32, cfg["ctx"] + 1), device="cuda", generator=gen)
        with torch.no_grad():
            model.before_step(x[:, :-1], step, 0.8)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * model.group_lr_factor(g, 0.5)
        owned = set()
        for c, xs in enumerate(x.chunk(chunks)):
            loss, per = model.loss(xs[:, :-1], xs[:, 1:])
            (loss / chunks).backward()
            if graphs and c < chunks - 1:
                loopslot5.base.own_gradients(model, owned)
        rec = {"loss": sha(loss), "grads": {n: sha(p.grad) for n, p in model.named_parameters() if p.grad is not None}}
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        rec["state"] = {n: sha(t) for n, t in list(model.named_parameters()) + list(model.named_buffers())}
        rec["optimisers"] = {n: sha(t) for i, o in enumerate(opts) for n, t in tensors(o.state_dict()["state"], str(i))}
        out.append(rec)
        assert torch.cuda.memory_reserved() < 0.8 * card, "over 80% of the card held"
    del model, opts
    gc.collect()
    torch.cuda.empty_cache()
    torch._dynamo.reset()
    return out


def pairs(a, b, what):
    """How many of the updates match in every tensor; prints the first that does not."""
    same = 0
    for i, (ra, rb) in enumerate(zip(a, b)):
        bad = {k: [n for n in ra[k] if ra[k][n] != rb[k].get(n)] for k in ("grads", "state", "optimisers")}
        ok = ra["loss"] == rb["loss"] and not any(bad.values()) and all(len(ra[k]) == len(rb[k]) for k in bad)
        same += ok
        if not ok and same == i:   # the first pair that differs
            print(f"   update {i + 1}: loss {'same' if ra['loss'] == rb['loss'] else 'DIFFERS'}; "
                  + "; ".join(f"{k}: {len(v)} of {len(ra[k])} differ {v[:5]}" for k, v in bad.items()), flush=True)
    r = a[0]
    print(f"{what}: {same} of {len(a)} repeat pairs the same bits in every tensor ({len(r['grads'])} gradients, "
          f"{len(r['state'])} weights and buffers, {len(r['optimisers'])} optimiser tensors)", flush=True)
    return same


def main(plan, chunks, *flags):
    chunks, graphs = int(chunks), "graphs" in flags
    if graphs:
        torch.cuda.set_per_process_memory_fraction(0.75)
    cfg, card = common.plan(plan), torch.cuda.mem_get_info()[1]
    first = run(cfg, chunks, graphs, card)
    print(f"run {plan}, {chunks} chunks, CUDA graphs {'on' if graphs else 'off'}, {UPDATES} updates", flush=True)
    ok = pairs(first, run(cfg, chunks, graphs, card), "two runs in this process") == UPDATES
    tag = "_graphs" * graphs + ("_" + os.environ["REPEAT_TAG"] if os.environ.get("REPEAT_TAG") else "")
    keep = common.ROOT / "work" / "test_results" / f"repeat_{plan}_{chunks}{tag}.json"
    if keep.exists() and "new" not in flags:
        ok &= pairs(json.loads(keep.read_text()), first, "an earlier process against this one") == UPDATES
    else:
        keep.parent.mkdir(parents=True, exist_ok=True)
        keep.write_text(json.dumps(first))
        print(f"hashes kept in {keep} (run again to compare two processes)")
    assert ok, "a training update did not repeat bit for bit"
    print("repeat OK")


if __name__ == "__main__":
    main(*sys.argv[1:])
