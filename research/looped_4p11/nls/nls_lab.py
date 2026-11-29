"""Training harness for the NLS invention tests (research/nls/invent/shortlist.md).

    python -P research/nls/nls_lab.py queue PLAN.json          run a list of runs, one at a time, with the GPU rules
    python -P research/nls/nls_lab.py one NAME --size S --config JSON    one run (the queue starts these)
    python -P research/nls/nls_lab.py show NAME [NAME ...]     results

A plan is a JSON list of {"name": ..., "size": ..., "config": {...}}. Config keys:
  mech="pointer"     research/nls/mech/pointer.py's Model (default: the plain model, mech/base.py)
  args={...}         keyword arguments for that Model
  muon, rope, qknorm, swiglu, rms, engram (true/false), and any other arch.Cfg field (e.g. engram_slots)
  lr, seed           learning rate (peak) and starting point
  seconds=T          train for T seconds of wall-clock (step count fixed after a short timing), or
  rounds=N           train exactly N steps (gates that compare at equal steps)
  ctx=512            window length (sequences per step scaled so a step still reads the size's tokens)
  mix={"facts": 0.1} share of training windows replaced by a source's windows (facts: research/nls/facts.py;
                     any other name: research/nls/mech/<name>.py's Source class)
  mix={"facts2": 1}  the new fact text (28 Nov, research/nls/mech/facts2.py): every row is ordinary text with fact items
                     written between its paragraphs. Options: facts2={"qa": 0.25, "again": 0.3} (both off by default:
                     each is the owner's choice). Not together with "facts".
  data_seed=n        what is read and in which order (default: seed). seed alone sets the starting weights
  compiled=true      torch.compile features() for training, and scoring too if the Model sets compile_scoring
                     (default true; ignored if the Model says it cannot)
  cuda_graphs=true   the compiled training pass as recorded GPU programs (CUDA graphs; default false). About 3-6%
                     faster per update on the 50M loop models; memory cap 75% of the card; use accum=4 with it

Fair-test rules built in: the learning rate warms up over the first 2% of steps and then decays to zero by
cosine in every arm; held-out text is the same windows for every run with the same window length; scores are
reported per piece and per letter (loss per piece / letters per piece), and sources score their own tests at the
end. Seconds count training steps only, not scoring.

GPU rules (the queue): one run at a time in its own process; nothing starts while the GPU is over 50% busy; a run
is no longer stopped for heat (owner, 23 Nov: report temperatures, the owner decides when to pause); no cool-down
of any kind (owner, 25 Nov: the 5-minute rest after every run, the wait for 55 C after a long run and the 15-minute
break after 110 minutes of runs are all gone); the temperature at the start of each run and the hottest during it
are still written to the queue log. Create research/nls/STOP to stop the queue before its next run.
"""
import argparse
import importlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH, ROOT = HERE.parent, HERE.parents[1]
LOGS = HERE / "logs"
RUNS, QUEUE_LOG = LOGS / "runs.jsonl", LOGS / "queue.log"
STOP = HERE / "STOP"
TOO_HOT = None   # owner (23 Nov): no heat cut-off (was 90); owner (25 Nov): no cool-down between runs either
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def label(cfg):
    return "+".join(k if v is True else f"{k}={json.dumps(v, separators=(',', ':'))}" for k, v in sorted(cfg.items()) if v not in (False, None))


def key(name, size, cfg):
    return f"{name}@{size}:{label(cfg)}"


def records(*names):
    if not RUNS.exists():
        return []
    rows = [json.loads(line) for line in RUNS.open(encoding="utf-8") if line.strip()]
    return [r for r in rows if not names or r["name"] in names]


# ------------------------------------------------------------------ one run (GPU)
def one(name, size, cfg):
    import numpy as np
    import torch
    sys.path.insert(0, str(RESEARCH))
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE / "mech"))
    import lab   # sets the per-process GPU memory cap on import
    import arch
    import base
    lab.SETUPS.setdefault("1m-bpe4096", dict(lab.SETUPS["1m"], body="1m", data="data/pieces/bpe4096", cfg={"vocab": 4096}))
    lab.SETUPS.setdefault("1m-bpe4096-1g", dict(lab.SETUPS["1m"], body="1m", data="data/pieces1g/bpe4096", cfg={"vocab": 4096}))   # loop-slot test: 308M pieces, so 8,000 rounds never repeat text
    lab.SETUPS.setdefault("10m-bpe4096-1g", dict(lab.SETUPS["10m"], body="10m", data="data/pieces1g/bpe4096", cfg={"vocab": 4096}))   # the same text on the 384-wide body
    s = lab.SETUPS[size]
    body = s.get("body", size)
    ctx = cfg.get("ctx", s["ctx"])
    batch = s["batch"] * s["ctx"] // ctx
    seed = cfg.get("seed", 0)
    data_seed = cfg.get("data_seed", seed)   # 28 Nov: what is read and in which order; `seed` alone still sets the starting weights
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    def mech_module(name):   # by file path, so a research/ file of the same name (e.g. ledger.py) cannot shadow it
        path = HERE / "mech" / f"{name}.py"
        if not path.exists():
            return importlib.import_module(name)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    cls = mech_module(cfg["mech"]).Model if cfg.get("mech") else base.Model
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=ctx, modern=False, engram=s["engram"] if cfg.get("engram") else (), **s.get("cfg", {}))
    kw.update({k: v for k, v in cfg.items() if k in fields})
    model = base.make(cls, body, **kw, **cfg.get("args", {}))
    lr = cfg.get("lr", 2e-3)
    kind = "muon" if cfg.get("muon") else "adamw"   # a Model may bring its own update rule (make_optimizers)
    opts = model.make_optimizers(kind, lr) if hasattr(model, "make_optimizers") else base.optimizers(model, kind, lr)
    if "wd" in cfg:   # owner (23 Nov), weight-decay test: every group that had decay (0.1) gets cfg["wd"]; groups without stay at 0
        for o in opts:
            for g in o.param_groups:
                if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):   # fixed_wd: a group with its own decay (d_wd)
                    g["weight_decay"] = cfg["wd"]
    tok = s.get("data", "bytes").split("/")[-1]
    per_letter = json.loads((ROOT / s["data"] / "manifest.json").read_text())["letters per piece, val"] if "data" in s else 1.0

    sources = {}
    assert not {"facts", "facts2"} <= set(cfg.get("mix", {})), "the old fact rows or the new fact text, not both"
    assert not (cfg.get("facts_inline") and "facts2" in cfg.get("mix", {})), "facts_inline belongs to the old fact rows"
    for src, share in cfg.get("mix", {}).items():
        if src == "facts":
            import facts
            sources[src] = (facts.FactSource(tok, ctx, seed=data_seed), share)
        elif src == "facts2":   # 28 Nov: fact items between the paragraphs of every ordinary row (mech/facts2.py)
            sources[src] = (mech_module(src).Source(tok, ctx, seed=data_seed, rows=(cfg.get("rounds", 8000) + 4) * batch,   # + the 4 batches before the clock
                                                    **cfg.get("facts2", {})), share)
        else:
            mod = sys.modules.get(src) or mech_module(src)
            sources[src] = (mod.Source(tok, ctx, seed=data_seed), share)
    mix_rng = np.random.default_rng(1000 + data_seed)
    data = lab.Windows(size, "train", batch, ctx, seed=2024 + data_seed)
    held = lab.Windows(size, "val", batch // 2, ctx, seed=7)
    val = [held.next() for _ in range(s["val_batches"])]

    def batch_now():
        if "facts2" in sources:   # every row: ordinary text with fact items written between its paragraphs
            chunk = torch.from_numpy(sources["facts2"][0].rows(batch, data.data)).pin_memory()
        else:
            chunk = data.next_cpu()
        for src_name, (src, share) in sources.items():
            if src_name == "facts2":
                continue
            if src_name == "facts" and cfg.get("facts_inline"):   # 28 Nov: fact documents inside ordinary rows, not rows
                src.sprinkle(chunk, cfg["facts_inline"])          # of their own (facts.FactSource.sprinkle)
                continue
            rows = np.flatnonzero(mix_rng.random(batch) < share)
            if len(rows):   # put in before the batch's one copy to the card (24 Nov: a copy of their own afterwards
                #             made the processor wait for the GPU at every update)
                chunk[rows] = torch.from_numpy(src.next(len(rows)))
        chunk = chunk.cuda(non_blocking=True)
        return chunk[:, :-1], chunk[:, 1:]

    accum = cfg.get("accum", 1)   # the batch in this many pieces, one update: same maths, less GPU memory (26-layer test)
    # cuda_graphs (25 Nov): the compiled forward and backward pass replayed as recorded GPU programs, so the processor
    # no longer launches their steps one by one (run B2's model, 4 chunks: 425 -> 401 ms per update, the same
    # gradients bit for bit). The graphs keep their memory to themselves, so the cap is tighter: 75% of the card.
    graphs = bool(cfg.get("cuda_graphs")) and cfg.get("compiled", True) and cls.compile_ok
    if graphs:
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(0.75, max(0.1, (free - 0.5 * 2**30) / total)))

    own = getattr(model, "group_lr_factor", None)   # a Model may give some groups their own schedule (loopslot5 loop_sched)

    def train_step(x, y, factor):
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * (own(g, factor) if own else factor)
        loss_sum, owned = 0.0, set()
        for n, (xs, ys) in enumerate(zip(x.chunk(accum), y.chunk(accum))):
            loss, per = model.loss(xs, ys)
            total = loss + model.aux_loss(xs, ys, per)
            (total / accum).backward()
            if graphs and n < accum - 1:   # a gradient left in a graph's memory is written over by the next chunk's pass
                base.own_gradients(model, owned)
            loss_sum = loss_sum + loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        return loss_sum / accum

    @torch.no_grad()
    def held_out():
        model.eval()
        total = sum(model.loss(x, y)[0].item() for x, y in val) / len(val)
        model.train()
        return total

    if cfg.get("compiled", True) and cls.compile_ok:
        model.compiled_features = torch.compile(model.features, mode="reduce-overhead" if graphs else None)
    x, y = batch_now()   # untimed first pass: compiling happens here
    with torch.no_grad():
        model.before_step(x, 0, 0.0)
    train_step(x, y, 0.0)
    torch.cuda.synchronize()
    for last in (False, False, True):   # a few untimed passes at rate zero (kernel choices settle); the same in every run
        x, y = batch_now()
        with torch.no_grad():
            model.before_step(x, 0, 0.0)
        if last:   # compiled programs the Model needs later in the run (more loops on): built now, not inside the clock
            model.compile_ahead(x.chunk(accum)[0], y.chunk(accum)[0])
        train_step(x, y, 0.0)
    torch.cuda.synchronize()
    # rounds=N: exactly N steps, progress = step / N. seconds=T (fixed 17 Nov): train by the clock. Progress is the
    # share of T spent training (scoring pauses excluded), the rate follows it, and the run ends when T is used up.
    # Before, the step count came from timing 5 steps, which jittered by about 7% between identical runs, so two arms
    # "of equal time" could differ by 8% in steps (the Tally gate did).
    by_clock = "rounds" not in cfg
    steps = None if by_clock else cfg["rounds"]
    T = cfg.get("seconds", 0.0)
    curve, probes, spent, began = [], [], 0.0, time.time()
    step, marked = 0, 0
    while True:
        done = (spent + time.time() - began) / T if by_clock else step / steps
        if done >= 1.0:
            break
        # lr_shape "flat" (owner, 23 Nov): the same warm-up, then the peak rate held until drop_from of the run, then a
        # straight drop to 0 at the end. Default "cosine": a smooth fall from the peak over the whole run.
        if cfg.get("lr_shape", "cosine") == "flat":
            tail = min(1.0, (1 - done) / (1 - cfg.get("drop_from", 0.8)))
        else:
            tail = 0.5 * (1 + math.cos(math.pi * done))
        factor = min(1.0, done / 0.02 if by_clock else (step + 1) / max(1, steps // 50)) * tail
        x, y = batch_now()
        with torch.no_grad():
            model.before_step(x, step, done)
        loss = train_step(x, y, factor)
        step += 1
        after = (spent + time.time() - began) / T if by_clock else step / steps
        if int(min(after, 1.0) * 20) > marked or (not by_clock and step == steps):   # every 5% of the run
            if not math.isfinite(loss.item()):   # .item() waits for the card, so the clock is honest here
                raise FloatingPointError(f"loss is {loss.item()} at step {step}")
            spent += time.time() - began
            marked = int(min(spent / T if by_clock else step / steps, 1.0) * 20)
            curve.append([step * batch * ctx, round(held_out(), 4), round(spent, 1)])
            p = model.probe()
            if p:
                probes.append({"step": step, **p})
            began = time.time()
        if step % 200 == 0 or (not by_clock and step == steps):   # 28 Nov (owner): a progress line every 200 steps
            took = spent + time.time() - began   # training time only (the held-out checks are not counted)
            held = f" | held-out loss per letter {curve[-1][1] / per_letter:.4f} at step {curve[-1][0] // (batch * ctx)}" if curve else ""
            left = f" ({100 * step / steps:.0f}%) | about {took / step * (steps - step) / 60:.0f} min left" if steps else ""
            print(f"progress: step {step}/{steps or '?'}{left} | training loss per letter {loss.item() / per_letter:.4f}{held}"
                  f" | {took / 60:.1f} min in | {time.strftime('%H:%M:%S')}", flush=True)
    if not curve or curve[-1][0] != step * batch * ctx:   # the last steps after the last mark
        torch.cuda.synchronize()
        spent += time.time() - began
        curve.append([step * batch * ctx, round(held_out(), 4), round(spent, 1)])
    steps = step
    evals = {}
    for src_name, (src, _) in sources.items():
        evals[src_name] = src.evaluate(model, "cuda")
    final = curve[-1][1]
    r = {"name": name, "size": size, "config": cfg, "key": key(name, size, cfg), "final": final,
         "per_letter": round(final / per_letter, 4), "seconds": round(spent, 1), "steps": steps,
         "tokens": steps * batch * ctx, "tokens_per_s": round(steps * batch * ctx / spent),
         "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
         "parameters_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
         "curve": curve, "probes": probes, "evals": evals, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if cfg.get("save"):
        torch.save({"cfg": cfg, "model": model.state_dict()}, ROOT / "models" / f"{cfg['save']}.pt")
    LOGS.mkdir(exist_ok=True)
    with RUNS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{r['key']}: per letter {r['per_letter']:.4f} in {r['seconds']:.0f} s ({steps} steps, {r['tokens_per_s']} tok/s, {r['peak_GB']} GB)")
    for src_name, e in evals.items():
        print(f"  {src_name}: " + json.dumps(e)[:2000])


# ------------------------------------------------------------------ the queue (GPU rules)
def gpu():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    return [float(v) for v in out.split(",")]


def note(text):
    LOGS.mkdir(exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    with QUEUE_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def queue(plan_path):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    done = {r["key"] for r in records()}
    for item in plan:
        name, size, cfg = item["name"], item["size"], item["config"]
        k = key(name, size, cfg)
        if k in done:
            continue
        if STOP.exists():
            note("STOP file found: stopping before " + k)
            return
        for _ in range(60):   # wait up to 10 minutes for anything else on the GPU to finish
            temp, busy = gpu()
            if busy <= 50:
                break
            time.sleep(10)
        else:
            note(f"not starting {k}: the GPU is {busy:.0f}% busy with something else")
            return
        began, peak = time.time(), temp
        job = subprocess.Popen([sys.executable, "-P", str(Path(__file__).resolve()), "one", name, "--size", size,
                                "--config", json.dumps(cfg)])
        while job.poll() is None:
            time.sleep(10)
            peak = max(peak, gpu()[0])
            if TOO_HOT and peak >= TOO_HOT:
                job.kill()
                job.wait()
        took = time.time() - began
        note(f"{k}: {took:.0f} s start to finish, exit {job.returncode}, started at {temp:.0f} C, hottest {peak:.0f} C")
        if TOO_HOT and peak >= TOO_HOT:
            note(f"stopped: the GPU reached {peak:.0f} C")
            return
        if job.returncode != 0:
            note(f"run failed, continuing with the next: {k}")
    note(f"queue {plan_path} finished")


# ------------------------------------------------------------------ results
def show(names):
    rows = records(*names)
    print(f"{'name':18} {'size':12} {'per letter':>10} {'seconds':>8} {'steps':>6} {'tok/s':>8}  config")
    for r in sorted(rows, key=lambda r: (r["name"], r["per_letter"])):
        cfg = {k: v for k, v in r["config"].items() if k not in ("rope", "qknorm", "swiglu", "compiled")}
        print(f"{r['name']:18} {r['size']:12} {r['per_letter']:10.4f} {r['seconds']:8.1f} {r['steps']:6} {r['tokens_per_s']:8}  {label(cfg)}")
        if "facts" in r.get("evals", {}):
            sys.path.insert(0, str(HERE))
            import facts
            print("    " + facts.summary(r["evals"]["facts"]).replace("\n", "\n    "))
        for src, e in r.get("evals", {}).items():
            if src != "facts":
                print(f"    {src}: {json.dumps(e)[:600]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["queue", "one", "show"])
    p.add_argument("names", nargs="*")
    p.add_argument("--size", default="10m-bpe4096")
    p.add_argument("--config", default="{}")
    a = p.parse_args()
    if a.what == "queue":
        queue(a.names[0])
    elif a.what == "one":
        one(a.names[0], a.size, json.loads(a.config))
    else:
        show(a.names)
