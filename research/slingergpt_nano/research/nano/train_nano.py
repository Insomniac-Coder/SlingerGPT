"""SlingerGPT nano's pretraining (2 Dec 2026; plan: research/nano/PLAN.md, model: research/nano/plan_nano.json).
research/train_150m.py (the reviewed single-GPU trainer: the plan file, the per-source text mix, checkpoints every 15
minutes, exact pause and resume, milestone copies, the NaN stop, the heat and mains rules, `build`) made multi-GPU for
the 8x B200 server, with the context of the plan (2,048). Notes and server commands: research/nano/TRAINING_NOTES.md.

    server:  torchrun --standalone --nproc_per_node 8 research/nano/train_nano.py build --data DIR --name NAME
             torchrun --standalone --nproc_per_node 8 research/nano/train_nano.py train --data DIR --name NAME
    laptop:  python -P research/nano/train_nano.py build|train --data DIR --name NAME        (one GPU)
    both:    python research/nano/train_nano.py pause  --name NAME     the run saves and stops within 10 updates
             python research/nano/train_nano.py status --name NAME

The text: DIR/<source>/train.bin and val.bin (16-bit piece numbers) and DIR/manifest.json, as research/prepare_150m.py
writes them (main and anneal shares, letters per piece). The plan file: one nls-style config dict ({"config": {...}})
plus "rows" (windows of each card per update), "pieces" (total to train), optionally "anneal_share". Pieces per update
= cards x rows x context. Rate: warm-up over the first 2% of updates, then a cosine to zero; the main shares, then the
anneal shares for the last tenth (anneal_share).

Several cards (torchrun, one process per card; NCCL, gloo on Windows): every card builds the same model (same seed;
checked by a checksum at the start). Each card reads its own text: each source's train.bin is cut into one stretch
per card and the card draws its windows at random inside its stretch, with a random generator of its own. After an
update's backward passes the gradients are averaged over the cards (nls/mech/replicas.average_gradients), outside the
recorded CUDA graphs, so every card takes the identical optimiser step (FastMuon and AdamW). Every card keeps its own
4-bit random-rounding numbers (the seed offset by the card's number: one card would also draw new ones for each part of
a batch). A checksum of every weight and saved buffer is compared across the cards every --check-every updates and at
every save; a difference stops the run. Card 0 alone writes the log, the checkpoints and the copies; a checkpoint keeps
every card's text position and rounding seed, so `train` carries on exactly on every card (with the same number of
cards). The cards agree every 10 updates, at every score check and before every save or copy whether to stop (pause
file, Ctrl+C / SIGTERM / SIGHUP on any card, a non-finite loss on any card): one tiny all-reduce, which waits for the
cards; between those points nothing waits for the GPU (the processor may run ahead of it).

Heat (the owner's rules, the laptop only = Windows): before starting, wait for the card under 60 C and mains power;
during the run, a pause off the clock (until under 60 C) at 91 C or after 5 minutes at 89 C or more; a 20-minute rest
after every 4 hours of training (owner 2 Dec; was 2); the temperature is logged at every score check (an unreadable temperature counts as
hot; battery = wait). On the server: every card's temperature, power and clock in the log at every score check, a
warning at 90 C or more, no waits.
Saving (as train_150m.py): the full checkpoint (weights, optimisers, every card's data order and rounding seed,
counters) every 30 minutes (at a score check; owner 2 Dec), the newest as NAME.ckpt and the two before it as
NAME.ckpt.1 / .2; a model-only copy every 1B pieces (NAME.1B.pt, ...) and one just before the anneal
(NAME.before_anneal.pt), of which only the newest 3 are kept (owner: "don't keep more than 3 old states");
`pause`, Ctrl+C or SIGTERM save and stop;
the same `train` command carries on exactly (the optimisers, data order and seed are restored after the warm-up
passes). A non-finite loss stops the run without saving over the last good checkpoint.
`build` (the owner's crash fix, 2 Dec): the warm-up, 2 updates and one score check on every card, then it stops with
nothing saved (log NAME.build.log), so the compiler's winners are on disk before `train` starts in a new process;
rerun it if it dies (fresh compiles crash often). A real run must never compile fresh."""
import argparse, datetime, importlib.util, json, math, os, signal, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent      # research/nano
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
NLS = RESEARCH / "nls"
LAPTOP = os.name == "nt"   # the owner's heat and mains rules: the laptop (Windows) only; the server logs temperatures
HOT, VERY_HOT, COOL, HOT_FOR, SERVER_WARN = 89, 91, 60, 300, 90
REST_EVERY, REST, SAVE_EVERY = 4 * 3600, 20 * 60, 30 * 60   # (owner, 2 Dec ~23:00) a save every 30 minutes; ~23:10 a rest every 4 hours
AGREE_EVERY = 10   # updates between the cards' stop agreements
MILESTONE = 1_000_000_000   # (owner, 2 Dec) a model-only copy every 1B pieces
KEEP = 3   # (owner, 2 Dec ~23:00: "don't keep more than 3 old states") at most 3 checkpoints and 3 model copies on disk


def rotate(ckpt, keep=KEEP):
    """Before a new checkpoint is written: NAME.ckpt -> NAME.ckpt.1 -> ... ; the oldest beyond `keep` in all is deleted."""
    Path(f"{ckpt}.{keep - 1}").unlink(missing_ok=True)
    for i in range(keep - 2, 0, -1):
        if Path(f"{ckpt}.{i}").exists():
            os.replace(f"{ckpt}.{i}", f"{ckpt}.{i + 1}")
    if keep > 1 and Path(ckpt).exists():
        os.replace(ckpt, f"{ckpt}.1")


def prune_copies(out, name, keep=KEEP):
    """Keeps the newest `keep` model copies (NAME.<tag>.pt: milestones and the before-anneal copy), deletes older ones.
    The finished model NAME.pt is not a copy and is never touched."""
    copies = sorted(Path(out).glob(f"{name}.*.pt"), key=lambda p: p.stat().st_mtime)
    for p in copies[:-keep]:
        p.unlink()
    return [p.name for p in copies[:-keep]]
PLAN_KEYS = {"config", "rows", "pieces", "anneal_share", "name", "note"}   # plan-level keys train() reads
CFG_KEYS = {"mech", "args", "lr", "muon", "wd", "seed", "accum", "cuda_graphs", "compiled", "engram", "vocab"}
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def gpu_report():
    """Every card's (temperature C, power W, SM clock MHz); unreadable: [(999, 0, 0)] (fail closed, as train_150m)."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm",
                                       "--format=csv,noheader,nounits"], text=True, timeout=20)
        return [tuple(float(v) if v.strip().replace(".", "").isdigit() else 0.0 for v in line.split(","))
                for line in out.strip().splitlines()]
    except Exception as e:
        print(f"{time.strftime('%H:%M:%S')} could not read the GPU temperature ({type(e).__name__}): treated as hot", flush=True)
        return [(999.0, 0.0, 0.0)]


def gpu_temp():   # the laptop's one card (the hottest, if there were more)
    return max(r[0] for r in gpu_report())


def on_mains():
    """Mains power? Windows GetSystemPowerStatus; elsewhere (the server) always. Unreadable: not on mains."""
    if os.name != "nt":
        return True
    import ctypes

    class _PS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
                    ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    s = _PS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return False
    return s.ACLineStatus == 1


class Mix:
    """Windows of ctx + 1 pieces, each from one source picked by the shares (as train_150m.Mix). With several cards each
    card reads only its own stretch of every source (stretch `rank` of `world` equal ones): the cards never share text."""
    def __init__(self, data, part, names, ctx, seed, rank=0, world=1):
        import torch
        self.torch, self.ctx, self.data = torch, ctx, {}
        for k in names:
            f = data / k / f"{part}.bin"
            if f.exists() and f.stat().st_size > 2 * world * (ctx + 2):
                d = np.memmap(f, dtype=np.uint16, mode="r")
                n = len(d) // world
                self.data[k] = d[rank * n:(rank + 1) * n]
        self.rng = np.random.default_rng(seed)

    def window(self, name):
        d = self.data[name]
        at = int(self.rng.integers(0, len(d) - self.ctx - 1))
        return d[at:at + self.ctx + 1]

    def next(self, shares, count):
        names = [n for n in shares if shares[n] > 0 and n in self.data]
        p = np.array([shares[n] for n in names], dtype=np.float64)
        picks = self.rng.choice(len(names), size=count, p=p / p.sum())
        chunk = self.torch.from_numpy(np.stack([self.window(names[i]) for i in picks]).astype(np.int64)).pin_memory()
        chunk = chunk.cuda(non_blocking=True)
        return chunk[:, :-1], chunk[:, 1:]


def mech_module(name):   # as nls_lab: by file path, so a research/ file of the same name cannot shadow it
    path = NLS / "mech" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build(cfg, ctx):
    """The plan's model and optimisers, as nls_lab.one builds them (train_150m.build with the plan's context)."""
    import arch, base
    cls = mech_module(cfg["mech"]).Model if cfg.get("mech") else base.Model
    fields = set(arch.Cfg.__dataclass_fields__) - {"engram"}
    kw = dict(context=ctx, modern=False, engram=tuple(cfg.get("engram") or ()), vocab=cfg.get("vocab", 16384))
    kw.update({k: v for k, v in cfg.items() if k in fields})
    model = base.make(cls, "1m", **kw, **cfg.get("args", {}))
    kind = "muon" if cfg.get("muon") else "adamw"
    lr = cfg.get("lr", 2e-3)
    opts = model.make_optimizers(kind, lr) if hasattr(model, "make_optimizers") else base.optimizers(model, kind, lr)
    if "wd" in cfg:
        for o in opts:
            for g in o.param_groups:
                if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):
                    g["weight_decay"] = cfg["wd"]
    return model, opts


def train(a):
    """One process per card (torchrun sets RANK, WORLD_SIZE, LOCAL_RANK); without torchrun: one card, no group."""
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    import torch
    import torch.distributed as dist
    # first of all: every later CUDA call (lab's memory cap, the 4-bit seed, NCCL) then goes to this process's card
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)) % torch.cuda.device_count())
    dev = torch.device("cuda", torch.cuda.current_device())
    if "RANK" in os.environ:
        nccl = os.name != "nt"   # no NCCL on Windows: gloo there (laptop checks)
        dist.init_process_group("nccl" if nccl else "gloo", timeout=datetime.timedelta(minutes=60),
                                **({"device_id": dev} if nccl else {}))
        if not nccl:   # (laptop checks) this Windows build's gloo crashes on GPU tensors (2 Dec probe: segfault);
            reduce = dist.all_reduce   # every all-reduce here (replicas' too) goes through a processor copy instead

            def all_reduce(t, op=dist.ReduceOp.SUM, **kw):
                c = t.cpu()
                reduce(c, op=op, **kw)
                t.copy_(c)
            dist.all_reduce = all_reduce
    try:
        run(a, rank, world, dev)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(a, rank, world, dev):
    sys.path[:0] = [str(RESEARCH), str(NLS), str(NLS / "mech")]
    import torch
    import torch.distributed as dist
    import lab   # noqa: F401  (the per-process GPU memory cap, on this card)
    import arch
    import base
    import replicas
    lead = rank == 0
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    cfg = plan.get("config", plan)
    # (review 2 Dec) a key this trainer does not use would be silently dropped (mix, facts2, rounds, ...): refuse
    unknown = (set(cfg) - CFG_KEYS - set(arch.Cfg.__dataclass_fields__)) | (set(plan) - PLAN_KEYS if "config" in plan else set())
    assert not unknown, f"plan keys this trainer does not use: {sorted(unknown)}"
    ctx = cfg.get("context", 2048)
    data = Path(a.data)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("pieces in the list", 0) <= cfg.get("vocab", 16384), "the text has more pieces than the model"
    main, anneal = manifest["main"], manifest["anneal"]
    anneal_share = plan.get("anneal_share", manifest.get("anneal share", 0.1))
    srcs = manifest["sources"]
    need = sorted(k for k in set(main) | set(anneal) if main.get(k, 0) > 0 or anneal.get(k, 0) > 0)
    missing = [k for k in need if k not in srcs or "failed" in srcs[k] or srcs[k]["train"]["pieces"] < world * 4 * (ctx + 1)
               or srcs[k]["val"]["pieces"] < 2 * (ctx + 1)]
    assert not missing, f"sources with a share but no (or too little) text: {missing}"   # (review 2 Dec)
    per = {k: srcs[k]["val"]["letters per piece"] for k in need}
    weight = {k: (1 - anneal_share) * main.get(k, 0) / sum(main.values()) + anneal_share * anneal.get(k, 0) / sum(anneal.values())
              for k in per}
    rows, accum = plan["rows"], cfg.get("accum", 1)
    assert rows % accum == 0, "rows must split evenly into the accum pieces"
    per_update = world * rows * ctx
    updates = plan["pieces"] // per_update
    out, logs = Path(a.out), Path(a.logs)
    building = a.what == "build"
    ckpt, final, log = out / f"{a.name}.ckpt", out / f"{a.name}.pt", logs / f"{a.name}{'.build' if building else ''}.log"
    if lead:
        out.mkdir(parents=True, exist_ok=True)
        logs.mkdir(parents=True, exist_ok=True)

    def write_log(line):
        if lead:
            with log.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            print(line, flush=True)

    def agree(*flags):
        """Every card at the same update: a flag set on any card is set on all (one tiny all-reduce, which waits for
        the card). Flags may be GPU tensors (the non-finite loss), read only here."""
        t = torch.stack([f.float().reshape(()) if torch.is_tensor(f) else torch.tensor(float(bool(f)), device=dev) for f in flags])
        if dist.is_initialized():
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return [v > 0 for v in t.tolist()]

    torch.manual_seed(cfg.get("seed", 1))
    model, opts = build(cfg, ctx)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    seed_t = None
    if cfg.get("args", {}).get("nvfp4"):   # each card its own random rounding: the seed (low 32 bits used) 2^28 apart
        import nvfp4_train
        seed_t = nvfp4_train.seed_tensor(dev)
        seed_t.add_(rank << 28)
    mix = Mix(data, "train", need, ctx, seed=2024 + cfg.get("seed", 1) + 1000 * rank, rank=rank, world=world)
    step, spent, curve, last_rest = 0, 0.0, [], 0.0
    state = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt.exists() and not building else None
    if state is not None:   # the weights now; the optimisers, data order, seeds and counters after the warm-up (below)
        if state.get("world", 1) != world:
            raise SystemExit(f"{ckpt.name} was saved by {state.get('world', 1)} cards: carry on with the same number")
        model.load_state_dict(state["model"])
        step = state["step"]
        write_log(f"{time.strftime('%H:%M:%S')} carrying on from update {step:,} of {updates:,}")
    else:
        write_log(f"{time.strftime('%H:%M:%S')} {'build' if building else 'start'}: {n:,} trained weights, {world} card(s), "
                  f"{updates:,} updates of {world} x {rows} x {ctx} pieces ({updates * per_update / 1e9:.2f}B), plan {a.plan}, "
                  f"text {data}")
    if not replicas.identical(model):
        raise RuntimeError("the cards built (or loaded) different models")
    graphs = bool(cfg.get("cuda_graphs")) and cfg.get("compiled", True) and model.compile_ok
    if graphs:
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(0.75, max(0.1, (free - 0.5 * 2**30) / total)))
    own = getattr(model, "group_lr_factor", None)
    held = Mix(data, "val", list(per), ctx, seed=7)   # the same held-out windows on every card
    val = {k: torch.from_numpy(np.stack([held.window(k) for _ in range(8)]).astype(np.int64)).to(dev) for k in per}
    bad = torch.zeros((), dtype=torch.bool, device=dev)   # a non-finite training loss seen on this card

    def train_step(x, y, factor):
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * (own(g, factor) if own else factor)
        loss_sum, owned = 0.0, set()
        for i, (xs, ys) in enumerate(zip(x.chunk(accum), y.chunk(accum))):
            loss, per_ = model.loss(xs, ys)
            ((loss + model.aux_loss(xs, ys, per_)) / accum).backward()
            if graphs and i < accum - 1:
                base.own_gradients(model, owned)
            loss_sum = loss_sum + loss.detach()
        replicas.average_gradients(model.parameters())   # the whole batch's gradient on every card (1 card: nothing)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        # (2 Dec) no wait per update (train_150m and nls_lab had one): the "illegal instruction" it guarded against was
        # compiled code unloaded after the graphs were recorded (fixed by `build`); checked without it, TRAINING_NOTES.md
        return loss_sum / accum

    @torch.no_grad()
    def score():   # every card (the same windows): scoring rounds the weights, which must stay alike on all cards
        model.eval()
        loss = {k: model.loss(r[:, :-1], r[:, 1:])[0].item() for k, r in val.items()}
        model.train()
        overall = sum(weight[k] * loss[k] for k in per) / sum(weight[k] * per[k] for k in per)
        return overall, {k: round(loss[k] / per[k], 4) for k in per}

    def gathered(item):   # one item from every card, in card order, on every card
        if not dist.is_initialized():
            return [item]
        got = [None] * world
        dist.all_gather_object(got, item)
        return got

    def stopped_nan():
        write_log(f"{time.strftime('%H:%M:%S')} STOPPED: a non-finite training loss before update {step}; last good checkpoint kept")
        raise FloatingPointError(f"non-finite training loss before update {step}")

    def same_check():
        if not replicas.identical(model):
            write_log(f"{time.strftime('%H:%M:%S')} STOPPED: the cards' models differ at update {step}")
            raise RuntimeError(f"the cards' models differ at update {step}")

    def save():   # every card calls it (their data positions and seeds are gathered); card 0 writes
        if agree(bad)[0]:   # no save over the last good checkpoint with weights after a non-finite loss
            stopped_nan()
        same_check()
        ranks = gathered({"rng": mix.rng.bit_generator.state, "fp4_seed": None if seed_t is None else int(seed_t.item())})
        if lead:
            state_ = {"model": model.state_dict(), "optimizers": [o.state_dict() for o in opts], "step": step,
                      "ranks": ranks, "world": world, "seconds": spent, "curve": curve, "cfg": cfg, "plan": plan,
                      "last_rest": last_rest}
            torch.save(state_, str(ckpt) + ".tmp")
            rotate(ckpt)   # the newest save is NAME.ckpt (resumed from); the two before it NAME.ckpt.1, .2
            os.replace(str(ckpt) + ".tmp", ckpt)

    def copy(tag):   # a model-only copy that is kept (milestones, before the anneal)
        if agree(bad)[0]:
            stopped_nan()
        if lead:
            torch.save({"cfg": cfg, "plan": plan, "model": model.state_dict(), "updates": step, "pieces": step * per_update,
                        "training_seconds": round(spent), "curve": curve}, out / f"{a.name}.{tag}.pt")
            gone = prune_copies(out, a.name)
            write_log(f"{time.strftime('%H:%M:%S')} kept a copy: {a.name}.{tag}.pt (update {step:,})"
                      + (f"; deleted the older {', '.join(gone)}" if gone else ""))

    def temps():
        r = gpu_report()
        return round(r[0][0]) if LAPTOP else [list(map(round, g)) for g in r]

    if LAPTOP:
        waited = False
        while gpu_temp() >= COOL or not on_mains():   # the owner's rules: start cool and on mains
            if not waited:
                write_log(f"{time.strftime('%H:%M:%S')} waiting for the GPU under {COOL} C and mains power before starting")
                waited = True
            time.sleep(10)
    elif lead:
        write_log(json.dumps({"time": time.strftime("%H:%M:%S"), "gpus_C_W_MHz": temps()}))
    if cfg.get("compiled", True) and model.compile_ok:
        model.compiled_features = torch.compile(model.features, mode="reduce-overhead" if graphs else None)
    shares0 = main if step < (1 - anneal_share) * updates else anneal
    for last in (False, False, False, True):   # untimed passes at rate zero (compiling), as nls_lab
        x, y = mix.next(shares0, rows)
        with torch.no_grad():
            model.before_step(x, step, step / updates)
        if last:
            model.compile_ahead(x.chunk(accum)[0], y.chunk(accum)[0])
        train_step(x, y, 0.0)
        if graphs:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    if building:   # the training updates as the run makes them and one score check; nothing saved
        for i in range(2):   # update 0 (first layer group only, the old loop code's leftover), then update 1 (all on)
            x, y = mix.next(shares0, rows)
            with torch.no_grad():
                model.before_step(x, step + i, (step + i) / updates)
            train_step(x, y, 0.0)
        score()
        torch.cuda.synchronize()
        write_log(f"{time.strftime('%H:%M:%S')} build done on {world} card(s): the compiled code is on disk; start `train` now "
                  f"(peak memory on card 0: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB)")
        return
    if state is not None:   # (review 2 Dec) exact resume: the warm-up's rate-0 steps moved the optimisers' running
        # averages, the data order and the rounding seed, so everything is restored now, in place (the recorded graphs
        # keep their tensors)
        model.load_state_dict(state["model"])
        for o, s in zip(opts, state["optimizers"]):
            o.load_state_dict(s)
        mine = state["ranks"][rank]
        mix.rng.bit_generator.state = mine["rng"]
        if seed_t is not None and mine["fp4_seed"] is not None:
            seed_t.fill_(mine["fp4_seed"])
        step, spent, curve = state["step"], state["seconds"], state["curve"]
        last_rest = state.get("last_rest", spent)
        del state
        same_check()
    elif step == 0:
        last_rest = 0.0

    asked = []
    stops = [s for s in (signal.SIGINT, getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)) if s is not None]
    previous = {s: signal.signal(s, lambda *_: asked.append(True)) for s in stops}
    pause_file = Path(str(ckpt) + ".pause")
    began = last_save = window_start = last_mains = time.time()
    window_step, hot_since, stopping, last = step, None, False, None
    annealing = step >= (1 - anneal_share) * updates
    copy_every = max(1, MILESTONE // per_update)

    def off_clock(reason, until):   # wait off the stopwatch; a stop request ends it
        nonlocal spent, began, window_start, window_step
        spent += time.time() - began
        write_log(f"{time.strftime('%H:%M:%S')} {reason}")
        while not until() and not asked and not pause_file.exists():
            time.sleep(5)
        began = window_start = time.time()   # (review 2 Dec) the speed reading leaves the wait out
        window_step = step
    while step < updates:
        if stopping or (a.stop_after and step >= a.stop_after):
            torch.cuda.synchronize()
            spent += time.time() - began
            save()
            if lead:
                pause_file.unlink(missing_ok=True)
            [signal.signal(s, h) for s, h in previous.items()]
            write_log(f"{time.strftime('%H:%M:%S')} paused at update {step:,}; carry on with the same command")
            return
        if LAPTOP:
            if step % 25 == 0:
                t = gpu_temp()
                hot_since = (hot_since or time.time()) if t >= HOT else None
                if t >= VERY_HOT or (hot_since and time.time() - hot_since >= HOT_FOR):
                    off_clock(f"GPU at {t:.0f} C: pausing until under {COOL} C", lambda: gpu_temp() < COOL)
                    hot_since = None
                if spent + time.time() - began - last_rest >= REST_EVERY:
                    end = time.time() + REST
                    off_clock("20-minute rest (every 4 hours of training)", lambda: time.time() >= end)
                    last_rest = spent
            if time.time() - last_mains >= 60:   # (review 2 Dec) by the clock, and cheap now
                last_mains = time.time()
                if not on_mains():
                    off_clock("on battery: waiting for mains", on_mains)
        done = step / updates
        if not annealing and done >= 1 - anneal_share:   # data_mix: a copy before the anneal, to compare the phases
            torch.cuda.synchronize()
            spent += time.time() - began
            copy("before_anneal")
            began, annealing = time.time(), True
        factor = min(1.0, (step + 1) / max(1, updates // 50)) * 0.5 * (1 + math.cos(math.pi * done))
        x, y = mix.next(main if done < 1 - anneal_share else anneal, rows)
        with torch.no_grad():
            model.before_step(x, step, done)
        last = train_step(x, y, factor)
        bad |= ~torch.isfinite(last)   # read at the agreements (no wait for the card here)
        step += 1
        scoring = step % a.every == 0 or step == updates
        if step % AGREE_EVERY == 0 or scoring or step % copy_every == 0:
            stopping, nan_seen, save_due = agree(asked or (lead and pause_file.exists()), bad,
                                                 lead and time.time() - last_save >= SAVE_EVERY)
            if nan_seen:   # no save: the last good checkpoint must not be overwritten with NaN weights
                stopped_nan()
        if step % a.check_every == 0:
            same_check()
        if step % copy_every == 0:
            spent += time.time() - began
            copy(f"{step * per_update / 1e9:.0f}B")
            began = time.time()
        if scoring:
            spent += time.time() - began
            overall, parts = score()
            rate = (step - window_step) * per_update / max(1e-9, time.time() - window_start)
            curve.append([step, round(overall, 4), round(spent, 1)])
            tl = last.float().reshape(1)
            replicas.sum_across(tl)
            report = temps()
            write_log(json.dumps({"time": time.strftime("%H:%M:%S"), "update": step, "of": updates,
                                  "hours": round(spent / 3600, 2), "loss_per_letter": round(overall, 4),
                                  "training_loss": round(tl.item() / world, 4), "by_source": parts,
                                  "pieces_per_s": round(rate), "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                  "gpu_C" if LAPTOP else "gpus_C_W_MHz": report,
                                  **({} if LAPTOP or max(g[0] for g in report) < SERVER_WARN else
                                     {"warning": f"a card at {SERVER_WARN} C or more: tell the owner"})}))
            if save_due or step == updates:
                save()
                last_save = time.time()
            began, window_start, window_step = time.time(), time.time(), step
    [signal.signal(s, h) for s, h in previous.items()]
    if agree(bad)[0]:
        stopped_nan()
    same_check()
    if lead:
        torch.save({"cfg": cfg, "plan": plan, "model": model.state_dict(), "updates": step, "pieces": step * per_update,
                    "training_seconds": round(spent), "curve": curve}, final)
    write_log(f"{time.strftime('%H:%M:%S')} done: {step:,} updates, {spent / 3600:.2f} hours, saved {final.name}")


def status(a):
    log = Path(a.logs) / f"{a.name}.log"
    for line in (log.read_text(encoding="utf-8").splitlines() if log.exists() else [])[-a.lines:]:
        print(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["build", "train", "pause", "status"])
    p.add_argument("--plan", default=str(HERE / "plan_nano.json"))
    p.add_argument("--data", default=str(ROOT / "data" / "nano"), help="the prepared text (manifest.json and <source>/)")
    p.add_argument("--name", default="slingergpt_nano")
    p.add_argument("--out", default=str(ROOT / "models"), help="checkpoints and copies")
    p.add_argument("--log-folder", "--logs", dest="logs", default=str(RESEARCH / "logs"),   # (3 Dec) under torchrun use
                   help="the log folder; under torchrun write --log-folder (torchrun takes --logs for its --logs-specs)")
    p.add_argument("--every", type=int, default=250, help="updates between score checks")
    p.add_argument("--check-every", type=int, default=100, help="updates between the cards' checksum comparisons")
    p.add_argument("--stop-after", type=int, default=0, help="for testing: save and stop at this update")
    p.add_argument("--lines", type=int, default=10)
    a = p.parse_args()
    if a.what == "pause":
        Path(a.out, f"{a.name}.ckpt.pause").touch()
        print("asked the training to save and stop")
    else:
        {"build": train, "train": train, "status": status}[a.what](a)
