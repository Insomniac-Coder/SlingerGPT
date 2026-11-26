"""Stage 0 of I11 Mirror Memory (research/nls/invent/shortlist.md): the memory alone, no language model.

    CUDA_VISIBLE_DEVICES=-1 python -P research/nls/mech/mirror_gate.py tiny    CPU check of this script, ~2 minutes
    python -P research/nls/mech/mirror_gate.py full                              the GPU gate, about 25 minutes

Made-up two-word names (X) and titles (Y, " The <word> <noun>", so every title shares its first piece), coded as in
the language model (mirror.phrase_signatures over the 4,096 pieces). Each fact X -> Y is trained in text order only:
mean ||M(a_X) - (a_Y - a_X)||^2, Adam at 0.01 (5x the base rate) without decay, warm-up then cosine to zero, the
gradient clipped at 1, beta 4 -> 24 for the log-sum-exp energy. Reverse recall: show Y, and the stored signature
nearest to M(a_Y) (largest dot product, over every phrase of that run) must be X. Forward: M(a_X) nearest to one of
X's partners. The untied control has separate W_in and W_out with the same rows (so twice the weights).

full: first the gate (20,000 facts seen 100 times each, mixed with 200,000 one-off noise pairs: a filler word next
to a fact phrase or to another filler, either order), for d in {96, 192, 256}, the three energies, tied and untied,
1 and 3 partners per name; then the load sweep (1,000 / 10,000 / 100,000 facts, 30 sightings each). Memory: 32,768
rows at d = 96, 16,384 rows at d = 192 and 256 (3.1M, 3.1M, 4.2M weights). GATE (1 partner): some tied memory
reaches >= 40% reverse recall and its untied control (same d and energy) at most half of that. Results are appended
to research/nls/logs/mirror_gate.jsonl as they come; it pauses above 85 C and stops at 90 C. Its GPU time is added
to logs/sitting.json, so the queue (nls_lab.py) counts it toward the 30-minute break after 110 minutes.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror  # noqa: E402
from mirror import Memory, ROOT, codes, phrase_signatures, facts  # noqa: E402

LOG = HERE.parent / "logs" / "mirror_gate.jsonl"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def made_up(n_names, n_titles, n_fillers, seed=0):
    """Unique phrases as piece-id lists: names, titles, fillers."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    rng = np.random.default_rng(seed)
    word = lambda k: "".join(rng.choice(facts.SYL, k)).capitalize()

    def unique(n, make):
        out = set()
        while len(out) < n:
            out.add(make())
        return sorted(out)
    names = unique(n_names, lambda: f" {word(2)} {word(int(rng.integers(2, 4)))}")
    titles = unique(n_titles, lambda: f" The {word(int(rng.integers(2, 4)))} {rng.choice(facts.NOUN)}")
    fillers = unique(n_fillers, lambda: " " + word(3).lower())
    order = [rng.permutation(len(v)) for v in (names, titles, fillers)]
    names, titles, fillers = ([v[i] for i in o] for v, o in zip((names, titles, fillers), order))
    return [e.ids for e in tok.encode_batch(names + titles + fillers)], len(names), len(titles)


def rows_for(d):
    return 32768 if d <= 128 else 16384


def gpu_temp():
    try:
        return float(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], text=True).split()[0])
    except Exception:
        return 0.0


def run(sig, facts_xy, noise_xy, d, rows, energy, tied, sightings, device, steps_min=300, batch_max=1024, lr=1e-2, sample=2000, seed=0):
    torch.manual_seed(seed)
    fx = torch.as_tensor(facts_xy, device=device)
    stream = torch.cat([fx.repeat(sightings, 1)] + ([torch.as_tensor(noise_xy, device=device)] if len(noise_xy) else []))
    stream = stream[torch.randperm(len(stream), device=device)]
    batch = min(batch_max, math.ceil(len(stream) / steps_min))
    steps = math.ceil(len(stream) / batch)
    mem = Memory(d, rows, energy, tied).to(device)
    opt = torch.optim.Adam(mem.parameters(), lr=lr, betas=(0.9, 0.95))
    warm = max(1, steps // 50)
    began = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
        mem.set_share(step / steps)
        bx, by = stream[step * batch:(step + 1) * batch].unbind(1)
        ax, ay = sig[bx], sig[by]
        loss = (mem(F.normalize(ax, dim=-1)) - (ay - ax)).square().sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()
    took = time.time() - began
    # scoring: over every phrase this run used
    with torch.no_grad():
        used = torch.unique(stream.flatten())
        pool = sig[used]
        owner = torch.full((len(sig),), -1, device=device)
        owner[fx[:, 1]] = fx[:, 0]
        test = fx[torch.randperm(len(fx), device=device)[:sample]]
        hits = {"reverse": 0, "forward": 0}
        for at in range(0, len(test), 256):
            x, y = test[at:at + 256].unbind(1)
            rev = used[(mem(F.normalize(sig[y], dim=-1)) @ pool.t()).argmax(1)]
            fwd = used[(mem(F.normalize(sig[x], dim=-1)) @ pool.t()).argmax(1)]
            hits["reverse"] += int((rev == x).sum())
            hits["forward"] += int((owner[fwd] == x).sum())
    if not math.isfinite(loss.item()):   # diverged: nothing recalled
        hits = {"reverse": 0, "forward": 0}
    return {"reverse": round(hits["reverse"] / len(test), 4), "forward": round(hits["forward"] / len(test), 4),
            "final pair loss": round(loss.item(), 4), "steps": steps, "batch": batch, "train seconds": round(took, 1),
            "weights M": round(sum(p.numel() for p in mem.parameters()) / 1e6, 3)}


def setup(n_facts, partners, n_noise, n_names, n_titles, n_total, rng):
    """Fact pairs (name index, title index) and noise pairs, as indices into the phrase list."""
    nx = n_facts // partners
    names = np.arange(nx)
    facts_xy = np.stack([np.repeat(names, partners), n_names + np.arange(nx * partners)], 1)
    fillers = np.arange(n_names + n_titles, n_total)
    if not n_noise:
        return facts_xy, np.zeros((0, 2), dtype=np.int64)
    in_play = np.concatenate((facts_xy.flatten(), fillers))
    a, b = rng.choice(in_play, n_noise), rng.choice(fillers, n_noise)
    swap = rng.random(n_noise) < 0.5
    noise = np.stack([np.where(swap, b, a), np.where(swap, a, b)], 1)
    return facts_xy, noise[noise[:, 0] != noise[:, 1]]


def main(mode):
    device = "cuda" if mode == "full" and torch.cuda.is_available() else "cpu"
    if mode == "full":
        assert device == "cuda", "full mode is the GPU gate"
        free, total = torch.cuda.mem_get_info()   # as lab.py: fail with an error instead of spilling into system memory
        torch.cuda.set_per_process_memory_fraction(max(0.1, (free - 0.5 * 2**30) / total))
        torch.backends.cuda.matmul.allow_tf32 = True
        dims, energies = (96, 192, 256), ("cubic", "sixth", "lse")
        gate_facts, gate_noise, gate_seen = 20_000, 200_000, 100
        loads, load_seen = (1_000, 10_000, 100_000), 30
        n_names, n_titles, n_fillers = 100_000, 100_000, 20_000
        rows = rows_for
    else:
        dims, energies = (64,), ("cubic", "sixth", "lse")
        gate_facts, gate_noise, gate_seen = 600, 6_000, 100
        loads, load_seen = (300, 1_000), 30
        n_names, n_titles, n_fillers = 1_000, 1_000, 600
        rows = lambda d: 2048
    t0 = time.time()
    seqs, n_names, n_titles = made_up(n_names, n_titles, n_fillers)
    print(f"{len(seqs)} phrases, {np.mean([len(s) for s in seqs]):.1f} pieces on average, made in {time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(1)
    jobs = []   # (stage, facts, partners, noise, sightings)
    for k in (1, 3):
        jobs.append(("gate", gate_facts, k, gate_noise, gate_seen))
    for n in loads:
        for k in (1, 3):
            jobs.append(("load", n, k, 0, load_seen))
    results = []
    for d in dims:
        sig = phrase_signatures(codes(4096, d), seqs).to(device)
        for stage, n, k, noise, seen in jobs:
            fxy, nxy = setup(n, k, noise, n_names, n_titles, len(seqs), rng)
            for energy in energies:
                for tied in (True, False):
                    if device == "cuda":
                        while (temp := gpu_temp()) >= 85:
                            if temp >= 90:
                                print(f"stopped: the GPU is at {temp:.0f} C", flush=True)
                                return summarise(results, mode)
                            print(f"resting: the GPU is at {temp:.0f} C", flush=True)
                            time.sleep(60)
                    r = run(sig, fxy, nxy, d, rows(d), energy, tied, seen, device)
                    r = {"stage": stage, "facts": n, "partners": k, "noise pairs": len(nxy), "sightings": seen, "d": d,
                         "rows": rows(d), "energy": energy, "tied": tied, **r}
                    results.append(r)
                    print(f"{stage:4} {n:7} facts x{k} noise {len(nxy):6} d {d:3} {energy:5} {'tied  ' if tied else 'untied'}: "
                          f"reverse {r['reverse']:.3f} forward {r['forward']:.3f} ({r['train seconds']:.0f} s, {r['steps']} steps)", flush=True)
                    if mode == "full":
                        LOG.parent.mkdir(exist_ok=True)
                        with LOG.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({**r, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    print(f"all done in {(time.time() - t0) / 60:.1f} minutes")
    return summarise(results, mode)


def summarise(results, mode):
    """The gate verdict, 1 partner: best tied memory with its untied control."""
    gate = {(r["d"], r["energy"], r["tied"]): r for r in results if r["stage"] == "gate" and r["partners"] == 1}
    best, verdict = None, "FAIL"
    for (d, energy, tied), r in sorted(gate.items(), key=lambda kv: -kv[1]["reverse"]):
        u = gate.get((d, energy, False))
        if not (tied and u and r["weights M"] <= 4.3):
            continue
        best = best or (d, energy, r, u)   # reported on FAIL: the best tied memory
        if r["reverse"] >= 0.40 and u["reverse"] <= r["reverse"] / 2:   # any tied memory that passes, best first
            best, verdict = (d, energy, r, u), "PASS"
            break
    if best:
        d, energy, r, u = best
        k3 = {(x["energy"], x["tied"]): x["reverse"] for x in results if x["stage"] == "gate" and x["partners"] == 3 and x["d"] == d}
        print(f"GATE {verdict}: best tied memory d {d}, {energy}: reverse recall {r['reverse']:.3f} (untied control "
              f"{u['reverse']:.3f}); with 3 partners per name {k3.get((energy, True), float('nan')):.3f} vs {k3.get((energy, False), float('nan')):.3f}")
        print(f"args for the stage-1 plan: {json.dumps({'d': d, 'rows': r['rows'], 'energy': energy})}")
    else:
        print("GATE FAIL: no tied result")
    return verdict, best


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    if mode == "tiny":   # the verdict rule: the best tied memory fails on its control, a lesser one passes
        fake = [{"stage": "gate", "partners": 1, "d": d, "energy": e, "tied": t, "reverse": v, "weights M": 4.19, "rows": 16384}
                for d, e, t, v in ((256, "lse", True, 0.7), (256, "lse", False, 0.5), (192, "sixth", True, 0.45), (192, "sixth", False, 0.1))]
        v, b = summarise(fake, "tiny")
        assert v == "PASS" and b[:2] == (192, "sixth"), (v, b)
        assert summarise(fake[:2], "tiny")[0] == "FAIL"
        print("PASS gate verdict rule (any tied memory with a weak enough control)\n")
    began = time.time()
    try:
        verdict, best = main(mode)
    finally:
        if mode == "full":   # count this GPU time in the queue's sitting (nls_lab.py: 30-minute break after 110 minutes)
            sitting = LOG.parent / "sitting.json"
            sit = json.loads(sitting.read_text()) if sitting.exists() else {"run_seconds": 0, "last_end": 0}
            if began - sit["last_end"] > 30 * 60:
                sit["run_seconds"] = 0
            sit["run_seconds"] += time.time() - began
            sit["last_end"] = time.time()
            LOG.parent.mkdir(exist_ok=True)
            sitting.write_text(json.dumps(sit))
    if mode == "tiny":   # a check of the script, not of the idea: everything runs, and the tied memory learns
        import warnings
        warnings.filterwarnings("ignore")
        d, energy, r, u = best
        print(f"{'PASS' if r['forward'] > 0.5 else 'FAIL'} tiny gate: the tied memory learns its facts (forward {r['forward']:.3f})")
        print(f"{'PASS' if r['reverse'] > u['reverse'] else 'FAIL'} tiny gate: tied reverses better than untied "
              f"({r['reverse']:.3f} vs {u['reverse']:.3f}); full-size verdict is for the GPU run")
