"""GPU: scoring runs compiled (25 Nov: base.Model.compile_scoring) and gives what the uncompiled scoring gave, up to
16-bit rounding. One short job per part, one at a time (the old way of the facts quiz alone takes minutes):

    python -P test_scoring_compiled_gpu.py old NAME     models/NAME.pt scored the old way: nothing compiled, the facts
                                                        quiz by FactSource._scores, evals.py as audit/original has it.
                                                        Results and seconds go to work/test_results.
    python -P test_scoring_compiled_gpu.py new NAME     the same model scored compiled, compared with `old NAME`
    python -P test_scoring_compiled_gpu.py noise NAME   how far the two quizzes move when only the rounding moves
    python -P test_scoring_compiled_gpu.py loops NAME   compiled scoring while only 1, 2 or 3 loops are on
    python -P test_scoring_compiled_gpu.py run PLAN     how many compiled versions a run of run_PLAN.json needs
                                                        (PyTorch's limit is 8 per function; nls_lab.py leaves it there)
    python -P test_scoring_compiled_gpu.py train PLAN before    two training updates with the model code as it was
    python -P test_scoring_compiled_gpu.py train PLAN before    before compiled scoring (kept), the same again (how far
    python -P test_scoring_compiled_gpu.py train PLAN           apart two runs of one code end), then with today's code
"""
import copy
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEFORE = sys.argv[1:2] == ["train"] and sys.argv[3:4] == ["before"]
if BEFORE:   # the model files of audit/original/before_compiled_scoring, found ahead of today's
    for p in ("research", "research/nls", "research/nls/mech"):
        sys.path.insert(0, str(HERE.parents[4] / p))
    sys.path.insert(0, str(HERE.parent / "original" / "before_compiled_scoring"))
    import arch  # noqa: E402,F401
    import base  # noqa: E402,F401
    import loopslot5  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from torch._dynamo.eval_frame import _debug_get_cache_entry_list  # noqa: E402
from torch._dynamo.utils import calculate_time_spent  # noqa: E402
from torch.nn.attention import flex_attention  # noqa: E402

sys.path.insert(0, str(HERE))
import common  # noqa: E402  (sets the GPU memory cap)
from common import base, lab, loopslot5  # noqa: E402,F811

sys.path.insert(0, str(common.TEST50))
import evals  # noqa: E402
import facts  # noqa: E402

assert (Path(loopslot5.__file__).parent.name == "before_compiled_scoring") == BEFORE
KEPT = common.ROOT / "work" / "test_results"   # (on the project's drive; the temp folder's drive is nearly full)
KEPT.mkdir(parents=True, exist_ok=True)
torch._dynamo.config.fail_on_recompile_limit_hit = True   # a function over the limit stops the test (PyTorch's own
#                                                           way is to go on uncompiled, with one warning)


def val_batches(count=16):
    """Held-out batches as the harness (nls_lab.one) makes them for the 50M test runs: 16 windows of 1,024 pieces."""
    lab.SETUPS.setdefault("1m-bpe4096-1g", dict(lab.SETUPS["1m"], body="1m", data="data/pieces1g/bpe4096", cfg={"vocab": 4096}))
    held = lab.Windows("1m-bpe4096-1g", "val", 16, 1024, seed=7)
    return [held.next() for _ in range(count)]


@torch.no_grad()
def held_out(model, val):
    """nls_lab.one's held_out."""
    model.eval()
    return sum(model.loss(x, y)[0].item() for x, y in val) / len(val)


def clock(fn):
    """fn()'s result, its seconds, and how many of those went into building compiled programs."""
    torch.cuda.synchronize()
    built, t = calculate_time_spent().get("total_wall_time", 0.0), time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, round(time.perf_counter() - t, 2), round(calculate_time_spent().get("total_wall_time", 0.0) - built, 2)


def versions():
    """Compiled versions so far, per function PyTorch counts them for."""
    return {name: len(_debug_get_cache_entry_list(fn.__code__)) for name, fn in (
        ("training forward (features)", loopslot5.Model.features), ("training head + loss (head_loss)", base.Model.head_loss),
        ("scoring forward (score_features)", base.Model.score_features), ("scoring head + loss (score_loss)", base.Model.score_loss),
        ("mask builder (create_block_mask)", flex_attention.create_block_mask))}


def keeping(owner, name, plain=None):
    """owner.name answers as before, and what it answered is kept in the list this returns."""
    kept, plain = [], plain or getattr(owner, name)

    def call(*args):
        kept.append(plain(*args))
        return kept[-1]
    setattr(owner, name, call)
    return kept


# ---------------------------------------------------------------- old NAME / new NAME
def scored(name, compiled):
    """Every scoring part on models/NAME.pt: (numbers, seconds, each quiz sequence's score, far-back score tables)."""
    m, _ = evals.load(name)
    assert m.compiled_features is not None and not m.training
    if not compiled:
        m.compiled_features = None
    tok = Tokenizer.from_file(str(common.ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    text = np.memmap(common.ROOT / "data" / "pieces1g" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    val = val_batches()
    out, sec = {}, {}
    out["held-out loss"], sec["held-out, first time"], sec["held-out, building"] = clock(lambda: held_out(m, val))
    _, sec["held-out"], _ = clock(lambda: held_out(m, val))
    out["probe"], sec["probe, first time"], _ = clock(m.probe)
    _, sec["probe"], _ = clock(m.probe)

    src = facts.FactSource("bpe4096", 1024, seed=1)
    quiz = keeping(src, "_scores_fixed" if compiled else "_scores", getattr(facts.FactSource, "_scores_fixed" if compiled else "_scores"))
    out["facts"], sec["facts quiz"], sec["facts quiz, building"] = clock(lambda: src.evaluate(m, "cuda"))
    assert len(quiz) == 1 and not m.training

    if compiled:
        far = keeping(evals, "far_scores")
        out["near/far loss"], sec["near/far loss"], sec["near/far loss, building"] = clock(lambda: evals.near_far(m, text))
        out["far-back"], sec["far-back quiz"], sec["far-back quiz, building"] = clock(lambda: evals.far_back(m, text, tok))
        far = np.stack([sc.numpy() for sc, _ in far])
    else:
        orig = common.original("research_492m_test50m_evals")
        assert orig.DEV == "cuda"
        out["near/far loss"], sec["near/far loss"], _ = clock(lambda: orig.near_far(m, text))
        plain, last = orig.logits, []

        def logits(m, idx):   # orig.far_back's scores as they are, each question's last position kept
            s = plain(m, idx)
            last.append(s[0, -1].clone())
            return s
        orig.logits = logits
        out["far-back"], sec["far-back quiz"], _ = clock(lambda: orig.far_back(m, text, tok))
        cand = [tok.encode(n).ids[0] for n in evals.NAMES]   # each question's 16 name scores, as orig.far_back takes them
        far = torch.stack([torch.log_softmax(s, -1)[cand] for s in last]).double().cpu().numpy().reshape(len(evals.DIST), -1, 16)
    out["versions"] = versions()
    sec["peak GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    return out, sec, quiz[0], far


def old(name):
    out, sec, quiz, far = scored(name, compiled=False)
    np.savez(KEPT / f"scoring_compiled_{name}_old.npz", quiz=quiz, far=far, numbers=json.dumps([out, sec]))
    print(f"{name} scored the old way:\n{json.dumps(sec)}\n{json.dumps({k: v for k, v in out.items() if k != 'facts'})}")
    print(f"kept in {KEPT / f'scoring_compiled_{name}_old.npz'}")


def new(name):
    kept = np.load(KEPT / f"scoring_compiled_{name}_old.npz")
    (was, was_sec), was_quiz, was_far = json.loads(str(kept["numbers"])), kept["quiz"], kept["far"]
    out, sec, quiz, far = scored(name, compiled=True)
    print(f"{name}, seconds the old way: {json.dumps(was_sec)}\n{name}, seconds compiled:    {json.dumps(sec)}")
    print(f"compiled versions: {json.dumps(out['versions'])}")

    gap = out["held-out loss"] - was["held-out loss"]
    print(f"held-out loss {was['held-out loss']:.6f} -> {out['held-out loss']:.6f} ({gap:+.1e})")
    assert abs(gap) < 2e-4
    print(f"probe: {was['probe']} -> {out['probe']}")
    assert out["probe"] == was["probe"]
    print(f"near/far loss {was['near/far loss']} -> {out['near/far loss']}")
    assert max(abs(a - b) for a, b in zip(out["near/far loss"], was["near/far loss"])) < 2.5e-4

    # Both quizzes pick the best of 16 candidates, and no score is exact: 16-bit rounding falls differently in other
    # batches and in the compiled program (`noise NAME` measures by how much), so a pick between two candidates that
    # close can change. The bounds below are what that allows, not what a wrong program would stay under.
    print(f"far-back quiz {json.dumps(was['far-back'])} -> {json.dumps(out['far-back'])}")
    for d, a, b in zip(evals.DIST, was_far, far):
        turned = np.flatnonzero(a.argmax(1) != b.argmax(1))
        top = np.sort(a[turned], 1)
        print(f"  distance {d}: a name's score changes by {np.abs(b - a).mean():.3f} on average ({np.abs(b - a).max():.2f} at most); "
              f"{len(turned)} of {len(a)} picks changed, where the old way's first name led its second by at most "
              f"{(top[:, -1] - top[:, -2]).max() if len(turned) else 0:.3f}")
        assert len(turned) <= 0.03 * len(a) and np.abs(b - a).mean() < 0.05

    # the facts quiz, item by item: 16 candidates each, the right one first; right = no other candidate scores higher
    a, b = was_quiz.reshape(-1, 16), quiz.reshape(-1, 16)
    lead_a, lead_b = a[:, 0] - a[:, 1:].max(1), b[:, 0] - b[:, 1:].max(1)   # the right answer's lead over the best wrong one
    turned = np.flatnonzero((lead_a >= 0) != (lead_b >= 0))
    shares = {k: (was["facts"][k], out["facts"][k]) for k in out["facts"] if out["facts"][k] != was["facts"][k]}
    print(f"facts quiz: {len(a)} items, right the old way {(lead_a >= 0).mean():.4f}, compiled {(lead_b >= 0).mean():.4f}; a candidate's "
          f"score changes by {np.abs(b - a).mean():.4f} on average ({np.abs(b - a).max():.2f} at most); exact ties for first "
          f"place: {int((lead_a == 0).sum())} the old way, {int((lead_b == 0).sum())} compiled")
    print(f"  answers that changed: {len(turned)} of {len(a)} ({int((lead_b[turned] >= 0).sum())} to right, "
          f"{int((lead_b[turned] < 0).sum())} to wrong); the right answer's lead (or lag) in them the old way: half under "
          f"{np.median(np.abs(lead_a[turned])) if len(turned) else 0:.3f}, all under {np.abs(lead_a[turned]).max() if len(turned) else 0:.3f}")
    print(f"  of the {len(out['facts'])} numbers of the quiz's summary, {len(shares)} differ, by at most "
          f"{max((abs(x - y) for x, y in shares.values()), default=0):.4f}: {json.dumps(shares)}")
    assert len(turned) < 0.01 * len(a) and np.abs(b - a).mean() < 0.15
    assert all(abs(x - y) < 0.02 for x, y in shares.values())
    np.savez(KEPT / f"scoring_compiled_{name}_new.npz", quiz=quiz, far=far, numbers=json.dumps([out, sec]))
    print("compiled scoring OK")


# ---------------------------------------------------------------- noise NAME
@torch.no_grad()
def noise(name):
    """How far the two quizzes move when only the 16-bit rounding falls differently. Uncompiled: the old loop with
    batches of 64, not 256; with the input table nudged by 0.1% (rounding to 16-bit moves a number by 0.2% on
    average); the far-back questions in batches of 16, not alone. And compiled. Facts quiz: every 15th item."""
    m, _ = evals.load(name)
    program, table = m.compiled_features, m.tokens.weight
    exact = table.clone()
    src = facts.FactSource("bpe4096", 1024, seed=1)
    items = src.items()
    longest = int(np.argmax([len(s) for s in src.encode([" " + it[3] + " " + c for it in items for c in it[5]])])) // 16
    chosen = [items[k] for k in sorted({*range(0, len(items), 15), longest})]   # (the longest: the full quiz's shape)
    src.items = lambda: chosen

    def quiz(compiled=False, batch=256, nudged=False):
        m.compiled_features = program if compiled else None
        if nudged:
            torch.manual_seed(0)
            table.mul_(1 + 1e-3 * torch.randn_like(table))
        way = "_scores_fixed" if compiled else "_scores"
        kept = keeping(src, way, getattr(facts.FactSource, way))
        src.evaluate(m, "cuda", batch)
        table.copy_(exact)
        return kept[0].reshape(-1, 16)

    def moved(what, s, base):
        turned = int(((s[:, 0] >= s[:, 1:].max(1)) != (base[:, 0] >= base[:, 1:].max(1))).sum())
        print(f"  {what}: a candidate's score moves by {np.abs(s - base).mean():.4f} on average ({np.abs(s - base).max():.2f} at most); "
              f"answers changed: {turned} of {len(s)}", flush=True)
        return np.abs(s - base).mean()

    base = quiz()
    print(f"facts quiz, {len(base)} items, against the old loop (uncompiled, batches of 256):")
    moved("the old loop in batches of 64", quiz(batch=64), base)
    nudge = moved("the old loop, input table nudged by 0.1%", quiz(nudged=True), base)
    fast = moved("compiled", quiz(compiled=True), base)
    assert fast < 1.5 * nudge   # compiled scoring moves the scores no more than half a rounding of the input does

    tok = Tokenizer.from_file(str(common.ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    text = np.memmap(common.ROOT / "data" / "pieces1g" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    orig = common.original("research_492m_test50m_evals")
    cand = [tok.encode(n).ids[0] for n in evals.NAMES]
    plain, last = orig.logits, []

    def logits(m, idx):   # orig.far_back's scores as they are, each question's last position kept
        s = plain(m, idx)
        last.append(torch.log_softmax(s[0, -1], -1)[cand].double().cpu())
        return s
    orig.logits, orig.DIST = logits, evals.DIST[:1]
    m.compiled_features = None
    orig.far_back(m, text, tok)
    alone = torch.stack(last)
    d = evals.DIST[0]
    print(f"far-back quiz at distance {d}, {len(alone)} questions, against the old way (uncompiled, one question per pass):")
    for what, compiled in (("uncompiled, 16 questions per pass", False), ("compiled", True)):
        m.compiled_features = program if compiled else None
        sc = evals.far_scores(m, text, tok, d)[0]
        print(f"  {what}: a name's score moves by {(sc - alone).abs().mean():.3f} on average; picks changed: "
              f"{int((sc.argmax(1) != alone.argmax(1)).sum())}")
    print("noise measured OK")


# ---------------------------------------------------------------- loops NAME
@torch.no_grad()
def loops(name):
    """The compiled scoring program runs all 4 loops whatever number is on (loopslot5.Model.feats). With 1, 2 and 3
    loops on it must give what the uncompiled pass gives, which skips the loops that are off; it must stay one
    program; and what the loops that are off hold must not reach the result at all."""
    m, _ = evals.load(name)
    program = m.compiled_features
    val = val_batches(2)
    for share in (0.1, 0.27, 0.6, 0.8):
        m._grow_to(share)   # the loops on and their fades at this share of a run; the loops not on yet become copies
        m.compiled_features = None
        plain = held_out(m, val)
        m.compiled_features = program
        fast = held_out(m, val)
        print(f"share {share}: {m.loops_on} loops on, fades {[round(float(f), 2) for f in m.grow_fade]}: held-out loss uncompiled "
              f"{plain:.6f}, compiled {fast:.6f} ({fast - plain:+.1e})")
        # 16-bit rounding falls differently in the compiled program: about 0.01-0.03 on one piece's loss, either way,
        # so about 1e-4 on the average over these 2 batches (32,768 pieces), and a third of that over all 16
        assert abs(fast - plain) < 5e-4 and m.loops_on == 1 + sum(share >= s for s in m.grow)
        if m.loops_on < m.passes:
            per, state = m.loss(*val[0])[1], copy.deepcopy(m.state_dict())
            for key, d in m.loop_d.items():   # what the loops not on yet hold: 3 times as large, and other layer weights
                if int(key.rsplit("_", 1)[1]) >= m.loops_on:
                    d.mul_(3.0)
            for i, (g, p) in m.slot.items():
                if p >= m.loops_on:
                    for w in m.blocks[i].parameters():
                        w.add_(0.5)
            assert torch.equal(m.loss(*val[0])[1], per), "a loop that is not on reached the result"
            m.load_state_dict(state)
            print("   the loops not on yet, with other weights: the same result, bit for bit")
    v = versions()
    print(f"compiled versions: {json.dumps(v)}")
    assert v["scoring forward (score_features)"] == 1 and v["scoring head + loss (score_loss)"] == 1
    print("compiled scoring with loops off OK")


# ---------------------------------------------------------------- run PLAN
def run(plan):
    """A run's compiled versions: the harness's steps (nls_lab.one) at every stage of an 8,000-update run of the
    plan: updates with 1, 2, 3 and 4 loops on, before and after rounding starts; held-out scoring and the probe after
    each; at the end the facts quiz, and evals.py's two scores (in a real run those have a process of their own)."""
    cfg = common.plan(plan)
    model = common.build(cfg)
    opts = common.optimizers(model, cfg)
    model.compiled_features = torch.compile(model.features)
    src = facts.FactSource("bpe4096", cfg["ctx"], seed=cfg["seed"])
    val = val_batches(2)
    tok = Tokenizer.from_file(str(common.ROOT / "data" / "pieces" / "bpe4096" / "tokenizer.json"))
    text = np.memmap(common.ROOT / "data" / "pieces1g" / "bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    data = lab.Windows("1m-bpe4096-1g", "train", 32, cfg["ctx"], seed=2025)
    for share in (0.0, 0.0, 0.1, 0.25, 0.3, 0.5, 0.55, 0.75, 0.8, 0.95):
        step = int(share * cfg["rounds"])
        x, y = data.next()
        with torch.no_grad():
            model.before_step(x, step, share)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * model.group_lr_factor(g, 0.5)
        for xs, ys in zip(x.chunk(cfg["accum"]), y.chunk(cfg["accum"])):
            loss, per = model.loss(xs, ys)
            ((loss + model.aux_loss(xs, ys, per)) / cfg["accum"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        score, sec, built = clock(lambda: held_out(model, val))
        model.train()
        _, probe, _ = clock(model.probe)
        print(f"share {share}: {model.loops_on} loops on, rounding {'on' if model.rounding else 'off'}; update loss {loss.item():.3f}; "
              f"held-out ({len(val)} batches) {score:.3f} in {sec} s ({built} s building); probe {probe} s", flush=True)
    _, sec, built = clock(lambda: src.evaluate(model, "cuda"))
    print(f"facts quiz in {sec} s ({built} s building)", flush=True)
    model.eval()
    _, sec, built = clock(lambda: (evals.near_far(model, text), evals.far_back(model, text, tok)))
    print(f"evals.py's near/far loss and far-back quiz in {sec} s ({built} s building)")
    v, limit = versions(), torch._dynamo.config.recompile_limit
    print(f"run {plan}, compiled versions (limit {limit} per function): {json.dumps(v)}; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    assert limit == 8 and max(v.values()) <= limit
    # scoring: one program for held-out scoring (and evals.py: the same shape) whatever number of loops is on, one
    # for the facts quiz. Training: one per number of loops on.
    assert v["scoring forward (score_features)"] == 2 and v["scoring head + loss (score_loss)"] == 2
    assert v["training forward (features)"] == 4 and v["training head + loss (head_loss)"] == 1
    print("a run's compiled versions OK")


# ---------------------------------------------------------------- train PLAN [before]
def train(plan):
    """Two updates as the harness makes them (4 loops on, rounding on) from the same start on the same batch. The
    forward pass repeats bit for bit from one process to the next. The backward pass does not: the GPU adds some
    gradients up in whatever order they arrive, so two runs of one code already end some last bits apart. The first
    `before` run is kept; a second one measures that spread; today's code must match the kept run bit for bit in
    the forward pass and in every gradient that repeats, and end no further from it (all weights together, as a
    share of their size) than 3 times that spread. (Usually every gradient but the piece table's repeats. One second
    run of the old code in three repeated only 14 of 444, for a reason not found; the comparison then says little:
    start again from a fresh `before`.)"""
    cfg = common.plan(plan)
    model = common.build(cfg)
    opts = common.optimizers(model, cfg)
    model.compiled_features = torch.compile(model.features)
    torch.manual_seed(0)
    x = torch.randint(0, 4096, (32, cfg["ctx"] + 1), device="cuda")
    sha = lambda t: hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()
    forward, grads = {}, {}
    for step in (1, 2):
        with torch.no_grad():
            model.before_step(x[:, :-1], step, 0.8)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * model.group_lr_factor(g, 0.5)
        for n, xs in enumerate(x.chunk(cfg["accum"])):
            loss, per = model.loss(xs[:, :-1], xs[:, 1:])
            ((loss + model.aux_loss(xs[:, :-1], xs[:, 1:], per)) / cfg["accum"]).backward()
            if step == 1:   # every piece's loss in the first update: the forward pass alone
                forward[f"chunk {n}"] = sha(per)
        if step == 1:       # and its gradients, before anything is done with them
            grads = {name: sha(p.grad) for name, p in model.named_parameters() if p.grad is not None}
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
    weights = {name: p.detach().float().cpu() for name, p in model.named_parameters()}
    kept, spread = KEPT / f"scoring_compiled_train_{plan}.pt", KEPT / f"scoring_compiled_train_{plan}_spread.json"
    if BEFORE and not kept.exists():
        torch.save({"forward": forward, "grads": grads, "weights": weights}, kept)
        print(f"run {plan}, the code before compiled scoring: 2 updates; {len(grads)} gradients and {len(weights)} weights kept in {kept}")
        return
    was = torch.load(kept)
    assert set(weights) == set(was["weights"]) and set(grads) == set(was["grads"])
    repeats = sorted(k for k in grads if grads[k] == was["grads"][k])
    apart = (sum(float((weights[k].double() - was["weights"][k].double()).square().sum()) for k in weights)
             / sum(float(was["weights"][k].double().square().sum()) for k in weights)) ** 0.5
    who = "the code before, a second time," if BEFORE else "today's code"
    print(f"run {plan}, {who} against the code before: every piece's loss in the first update the same bits: "
          f"{forward == was['forward']}; its gradients the same bits: {len(repeats)} of {len(grads)}; after 2 updates the weights are "
          f"{apart:.1e} of their size apart")
    assert forward == was["forward"]
    if BEFORE:
        spread.write_text(json.dumps({"repeats": repeats, "apart": apart}))
        return
    one_code = json.loads(spread.read_text())
    assert set(one_code["repeats"]) <= set(repeats), "a gradient that repeats between two runs of the old code differs today"
    assert apart <= 3 * one_code["apart"]
    print(f"training OK: forward pass the same bits; the {len(one_code['repeats'])} gradients that repeat from run to run the same bits; "
          f"the weights after 2 updates {apart:.1e} apart, two runs of the old code {one_code['apart']:.1e}")


if __name__ == "__main__":
    {"old": old, "new": new, "noise": noise, "loops": loops, "run": run, "train": train}[sys.argv[1]](sys.argv[2])
    gc.collect()
