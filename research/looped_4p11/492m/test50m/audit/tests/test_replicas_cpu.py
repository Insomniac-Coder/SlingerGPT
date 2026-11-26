"""CPU, several processes (torch.distributed with gloo): the loop model trained as identical replicas, as the 500M
will be on 8 GPUs (research/nls/mech/replicas.py). Small model with run G's options (experts, exact copies, loop
growing with its own loop schedules), 10 updates through all three loop switch-ons.

  1. 2 and 4 replicas: after the last update every replica has bit for bit the same weights, value lists, exact-copy
     marks, picker biases and optimiser state
  2. against one process that takes the same batch in the same chunks: 2 replicas are bit for bit the same through
     all 10 updates (adding two gradients gives the same sum in either order). 4 replicas add four gradients in the
     order the message library chooses, so they agree with one process to rounding after one update; over more
     updates that last-bit difference grows as it would between any two runs (rounded codes and expert picks flip)
  3. stop and continue: 2 replicas restarted from the state saved after update 5 end bit for bit as the run that was
     never stopped (FastMuon momentum [32], picker loads, value lists, exact-copy marks, loop fades)

    python -P test_replicas_cpu.py          (starts the worker processes itself)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import replicas  # noqa: E402

SHARES = (0.0, 0.1, 0.24, 0.26, 0.3, 0.5, 0.52, 0.76, 0.8, 0.92)   # the share of the run at each update
SAVE_AFTER = 5                                                     # updates done when the state is saved
TEXTS = 8                                                          # texts per update, over all replicas


def train(world, rank, folder, chunks=1, resume=False, updates=len(SHARES)):
    """The first `updates` updates (or, resumed, those after the saved state) on one replica of `world`; world 1: one
    process taking each batch in `chunks` chunks. Saves the final state as <folder>/<name>_<rank>.pt."""
    torch.set_num_threads(1)
    cfg = common.plan("G", small=True)
    model = common.build(cfg, device="cpu")
    opts = common.optimizers(model, cfg)
    name = f"world{world}_{updates}" + ("_resumed" if resume else f"_chunks{chunks}" if world == 1 else "")
    first = 0
    if resume:
        replicas.load_training_state(model, opts, torch.load(folder / "saved.pt"))
        first = SAVE_AFTER
    for t in range(first, updates):
        x = torch.randint(0, 4096, (TEXTS, cfg["ctx"] + 1), generator=torch.Generator().manual_seed(100 + t))
        with torch.no_grad():
            model.before_step(x, t, SHARES[t])
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * model.group_lr_factor(g, 0.5)
        if world > 1:
            mine = x.chunk(world)[rank]
            model.loss(mine[:, :-1], mine[:, 1:])[0].backward()
            replicas.average_gradients(model.parameters())
        else:
            for part in x.chunk(chunks):
                (model.loss(part[:, :-1], part[:, 1:])[0] / chunks).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if t + 1 == SAVE_AFTER and world == 2 and not resume:
            saved = replicas.training_state(model, opts)   # on every replica (it adds up their picker loads)
            if rank == 0:
                torch.save(saved, folder / "saved.pt")
    assert replicas.identical(model)
    if world > 1:   # and the check does notice a replica that differs
        keep = model.norm.weight.data[0].clone()
        model.norm.weight.data[0] += float(rank) * 1e-3
        assert not replicas.identical(model)
        model.norm.weight.data[0] = keep
    torch.save(replicas.training_state(model, opts), folder / f"{name}_{rank}.pt")


def gap(a, b):
    """The largest difference between two saved states (0.0: bit for bit the same)."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        return max([gap(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max([gap(x, y) for x, y in zip(a, b)] or [0.0])
    if torch.is_tensor(a):
        return 0.0 if torch.equal(a, b) else max(float((a.double() - b.double()).abs().max()), 1e-300)
    assert a == b, (a, b)
    return 0.0


def replicas_run(world, folder, resume=False, updates=len(SHARES)):
    port = 29500 + world + 10 * resume + 20 * (updates != len(SHARES))
    jobs = [subprocess.Popen([sys.executable, "-P", __file__, "replica", str(world), str(rank), str(port), str(folder),
                              str(int(resume)), str(updates)]) for rank in range(world)]
    assert all(j.wait(timeout=900) == 0 for j in jobs), "a replica failed"
    name = f"world{world}_{updates}" + ("_resumed" if resume else "")
    return [torch.load(folder / f"{name}_{rank}.pt") for rank in range(world)]


def one_process(chunks, folder, updates=len(SHARES)):
    train(1, 0, folder, chunks=chunks, updates=updates)
    return torch.load(folder / f"world1_{updates}_chunks{chunks}_0.pt")


def main():
    start = common.build(common.plan("G", small=True), device="cpu").state_dict()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        states = replicas_run(2, folder)
        single = one_process(2, folder)
        between, to_single = gap(states[0], states[1]), gap(states[0], single)
        print(f"2 replicas, {len(SHARES)} updates through loop growing: largest difference between the replicas {between:.1e}, from one "
              f"process with 2 chunks {to_single:.1e} (training moved the weights by up to {gap(single['model'], start):.1e})")
        assert between == 0 and to_single == 0
        resumed = replicas_run(2, folder, resume=True)
        print(f"2 replicas stopped after update {SAVE_AFTER} and continued from the saved state: difference from the run that was "
              f"never stopped {gap(resumed[0], states[0]):.1e}, between the replicas {gap(resumed[0], resumed[1]):.1e}")
        assert gap(resumed[0], states[0]) == 0 and gap(resumed[0], resumed[1]) == 0
        states = replicas_run(4, folder)
        between = max(gap(states[0], s_) for s_ in states[1:])
        first, single = replicas_run(4, folder, updates=1), one_process(4, folder, updates=1)
        weights = {k: v for k, v in first[0]["model"].items() if v.dtype.is_floating_point and not k.startswith(("fix_", "wlev_"))}
        to_single = gap(weights, {k: single["model"][k] for k in weights})
        moved = gap(weights, {k: start[k] for k in weights})
        print(f"4 replicas, {len(SHARES)} updates: largest difference between the replicas {between:.1e}; after 1 update, from one process "
              f"with 4 chunks: weights {to_single:.1e} (that update moved them by up to {moved:.1e}; a last-bit difference in a "
              f"gradient goes through Muon's 16-bit orthogonalising)")
        assert between == 0 and max(gap(first[0], s_) for s_ in first[1:]) == 0 and to_single < 1e-3 * moved
    print("replicas OK")


if __name__ == "__main__":
    if sys.argv[1:2] == ["replica"]:
        world, rank, port, folder, resume = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], Path(sys.argv[5]), bool(int(sys.argv[6]))
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
        train(world, rank, folder, resume=resume, updates=int(sys.argv[7]))
        dist.destroy_process_group()
    else:
        main()
