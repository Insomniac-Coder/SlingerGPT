"""Training one model as identical copies (replicas), one per GPU and process, each working on its own share of every
batch (24 Nov, for the 500M on 8 GPUs). Built on torch.distributed; with one process every function here does nothing.

The replicas must stay bit for bit the same, so everything a replica writes into its weights or buffers has to come
out the same on every GPU:

  - gradients: every replica computes its own from its share of the batch; average_gradients() replaces them with the
    average over all replicas (the gradient of the whole batch) before clipping and the optimiser step. This also
    covers loops that are not switched on yet: their parameters have no gradient on any replica and are skipped on
    all of them alike (torch's DistributedDataParallel stops with an error on parameters without a gradient).
  - the picker balance (loopslot5.Model.before_step) moves each expert's bias by its load. Each replica counts only
    its own pieces, so the loads are added up over the replicas first (sum_across).
  - the 4+11 rounding, the reach clamp, the exact-copy choice and the optimiser steps depend only on the weights,
    which are the same everywhere, and are computed the same way on every GPU: the Lloyd refit adds up whole numbers
    (research/slot_round.py), nothing depends on the order in which a GPU happens to finish its additions.
  - the experts' multiply routines must be the same on every GPU: pass one process's grouped_mm.tuning() to the
    others (grouped_mm.use_tuning) before the first step, or let one process run a step first (the choice is then
    read from disk by the others).

One training update on every replica, in this order:
    model.before_step(x, step, share)                 the same on all (the loads are added up inside)
    loss.backward() on this replica's share of the batch (in one or more chunks)
    average_gradients(model.parameters())
    clip the gradient norm, step the optimisers       the same on all

training_state() / load_training_state() save and restore everything a run needs to continue exactly where it stopped.
"""
import torch
import torch.distributed as dist


def count():
    """How many replicas train together (1 if torch.distributed has not been set up)."""
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def sum_across(t):
    """t replaced, in place, by its sum over all replicas."""
    if count() > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


@torch.no_grad()
def average_gradients(params, small=1 << 20):
    """Every gradient replaced by its average over the replicas. Parameters without a gradient are skipped (they must
    be without one on every replica). Gradients of at least `small` numbers are averaged where they are, one message
    each; the many smaller ones (norms, biases, pickers) are packed into one message."""
    n = count()
    if n == 1:
        return
    grads = [p.grad for p in params if p.grad is not None]
    packed = [g for g in grads if g.numel() < small]
    for g in grads:
        if g.numel() >= small:
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g.div_(n)
    if packed:
        flat = torch.cat([g.flatten() for g in packed])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(n)
        for g, part in zip(packed, flat.split([g.numel() for g in packed])):
            g.copy_(part.view_as(g))


@torch.no_grad()
def identical(model):
    """True if every replica holds the same model: each replica sums every parameter and saved buffer (in 64-bit),
    and the largest and smallest of these sums over the replicas are compared. A cheap check a trainer can run now
    and then (and the benchmark runs at its end): replicas that drifted apart show up here."""
    marks = torch.stack([t.double().sum() for t in model.state_dict().values()])
    low, high = marks.clone(), marks.clone()
    if count() > 1:
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
    return bool((low == high).all())


def same_tuning(first_pass):
    """first_pass(): one forward and backward pass with nothing sent between the replicas (so no before_step in it:
    that adds the picker loads up over the replicas, and a replica doing it alone waits for the others for ever).
    Replica 0 runs it first (compiling, and timing the experts' candidate tile sizes); the others then take over
    its choices and run it too, so that all replicas multiply with the same routines. Call it, after a before_step
    on all replicas, before the first update at every new window length or chunk size (each has its own tile sizes)."""
    try:
        import grouped_mm
    except ImportError:   # no Triton on this machine (CPU checks): the experts then run without tiles to choose
        grouped_mm = None
    if count() == 1 or grouped_mm is None:
        return first_pass()
    chosen = [None]
    if dist.get_rank() == 0:
        first_pass()
        chosen = [grouped_mm.tuning()]
    dist.broadcast_object_list(chosen, src=0)
    if dist.get_rank() != 0:
        grouped_mm.use_tuning(chosen[0])
        first_pass()


def training_state(model, opts):
    """Everything needed to continue a run exactly where it stopped: the model's state_dict (weights, value lists,
    exact-copy marks, picker biases, loop fades), the rotary base, the picker loads counted since the last update
    (a buffer that is not in the state_dict, but the next update's balance step reads it; each replica has counted
    only its own pieces, so they are added up here) and the optimisers' states (FastMuon's momentum included).
    Call it on every replica at the same point (it sends the loads between them); the result is the same on all, so
    one of them saves it. The training loop's own state (step, clock, the data order) is the trainer's to save."""
    return {"model": model.state_dict(), "rope_base": model.c.rope_base,   # (the rotary tables are not in the state_dict)
            "loads": {n: sum_across(b.clone()) for n, b in model.named_buffers() if n.endswith("expert_load")},
            "optimizers": [o.state_dict() for o in opts]}


@torch.no_grad()
def load_training_state(model, opts, state):
    """On every replica. The saved picker loads are the whole batch's: replica 0 takes them, the others start at 0."""
    model.load_state_dict(state["model"])
    model.set_rope_base(state["rope_base"])
    buffers = dict(model.named_buffers())
    first = count() == 1 or dist.get_rank() == 0
    for n, b in state["loads"].items():
        buffers[n].copy_(b) if first else buffers[n].zero_()
    for o, s in zip(opts, state["optimizers"]):
        o.load_state_dict(s)
