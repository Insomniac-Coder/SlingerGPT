"""GPU (verifier, 25 Nov): can the compiled forward pass ever run on something out of date? The fixes' own tests
ask the model which path it chose; this one looks at what the compiled program computed.

  1. ready-made 16-bit weights (w16): the shadows are changed after a rounding, without a new rounding. The compiled
     pass must then give what the uncompiled pass gives from the changed shadows (m + d + fix), not what the old
     w16 give; and switching between the two must not compile anything new the second time round.
     Also: which changes the "is it current" count sees (optimiser steps, fused AdamW included) and which not (.data)
  2. document masks: built outside the compiled pass for every batch. Two batches with documents ending at
     different places: the compiled pass on the second batch must use the second batch's mask (compared with the
     uncompiled pass, and with the uncompiled pass forced to use the first batch's mask), without compiling again.
     And on the GPU's own mask routine: a document inside a window = the same document alone.
  3. the picker's 32-bit scores: gradient of the registered operation against PyTorch's own (64-bit, numerically);
     the program-wide TF32 switch is still on after compiled passes
  4. the experts' multiply with each piece's results added up (grouped_mm sum_k): forward and both gradients
     against the sums written out in 64-bit, on sizes that do not fill a tile, with an expert that gets no piece and
     with rows wider than the matrix (the padding holds NaN: it must never be read)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (the GPU memory cap; TF32 on, as in training)
from common import arch  # noqa: E402
import grouped_mm  # noqa: E402

graphs = lambda: torch._dynamo.utils.counters["stats"]["unique_graphs"]
gap = lambda a, b: float((a.float() - b.float()).abs().mean())


def stored_weights():
    cfg = common.plan("B", small=True)
    model = common.build(cfg)
    model.compiled_features = torch.compile(model.features)
    torch.manual_seed(0)
    x = torch.randint(1, 4096, (8, cfg["ctx"]), device="cuda")
    with torch.no_grad():
        for d in model.loop_d.values():
            d.add_(torch.randn_like(d) * 0.01)
        model.before_step(x, 1, 0.8)
    current = lambda: model._stored_at is not None and model._stored_at == model._shadow_versions()
    assert current()
    h_stored = model.feats(x).detach()                      # compiled, from the ready-made weights
    with torch.no_grad():
        for d in model.loop_d.values():                     # an "update" with no rounding after it
            d.add_(torch.randn_like(d) * 0.02)
    assert not current()
    before = graphs()
    h_stale = model.feats(x).detach()                       # compiled: must add m + d + fix itself now
    first = graphs() - before
    compiled, model.compiled_features = model.compiled_features, None
    h_right = model.feats(x).detach()                       # uncompiled, from the changed shadows
    model.compiled_features = compiled
    right, wrong = gap(h_stale, h_right), gap(h_stored, h_right)
    with torch.no_grad():
        model.before_step(x, 2, 0.8)
    assert current()
    before = graphs()
    h_new = model.feats(x).detach()                         # compiled, from the 16-bit weights of the NEW rounding
    model.compiled_features = None
    h_new_right = model.feats(x).detach()
    model.compiled_features = compiled
    reread = gap(h_new, h_new_right), gap(h_stored, h_new_right)
    with torch.no_grad():
        next(iter(model.loop_m.values())).mul_(1.0)        # any in-place change
    assert not current()
    model.feats(x)
    again = graphs() - before
    print(f"1. compiled pass after the shadows changed without a new rounding: {right:.1e} from the uncompiled pass on the changed "
          f"shadows (the out-of-date 16-bit weights would give {wrong:.1e}); compiles when first out of date: {first}, on later switches: {again}")
    print(f"   after a new rounding the compiled pass reads the new 16-bit weights: {reread[0]:.1e} from the uncompiled pass (the first "
          f"rounding's would give {reread[1]:.1e})")
    assert right < 0.1 * wrong and again == 0 and reread[0] < 0.1 * reread[1]
    # what the count sees, and what make_optimizers' step hook is for: a fused AdamW step does not show in the count
    v = model._shadow_versions()
    d = next(iter(model.loop_d.values()))
    d.data.add_(0.0)
    data = model._shadow_versions() > v
    with torch.no_grad():
        d.add_(0.0)
    plain = model._shadow_versions() > v
    seen = {}
    for hook in (False, True):
        opts = model.make_optimizers("adamw", 1e-3)         # every matrix in fused AdamW
        if not hook:
            for o in opts:
                o._optimizer_step_post_hooks.clear()
        with torch.no_grad():
            model.before_step(x, 3, 0.8)
        model.loss(x, x)[0].backward()
        v = model._shadow_versions()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        seen[hook] = (model._shadow_versions() > v, current())
    print(f"   the change count sees: an in-place change {plain}; a change through .data {data}; a fused AdamW step {seen[True][0]}. "
          f"After a fused AdamW step the 16-bit weights still count as current: without the step hook {seen[False][1]}, with it {seen[True][1]}")
    assert plain and seen[False][1] and not seen[True][1]
    del model


def document_masks():
    cfg = common.plan("D", small=True)
    cfg.update(ctx=256, local_window=32, global_layers=[2, 6, 9])
    model = common.build(cfg)
    model.compiled_features = torch.compile(model.features)
    model.doc_end = 0
    torch.manual_seed(0)
    x1, x2 = (torch.randint(1, 4096, (4, 256), device="cuda") for _ in range(2))
    x1[:, [50, 130]] = 0
    x2[:, [20, 99, 199]] = 0
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02 * float(p.std() if p.numel() > 1 and p.std() > 0 else 1.0))
        model.before_step(x1, 1, 0.95)
    model.feats(x1)
    before = graphs()
    h2 = model.feats(x2).detach()                           # compiled, second batch: other documents
    compiles = graphs() - before
    compiled, model.compiled_features = model.compiled_features, None
    h_right = model.feats(x2).detach()
    model._use_stored, model._masks = True, model._attention_masks(x1)   # the first batch's masks on the second batch
    h_wrong = model.features(x2).detach()
    model._use_stored, model._masks = False, None
    right, wrong = gap(h2, h_right), gap(h_wrong, h_right)
    print(f"2. compiled pass on a second batch with other documents: {right:.1e} from the uncompiled pass (the first batch's masks "
          f"would give {wrong:.1e}); compiles for the second batch: {compiles}")
    assert right < 0.2 * wrong and compiles == 0
    model.eval()
    with torch.no_grad():
        whole, alone = model.features(x2).float(), model.features(x2[:, 100:200]).float()
        model.doc_end = None
        unmasked = model.features(x2).float()
    inside, off = gap(whole[:, 100:200], alone), gap(unmasked[:, 100:200], alone)
    print(f"   GPU mask routine (scoring path): a document inside a window against the same document alone: {inside:.1e} (without the mask {off:.1e})")
    assert inside < 0.2 * off
    model.compiled_features = compiled
    del model


def picker():
    torch.manual_seed(0)
    x, w = (torch.randn(5, 7, dtype=torch.float64, requires_grad=True), torch.randn(3, 7, dtype=torch.float64, requires_grad=True))
    assert torch.autograd.gradcheck(arch._scores32, (x, w))
    x, w = (torch.randn(64, 32, device="cuda", requires_grad=True), torch.randn(16, 32, device="cuda", requires_grad=True))
    f = torch.compile(lambda a, b: torch.sigmoid(arch._scores32(a, b)).square().sum())
    g = torch.autograd.grad(f(x, w), (x, w))
    with arch._no_tf32():
        ref = torch.autograd.grad(torch.sigmoid(x.double() @ w.double().t()).square().sum(), (x, w))
    worst = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(g, ref))
    print(f"3. picker scores: gradient check of the registered operation in 64-bit passed; compiled, its gradients against the 64-bit "
          f"ones: {worst:.1e}; TF32 still on afterwards: {torch.backends.cuda.matmul.allow_tf32}")
    assert worst < 2e-3 and torch.backends.cuda.matmul.allow_tf32    # (the gradient multiplies run in TF32, as before)


def sum_k():
    torch.manual_seed(0)
    E, k, N, f, width, w = 4, 2, 37, 10, 16, 24            # 74 slots: not a full 64-row tile; rows 16 wide, 10 used
    ids = torch.randint(0, E - 1, (N * k,), device="cuda")  # the last expert gets no piece
    counts = torch.zeros(E, dtype=torch.long, device="cuda").scatter_add_(0, ids, torch.ones_like(ids))
    order = ids.to(torch.uint8).argsort(stable=True)
    assert torch.equal(order, ids.argsort(stable=True))     # 8-bit keys: the same order as the 64-bit sort it replaced
    meta = grouped_mm.make_meta(counts)
    hb = torch.randn(N * k, width, device="cuda").bfloat16()
    hb[:, f:] = float("nan")
    hb.requires_grad_(True)
    Wd = (torch.randn(E, f, w, device="cuda") * 0.3).bfloat16().requires_grad_(True)
    R = torch.randn(N, w, device="cuda")
    y = grouped_mm.grouped_mm(hb, Wd, meta, order, k, sum_k=True)
    (y * R).sum().backward()
    # written out in 64-bit: sorted row r belongs to expert ids[order[r]], slot order[r], piece order[r] // k
    h64, W64, e_of, piece = hb.detach()[:, :f].double(), Wd.detach().double(), ids[order], order // k
    rows = torch.einsum("rf,rfw->rw", h64, W64[e_of])                                      # each sorted row's result
    want_y = torch.zeros(N, w, dtype=torch.float64, device="cuda").index_add_(0, piece, rows.bfloat16().double())
    dy = R.bfloat16().double()[piece]                                                      # the gradient each row reads
    want_dx = torch.einsum("rw,rfw->rf", dy, W64[e_of])
    want_dw = torch.zeros(E, f, w, dtype=torch.float64, device="cuda").index_add_(0, e_of, torch.einsum("rf,rw->rfw", h64, dy))
    rel = lambda a, b: float((a.double() - b).abs().max() / b.abs().max())
    gy, gx, gw = rel(y, want_y), rel(hb.grad[:, :f], want_dx), rel(Wd.grad, want_dw)
    print(f"4. grouped multiply with the k results added up (74 slots, an expert with no piece, NaN in the padding): output {gy:.1e}, "
          f"input gradient {gx:.1e}, matrix gradient {gw:.1e} (gap / largest value; 16-bit results: one step is 3.9e-3); "
          f"the empty expert's gradient is zero: {bool((Wd.grad[E - 1] == 0).all())}")
    assert y.dtype == torch.float32 and bool(torch.isfinite(y).all()) and bool(torch.isfinite(Wd.grad).all())
    assert gy < 8e-3 and gx < 8e-3 and gw < 8e-3 and bool((Wd.grad[E - 1] == 0).all())
    tuned = grouped_mm.tuning()
    keys = list(tuned)
    grouped_mm._chosen.clear()
    grouped_mm.use_tuning(tuned)
    print(f"   tile choices kept per size class (key = K, N, bias, modes, SIZE, types), e.g. {keys[0]}; handed over and back unchanged: "
          f"{grouped_mm.tuning() == tuned}")
    assert grouped_mm.tuning() == tuned and len(keys) >= 3


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("stored", stored_weights), ("masks", document_masks), ("picker", picker), ("sum_k", sum_k)):
        if part in ("all", name):
            fn()
    print("compiled state OK")
