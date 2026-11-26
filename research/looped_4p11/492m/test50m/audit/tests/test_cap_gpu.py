"""GPU: the score cap inside the sliced loss (research/fused_ce.py, owner's change of 25 Nov). Above 8,192 word pieces
(the 500M has 16,384) the loss is worked out in slices and never went through the model's head(), where the cap
(cap x tanh(score / cap)) is applied, so such a model would have trained without its cap.

  1. the sliced loss with the cap against the unsliced, written-out loss with the cap, at 16,384 word pieces: loss and
     the gradients of the hidden states, the output matrix and the bias
  2. with no cap the sliced loss is bit for bit the old one (loss and all three gradients)
  3. a small loop model with 16,384 word pieces and out_cap 30: training loss (sliced, compiled forward), held-out
     scoring (the same path) and the facts quiz's route (token_logprobs through head()) all give the capped loss, and
     the gradients of every parameter match the unsliced head_loss
  4. time and peak memory of one chunk (16 texts of 1,024 pieces, width 1,280, 16,384 word pieces): old sliced loss,
     new without the cap, new with the cap
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets the GPU memory cap)
from fused_ce import fused_linear_ce  # noqa: E402

OLD = common.original("research_fused_ce")
CAP = 30.0


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def main():
    torch.manual_seed(0)
    n, width, vocab = 4096, 256, 16384
    h = (torch.randn(n, width, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(vocab, width, device="cuda") * 0.5).requires_grad_()       # scores far beyond +-30: the cap bites
    b = (torch.randn(vocab, device="cuda") * 0.1).requires_grad_()
    t = torch.randint(0, vocab, (n,), device="cuda")

    def grads(loss):
        out = torch.autograd.grad(loss, [h, w, b])
        return [g.clone() for g in out]

    # 1. with the cap, against the written-out maths
    scores = F.linear(h, w.bfloat16(), b.bfloat16()).float()
    beyond = float((scores.abs() > CAP).float().mean())
    ref = F.cross_entropy(CAP * torch.tanh(scores / CAP), t)
    g_ref = grads(ref)
    out = fused_linear_ce(h, w, t, b, CAP)
    g_out = grads(out)
    plain = fused_linear_ce(h, w, t, b)
    print(f"1. {100 * beyond:.0f}% of the scores lie beyond +-{CAP:.0f}. Sliced loss with the cap {float(out):.5f}, written out {float(ref):.5f} "
          f"(without the cap {float(plain):.3f}); gradients (sliced against written out): hidden {rel(g_out[0], g_ref[0]):.1e}, "
          f"output matrix {rel(g_out[1], g_ref[1]):.1e}, bias {rel(g_out[2], g_ref[2]):.1e}")
    assert beyond > 0.03 and abs(float(out) - float(ref)) < 1e-4 and abs(float(plain) - float(ref)) > 1.0
    assert max(rel(a, r) for a, r in zip(g_out, g_ref)) < 1e-2   # (the sliced loss's own self-check allows the same:
    #                                                               its gradients go through 16-bit multiplies)

    # 2. without the cap: bit for bit the old sliced loss
    for cap in (None, 0, 0.0):
        new, old = fused_linear_ce(h, w, t, b, cap), OLD.fused_linear_ce(h, w, t, b)
        same = torch.equal(new, old) and all(torch.equal(x, y) for x, y in zip(grads(new), grads(old)))
        assert same, cap
    nobias = torch.equal(fused_linear_ce(h, w, t), OLD.fused_linear_ce(h, w, t))
    print(f"2. without a cap (None, 0): loss and all three gradients bit for bit the old sliced loss: True (and without a bias: {nobias})")
    assert nobias
    del h, w, b, scores

    # 3. the loop model with 16,384 word pieces
    cfg = common.plan("G", small=True)
    cfg.update(vocab=16384)
    model = common.build(cfg)
    assert model.out_cap == CAP and model.c.vocab > 8192
    model.compiled_features = torch.compile(model.features)
    with torch.no_grad():
        model.tokens.weight.mul_(60)        # (the output matrix is the word table) scores beyond the cap
    x = torch.randint(0, 16384, (8, cfg["ctx"] + 1), device="cuda")
    with torch.no_grad():
        model.before_step(x, 1, 0.8)
    loss, per = model.loss(x[:, :-1], x[:, 1:])
    assert per is None                      # the sliced path
    loss.backward()
    g_sliced = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    whole = model.head_loss(model.feats(x[:, :-1]), x[:, 1:]).mean()        # unsliced: head() with its cap, then the loss
    whole.backward()
    worst = max(rel(g_sliced[k], p.grad) for k, p in model.named_parameters() if p.grad is not None)
    with torch.no_grad():
        model.eval()
        held = float(model.loss(x[:, :-1], x[:, 1:])[0])                     # held-out scoring's call
        lp = model.token_logprobs(x[:, :-1], torch.ones_like(x[:, :-1], dtype=torch.bool))   # the facts quiz's route
        quiz = float(-lp.gather(1, x[:, 1:].reshape(-1, 1)).mean())
        capless = float(F.cross_entropy(model.out(model.features(x[:, :-1]).float()).flatten(0, 1), x[:, 1:].flatten()))
        model.train()
    print(f"3. loop model, 16,384 word pieces, out_cap 30: training loss (sliced) {float(loss):.5f}, unsliced head_loss {float(whole):.5f}; "
          f"{len(g_sliced)} gradients, largest relative gap {worst:.1e}; held-out scoring {held:.5f}, the facts quiz's route {quiz:.5f} "
          f"(with no cap the loss would be {capless:.3f})")
    assert len(g_sliced) == sum(1 for _ in model.parameters()) and abs(float(loss) - float(whole)) < 2e-4 and worst < 3e-2
    assert abs(held - quiz) < 2e-3 and abs(capless - held) > 0.05
    del model

    # 4. one chunk at the 500M's width
    n, width = 16384, 1280
    h = torch.randn(n, width, device="cuda").bfloat16().requires_grad_()
    w = (torch.randn(vocab, width, device="cuda") * 0.02).requires_grad_()
    b = torch.zeros(vocab, device="cuda", requires_grad=True)
    t = torch.randint(0, vocab, (n,), device="cuda")
    for label, fn in (("old sliced loss", lambda: OLD.fused_linear_ce(h, w, t, b)), ("new, no cap", lambda: fused_linear_ce(h, w, t, b)),
                      ("new, cap 30", lambda: fused_linear_ce(h, w, t, b, CAP))):
        for _ in range(2):
            torch.autograd.grad(fn(), [h, w, b])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(5):
            torch.autograd.grad(fn(), [h, w, b])
        torch.cuda.synchronize()
        print(f"4. {label:16s}: {(time.perf_counter() - t0) * 200:.1f} ms per chunk (forward + backward), peak memory above the start "
              f"{(torch.cuda.max_memory_allocated() - start) / 2**20:.0f} MB")
    print("score cap in the sliced loss OK")


if __name__ == "__main__":
    main()
