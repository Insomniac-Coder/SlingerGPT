"""GPU: one whole training update of a full-size 50M test model exactly as research/nls/nls_lab.py runs it (rounding,
compiled forward and backward in chunks, clipping, FastMuon + AdamW), all 4 loops on.

    python -P test_update_gpu.py B 2        run B's model, 2 chunks per update

  1. after warm-up, no step of the update makes the processor wait for the GPU
  2. peak memory stays under the cap; time per update
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets the GPU memory cap)


def main(name, chunks):
    cfg = common.plan(name)
    model = common.build(cfg)
    opts = common.optimizers(model, cfg)
    model.compiled_features = torch.compile(model.features)
    x = torch.randint(0, 4096, (32, cfg["ctx"] + 1), device="cuda")

    def update(step):
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * model.group_lr_factor(g, 0.5)
        with torch.no_grad():
            model.before_step(x[:, :-1], step, 0.8)
        for xs in x.chunk(chunks):
            loss, _ = model.loss(xs[:, :-1], xs[:, 1:])
            (loss / chunks).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        return loss.detach()

    for step in range(1, 5):
        update(step)
    loss = common.no_waits(lambda: update(5))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(6, 14):
        loss = update(step)
    torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / 8
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    cap = torch.cuda.get_per_process_memory_fraction() * torch.cuda.mem_get_info()[1] / 2 ** 30
    print(f"run {name}, {chunks} chunks: no step of the update waits for the processor; {per:.3f} s per update, peak {peak:.1f} GB "
          f"(cap {cap:.1f} GB), loss {float(loss):.3f}")
    assert torch.isfinite(loss) and peak < 10.0
    print("whole update OK")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
