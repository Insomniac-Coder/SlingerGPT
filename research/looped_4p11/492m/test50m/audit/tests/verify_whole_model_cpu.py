"""CPU (verifier, 25 Nov): the whole model, new code against ALL the old code (audit/original: arch, grouped_mm,
base, loopslot and loopslot5 together), on small models with the options of runs A, B, C, D and G. The fixes' own
tests swap in one old file at a time; this one asks whether everything together is still the same maths.

  1. training pass, all 4 loops on, the same weights and text: the same loss and the same gradient for every
     parameter (32-bit on the CPU, so only the order of additions differs)
  2. scoring pass (uncompiled, as the harness scores): the same hidden states
  3. the document mask (new, no old code to compare with): a document inside a window of several documents gets
     the hidden states it gets when it is the whole window (local layers, sink and global layers alike)

Layouts covered: all layers global (A, B, G), local + global layers without a sink (C), with a sink (D); dense
feed-forward (A) and experts (the others); exact copies (G). Local layers look back 16 pieces here, so that the
64-piece test window is longer than the look-back.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.original("research_arch", grouped_mm="research_grouped_mm")
common.original("research_nls_mech_base", arch="research_arch")
common.original("research_nls_mech_loopslot", base="research_nls_mech_base")
OLD = common.original("research_nls_mech_loopslot5", base="research_nls_mech_base", loopslot="research_nls_mech_loopslot")


def plan(name):
    cfg = common.plan(name, small=True)
    if "local_window" in cfg:
        cfg.update(local_window=16, global_layers=[2, 6, 9])
    return cfg


def main():
    torch.set_num_threads(4)
    for name in ("A", "B", "C", "D", "G"):
        cfg = plan(name)
        new, old = common.build(cfg, device="cpu"), common.build(cfg, model=OLD.Model, device="cpu")
        assert type(old).__mro__[1].__module__ == "research_nls_mech_loopslot" and type(old.blocks[0]).__module__ == "research_arch"
        torch.manual_seed(0)
        x = torch.randint(1, 4096, (4, cfg["ctx"] + 1))
        with torch.no_grad():
            for p in new.parameters():          # every weight away from its start (gates and sinks off 1 and 0 too)
                p.add_(torch.randn_like(p) * 0.02 * float(p.std() if p.numel() > 1 and p.std() > 0 else 1.0))
            new.before_step(x, 1, 0.95)
            old.before_step(x, 1, 0.95)
            old.load_state_dict(new.state_dict())
        assert new.loops_on == old.loops_on == 4
        out = []
        for m in (new, old):
            m.zero_grad(set_to_none=True)
            loss, _ = m.loss(x[:, :-1], x[:, 1:])
            loss.backward()
            out.append((float(loss), {n: p.grad for n, p in m.named_parameters()}))
        assert out[0][1].keys() == out[1][1].keys() and all(g is not None for g in out[0][1].values())
        worst = max(float((out[0][1][n] - out[1][1][n]).abs().max() / out[1][1][n].abs().max().clamp_min(1e-30)) for n in out[0][1])
        new.eval(), old.eval()
        with torch.no_grad():
            old.load_state_dict(new.state_dict())      # (the two scoring roundings differ in exact-copy marks: [22]/[41])
            ha, hb = new.features(x[:, :-1]).float(), old.features(x[:, :-1]).float()
        score = float((ha - hb).abs().max() / hb.abs().max())
        print(f"run {name} (small), new code against all the old code: training loss {out[0][0]:.6f} / {out[1][0]:.6f}, "
              f"{len(out[0][1])} gradients, largest gap / largest value {worst:.1e}; scoring hidden states {score:.1e}", flush=True)
        assert abs(out[0][0] - out[1][0]) < 2e-5 and worst < 2e-3 and score < 2e-2   # (hidden states are kept in 16-bit)
    # 3. the document mask
    for name in ("B", "D"):
        cfg = plan(name)
        m = common.build(cfg, device="cpu").eval()
        torch.manual_seed(1)
        x = torch.randint(1, 4096, (2, 64))
        x[:, 19], x[:, 49] = 0, 0                       # documents: pieces 0-19, 20-49, 50-63 (0 closes a document)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.02 * float(p.std() if p.numel() > 1 and p.std() > 0 else 1.0))
            m.eval()
            m.doc_end = 0
            whole = m.features(x).float()
            alone = m.features(x[:, 20:50]).float()
            m.doc_end = None
            unmasked = m.features(x).float()
        gap = float((whole[:, 20:50] - alone).abs().max() / alone.abs().max())
        other = float((unmasked[:, 20:50] - alone).abs().max() / alone.abs().max())
        print(f"document mask, run {name} (small): the second document inside a window of three against the same document alone: "
              f"{gap:.1e} (without the mask: {other:.1e})")
        assert gap < 2e-2 and other > 10 * gap
    print("whole model OK")


if __name__ == "__main__":
    main()
