"""SlingerGPT nano -> the small file to use (owner, 3 Dec: "NVFP4 for the 200MB one and FP32 for the other").

The 20 middle layers' 80 matrices go in NVFP4 exactly as the model runs them (research/nvfp4_train.quant, round to
nearest: a 4-bit code per number, an e4m3 multiplier per 16 along a row, one fp32 multiplier per matrix). Everything
else (pieces table, first and last layers, Engram) goes in bf16; vectors and the few-number loop tables stay fp32.
Dropped: the helper buffers (fix_*, remade by every rounding) and the shared loop parts (loop_m, untrained zeros).

    python -P research/nano/export_nvfp4.py export SRC.pt OUT.pt                  (GPU: the converter is Triton)
    python -P research/nano/export_nvfp4.py check SRC.pt OUT.pt [--data data/nano] (GPU: both files' held-out error)

load(OUT.pt) gives back SRC.pt's layout ({"cfg", "plan", "model", ...}): each middle matrix de-converted (the weight
the model runs), loop_m and fix_* zero. Loading it and rounding again (model.eval()) gives the same 4-bit matrices:
`check` compares them number for number. The scales are stored row by row (R, C/16), not in cuBLAS's tiled order."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"
sys.path[:0] = [str(RESEARCH), str(RESEARCH / "nls"), str(RESEARCH / "nls" / "mech"), str(RESEARCH / "nano")]
FORMAT = "SlingerGPT nano NVFP4 v1"
LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
DROPPED = ("loop_m.", "fix_")   # saved as zeros of their shape


def unswizzle(s, R, C):
    """nvfp4_train.quant's scales (cuBLAS's 32x4x4 tiles, padded) -> (R, C/16) e4m3 bits, row by row."""
    r = torch.arange(R, device=s.device)[:, None]
    c = torch.arange(C // 16, device=s.device)[None, :]
    ri = r % 128
    return s[((r // 128) * (-(-(C // 16) // 4)) + c // 4) * 512 + (ri % 32) * 16 + (ri // 32) * 4 + c % 4]


def deq(q, s, g):
    """(R, C/2) packed codes (low 4 bits = even column), (R, C/16) e4m3 bits, fp32 -> (R, C) fp32, multiplied in the
    converter's order (code x (block x matrix)) so the numbers are the ones the model ran."""
    lut = LUT.to(q.device)
    v = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).flatten(1)
    return v * (s.view(torch.float8_e4m3fn).float() * g.float()).repeat_interleave(16, 1)


def export(a):
    import nvfp4_train as N
    saved = torch.load(a.src, map_location="cpu", weights_only=False)
    sd, cfg = saved["model"], saved["cfg"]
    assert cfg.get("args", {}).get("nvfp4"), "not an NVFP4 model"
    fp4, keep, zeros = {}, {}, {}
    tied = "tokens.weight" in sd and "out.weight" in sd and torch.equal(sd["tokens.weight"], sd["out.weight"])
    worst = 0.0
    for k, v in sd.items():
        if k.startswith("loop_d."):   # loop_d.{group}_{kind}_{loop}: the weight run = NVFP4 of loop_m + loop_d
            name = k[len("loop_d."):]
            T = (sd[f"loop_m.{name.rsplit('_', 1)[0]}"] + v).float().cuda()
            D = torch.empty_like(T)
            q, s, g = N.quant(T, deq=D)
            s = unswizzle(s, *T.shape)
            assert torch.equal(deq(q, s, g), D), f"{name}: the stored form does not give back the converter's numbers"
            worst = max(worst, ((D - T).norm() / T.norm()).item())
            fp4[name] = {"q": q.cpu(), "s": s.cpu(), "g": g.cpu()}
        elif k.startswith(DROPPED):
            zeros[k] = tuple(v.shape)
        elif tied and k == "out.weight":
            continue
        elif not v.is_floating_point():
            keep[k] = v
        elif v.dim() >= 2 and v.numel() >= 65536:
            keep[k] = v.to(torch.bfloat16)
        else:
            keep[k] = v.float()
    meta = {k: v for k, v in saved.items() if k not in ("model", "optimizers", "cfg", "plan", "name")}
    out = {"format": FORMAT, "name": saved.get("name"), "cfg": cfg, "plan": saved.get("plan"), "meta": meta,
           "order": list(sd), "tied": tied, "zeros": zeros, "nvfp4": fp4, "tensors": keep, "source": Path(a.src).name}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(a.out) + ".tmp")
    Path(str(a.out) + ".tmp").replace(a.out)
    tok = Path(a.src).with_suffix(".tokenizer.json")
    if tok.exists():
        Path(a.out).with_suffix(".tokenizer.json").write_bytes(tok.read_bytes())
    n4 = sum(f["q"].numel() * 2 for f in fp4.values())
    print(f"{Path(a.out).name}: {Path(a.out).stat().st_size / 1e6:.1f} MB (from {Path(a.src).stat().st_size / 1e6:.1f} MB); "
          f"{len(fp4)} matrices, {n4:,} numbers in NVFP4 (largest rounding change {worst:.3f} of a matrix's size); "
          f"{sum(v.numel() for v in keep.values()):,} numbers kept; out.weight {'= the pieces table' if tied else 'its own'}")


def load(path, device="cpu"):
    """The exported file back in the source file's layout (see the top)."""
    e = torch.load(path, map_location=device, weights_only=False)
    assert e.get("format") == FORMAT, f"{path}: not a {FORMAT} file"
    sd = {}
    for k in e["order"]:
        if k in e["tensors"]:
            v = e["tensors"][k]
            sd[k] = v.float() if v.is_floating_point() else v
        elif k in e["zeros"]:
            sd[k] = torch.zeros(e["zeros"][k], device=device)
        elif k.startswith("loop_d."):
            f = e["nvfp4"][k[len("loop_d."):]]
            sd[k] = deq(f["q"], f["s"], f["g"])
    if e["tied"]:
        sd["out.weight"] = sd["tokens.weight"]
    sd = {k: sd[k] for k in e["order"]}
    return {"name": e["name"], "cfg": e["cfg"], "plan": e["plan"], **e["meta"], "model": sd}


def score(saved, data=ROOT / "data" / "nano"):
    """One model on the card: the held-out error per letter as train_nano scores it (the same sources, windows and
    weights), each source's error per letter, and the middle matrices after rounding (w16)."""
    import numpy as np
    import lab   # noqa: F401  (the GPU memory cap)
    import train_nano as tn
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    cfg, plan = saved["cfg"], saved.get("plan") or {}
    ctx = cfg.get("context", 2048)
    main, anneal = manifest["main"], manifest["anneal"]
    share = plan.get("anneal_share", manifest.get("anneal share", 0.1))
    per = {k: manifest["sources"][k]["val"]["letters per piece"] for k in sorted(set(main) | set(anneal))
           if main.get(k, 0) > 0 or anneal.get(k, 0) > 0}
    weight = {k: (1 - share) * main.get(k, 0) / sum(main.values()) + share * anneal.get(k, 0) / sum(anneal.values())
              for k in per}
    held = tn.Mix(data, "val", list(per), ctx, seed=7)
    val = {k: torch.from_numpy(np.stack([held.window(k) for _ in range(8)]).astype(np.int64)).cuda() for k in per}
    torch.manual_seed(cfg.get("seed", 1))
    model, _ = tn.build(cfg, ctx)
    model.load_state_dict(saved["model"])
    model.cuda()
    with torch.no_grad():
        model.before_step(next(iter(val.values()))[:2, :-1], 0, 1.0)   # every loop on, the 4-bit rounding
        model.eval()                                                      # (and again, as scoring does)
        loss = {k: model.loss(r[:, :-1], r[:, 1:])[0].item() for k, r in val.items()}
    w16 = {k: getattr(model, f"w16_{k}").detach().cpu().clone() for k in model.loop_m}
    del model
    torch.cuda.empty_cache()
    overall = sum(weight[k] * loss[k] for k in per) / sum(weight[k] * per[k] for k in per)
    return overall, {k: loss[k] / per[k] for k in per}, w16


def wait_cool():
    import train_nano as tn
    while tn.LAPTOP and (tn.gpu_temp() >= tn.COOL or not tn.on_mains()):
        time.sleep(10)


def check(a):
    """Both files on the card, one after the other: the held-out error (score) and the middle matrices after
    rounding compared number for number."""
    wait_cool()
    t0 = time.time()
    full, _, w_full = score(torch.load(a.src, map_location="cpu", weights_only=False), a.data)
    small, _, w_small = score(load(a.out), a.data)
    same = sum(int(torch.equal(w_full[k], w_small[k])) for k in w_full)
    off = sum(int((w_full[k] != w_small[k]).sum()) for k in w_full)
    total = sum(v.numel() for v in w_full.values())
    print(f"held-out error per letter: {Path(a.src).name} {full:.5f}, {Path(a.out).name} {small:.5f} "
          f"(difference {small - full:+.5f}); middle matrices after rounding: {same} of {len(w_full)} identical, "
          f"{off:,} of {total:,} numbers differ; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["export", "check"])
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--data", default=str(ROOT / "data" / "nano"))
    a = p.parse_args()
    {"export": export, "check": check}[a.what](a)
