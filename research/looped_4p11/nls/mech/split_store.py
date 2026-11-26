"""Way 2 storage for the 4+11 looped slot (23 Nov, owner-approved).

Way 1 keeps each shared weight's 5 choices as one 16-bit number, n = s + 4 (c1 + 11 (c2 + 11 (c3 + 11 c4))), so any loop
has to read all 16 bits. Way 2 keeps the same 5 choices in three bit planes:
    S   2 bits   the shared (base) choice s, 0-3
    P12 7 bits   loop 1 + 11 x loop 2, 0-120
    P34 7 bits   loop 3 + 11 x loop 4, 0-120
Still 16 bits per weight, but loops 1-2 need only S + P12 and loops 3-4 only S + P34: 9 bits per use instead of 16.
Side tables per matrix: the allowed values (4 loops x 4 shared choices x 11, in row sizes) and each row's size.

    python -P research/nls/mech/split_store.py models/deep26_T411_wdens_s1.pt     save, load back, check exactness
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import base  # noqa: E402
import loopslot5  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- bit planes
def pack_bits(v, bits):
    """Little-endian bit stream of `bits`-wide unsigned values (each fits in 2 bytes), plus 1 byte of padding."""
    v = np.asarray(v, np.uint32).ravel()
    pos = np.arange(v.size, dtype=np.int64) * bits
    word = v << (pos & 7).astype(np.uint32)
    out = np.zeros((v.size * bits + 7) // 8 + 2, np.uint8)
    np.bitwise_or.at(out, pos >> 3, (word & 0xFF).astype(np.uint8))
    np.bitwise_or.at(out, (pos >> 3) + 1, ((word >> 8) & 0xFF).astype(np.uint8))
    return out


def unpack_bits(buf, bits, n):
    pos = np.arange(n, dtype=np.int64) * bits
    b = pos >> 3
    word = buf[b].astype(np.uint32) | (buf[b + 1].astype(np.uint32) << 8)
    return (word >> (pos & 7).astype(np.uint32)) & ((1 << bits) - 1)


# ---------------------------------------------------------------- the trained model's choices
def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    kw = dict(context=256, modern=False, engram=(), vocab=4096, qknorm=True, rope=True, swiglu=True,
              **{k: cfg[k] for k in ("layers", "width", "heads", "ffn") if k in cfg})
    args = {k: v for k, v in cfg["args"].items() if k != "fast_muon"}
    m = base.make(loopslot5.Model, "1m", device="cpu", **kw, **args)
    m.load_state_dict(ck["model"])
    return m.eval()   # eval: every loop uses exactly its stored (rounded) weights


def table_of(model, key):
    """(P, S, K) allowed values in row sizes for one stored matrix."""
    if model.wdensity:
        return getattr(model, f"wlev_{key}").clone()
    alpha = getattr(model, f"alpha_{key}")
    sv = (torch.arange(model.lb) - (model.lb - 1) / 2) * loopslot5.SHARED_STEP[model.lb]
    pv = torch.arange(model.lm) - (model.lm - 1) / 2
    return sv.view(1, -1, 1) + pv.view(1, 1, -1) * alpha.view(-1, 1, 1)


@torch.no_grad()
def choices(model, key):
    """Shared choice s (R, C), loop codes (4, R, C), table (4, 4, 11), row sizes (R,) and the stored weights (4, R, C)."""
    m = model.loop_m[key]
    T = torch.stack([m + model.loop_d[f"{key}_{p}"] for p in range(model.passes)])
    rms = T.mean(0).pow(2).mean(1).sqrt().clamp_min(1e-12)
    L = table_of(model, key)
    x = (T / rms.view(1, -1, 1)).contiguous()
    s, code, _ = loopslot5.FastWSnap.assign(x, L.unsqueeze(0).contiguous(), torch.zeros(x.shape[1], dtype=torch.long))
    stored = torch.stack([model.weight(*key.split("_", 1), p).detach() for p in range(model.passes)])
    return s, code, L, rms, stored


def decode(L, rms, s, code):
    P = L.shape[0]
    idx = (torch.arange(P).view(P, 1, 1) * L.shape[1] + s) * L.shape[2] + code
    return L.flatten()[idx] * rms.view(1, -1, 1)


# ---------------------------------------------------------------- save / load
def save_split(model, path):
    planes, way1_bytes, n_weights = {}, 0, 0
    for key in model.loop_m:
        s, code, L, rms, stored = choices(model, key)
        assert float((decode(L, rms, s, code) - stored).abs().max()) < 1e-6, key   # the choices reproduce the model
        s_np, c = s.numpy().ravel(), code.numpy().reshape(4, -1)
        planes[f"{key}.S"] = pack_bits(s_np, 2)
        planes[f"{key}.P12"] = pack_bits(c[0] + 11 * c[1], 7)
        planes[f"{key}.P34"] = pack_bits(c[2] + 11 * c[3], 7)
        planes[f"{key}.table"] = L.numpy().astype(np.float32)
        planes[f"{key}.rms"] = rms.numpy().astype(np.float32)
        planes[f"{key}.shape"] = np.array(s.shape, np.int64)
        way1_bytes += s_np.size * 2
        n_weights += s_np.size
    np.savez(path, **planes)
    return n_weights, way1_bytes


def load_split(path):
    z = np.load(path)
    out = {}
    for key in sorted({k.rsplit(".", 1)[0] for k in z.files}):
        R, C = z[f"{key}.shape"]
        n = int(R * C)
        s = unpack_bits(z[f"{key}.S"], 2, n).reshape(R, C).astype(np.int64)
        p12 = unpack_bits(z[f"{key}.P12"], 7, n).reshape(R, C).astype(np.int64)
        p34 = unpack_bits(z[f"{key}.P34"], 7, n).reshape(R, C).astype(np.int64)
        code = np.stack([p12 % 11, p12 // 11, p34 % 11, p34 // 11])
        out[key] = decode(torch.from_numpy(z[f"{key}.table"]), torch.from_numpy(z[f"{key}.rms"]), torch.from_numpy(s), torch.from_numpy(code))
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    src = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "models" / "deep26_T411_wdens_s1.pt")
    model = load_model(src)
    dst = src.with_suffix(".way2.npz")
    n, way1 = save_split(model, dst)
    back = load_split(dst)
    worst = 0.0
    for key in model.loop_m:
        stored = torch.stack([model.weight(*key.split("_", 1), p).detach() for p in range(model.passes)])
        worst = max(worst, float((back[key] - stored).abs().max()))
    z = np.load(dst)
    plane = sum(z[k].nbytes for k in z.files if k.endswith((".S", ".P12", ".P34")))
    side = sum(z[k].nbytes for k in z.files if k.endswith((".table", ".rms")))
    print(f"{src.name}: {n:,} shared weights in {len(back)} matrices")
    print(f"  way 2 planes {plane:,} bytes = {plane * 8 / n:.3f} bits per weight (way 1: {way1:,} bytes = 16 bits); side tables {side:,} bytes")
    print(f"  per use: loops 1-2 read S + P12, loops 3-4 read S + P34 = 9 bits per weight (way 1: 16)")
    print(f"  loaded back vs the trained model's stored weights: largest difference {worst:.1e}")
    assert worst < 1e-6
    print("way 2 storage OK")
