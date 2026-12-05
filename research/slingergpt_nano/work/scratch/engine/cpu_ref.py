"""Nano's reply engine vs the training code, both on the processor with the precise weights (4 Dec)."""
import sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "research" / "nano"), str(ROOT / "research"), str(ROOT / "research" / "nls"), str(ROOT / "research" / "nls" / "mech")]
import train_nano as tn
import base
from tokenizers import Tokenizer
from nano_engine import Nano
torch.set_num_threads(4)
path = ROOT / "models" / "candidates" / "slingergpt_nano_chat_v6.pt"
tok = Tokenizer.from_file(str(ROOT / "data" / "nano" / "tokenizer.json"))
ids = [0] + tok.encode((ROOT / "research" / "nano" / "PLAN.md").read_text(encoding="utf-8")).ids[:699]
saved = torch.load(path, map_location="cpu", weights_only=False)
cfg = saved["cfg"]
base.make.__defaults__ = ("cpu",)
torch.manual_seed(cfg.get("seed", 1))
m, _ = tn.build(cfg, 2048)
m.load_state_dict(saved["model"])
x = torch.tensor([ids])
with torch.no_grad():
    m.before_step(x[:, :8], 0, 1.0)
    m.eval()
    t0 = time.time()
    ref = torch.log_softmax(m.head(m.feats(x)).float()[0], -1)
print(f"training code: {time.time() - t0:.1f} s", flush=True)
del m
e = Nano(path, "cpu")
mine = torch.log_softmax(e.run(ids, 0, every=True), -1)
d = (mine - ref).abs()
print(f"{len(ids)} pieces: largest log-chance difference {d.max():.5f}, average {d.mean():.6f}; "
      f"top choice the same {100 * (mine.argmax(-1) == ref.argmax(-1)).float().mean():.1f}%; "
      f"after piece 512: largest {d[512:].max():.5f}", flush=True)
y = torch.tensor(ids[1:])
ce = lambda lp: -lp[:-1].gather(1, y[:, None]).mean().item()
print(f"loss on the text: training code {ce(ref):.3f}, engine {ce(mine):.3f}")
