"""(5 Dec, owner: "test both") nano on the processor, 32-bit vs 8-bit maths (nano_engine maths8), the same file:
  held-out text  8 sources x 500 pieces scored one new piece at a time (the way replies are written): error per piece,
                 how often the top choice agrees, the average gap between the two (KL)
  34 questions   eval_nano's, greedy replies up to 120 pieces, word for word the same?
  117 facts      fact_test's questions, greedy reply up to 48 pieces, right if the answer is in it (fact_test's "say")
Writes work/scratch/q8/quality8.json.

    CUDA_VISIBLE_DEVICES=-1 /c/Python314/python.exe -P work/scratch/q8/quality8.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "research" / "nano"), str(ROOT / "research")]
import eval_nano as ev  # noqa: E402
import fact_test as ft  # noqa: E402
from nano_engine import Nano  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

P = ROOT / "models" / "slingergpt_nano_chat_NVFP4.pt"
tok = Tokenizer.from_file(str(ROOT / "data" / "nano" / "tokenizer.json"))
prompt = lambda q: [0] + tok.encode(f"System: {ev.SYSTEM_LINE}\nUser: {q}\nAssistant:").ids
stop = lambda o: "\nUser:" in tok.decode(o[-8:])
SOURCES = ["fineweb", "finewiki", "cosmopedia", "smoltalk", "ultrachat", "soda", "stack_python", "finemath4"]
rng = np.random.default_rng(7)
texts = {}
for s in SOURCES:
    d = np.memmap(ROOT / "data" / "nano" / s / "val.bin", dtype=np.uint16, mode="r")
    at = int(rng.integers(0, len(d) - 700))
    texts[s] = [0] + d[at:at + 600].astype(np.int64).tolist()


def run(maths8):
    m = Nano(P, "cpu", maths8=maths8)
    out, t0 = {"held": {}}, time.time()
    for s, ids in texts.items():
        m.seen = []
        m.scores(ids[:100])
        lp = torch.stack([torch.log_softmax(m.scores(ids[:n]).float(), -1) for n in range(101, len(ids))])
        out["held"][s] = lp
    out["questions"] = []
    for _, q in ev.QUESTIONS:
        m.seen = []
        out["questions"].append(tok.decode(m.reply(prompt(q), 120, stop=stop)).split("\nUser:")[0].strip())
    out["facts"] = []
    for i, ((_, true, _, _), q) in enumerate(zip(ft.QUIZ, ft.QUESTIONS)):
        m.seen = []
        r = tok.decode(m.reply(prompt(q), 48, stop=stop)).split("\nUser:")[0].strip()
        keys = [true.lower()] + ft.SAY.get(i, []) + ([true.split()[-1].lower()] if i in ft.PEOPLE else [])
        out["facts"].append({"q": q, "true": true, "reply": r, "right": any(k in r[:150].lower() for k in keys)})
    print(f"{'8-bit' if maths8 else '32-bit'} done in {time.time() - t0:.0f} s", flush=True)
    return out


a, b = run(False), run(True)
rep = {"held": {}}
for s in SOURCES:
    x, y = a["held"][s], b["held"][s]
    nxt = torch.tensor(texts[s][101:])
    rep["held"][s] = {"error 32": F.nll_loss(x, nxt).item(), "error 8": F.nll_loss(y, nxt).item(),
                      "top same": (x.argmax(-1) == y.argmax(-1)).float().mean().item(),
                      "kl": (x.exp() * (x - y)).sum(-1).mean().item()}
    print(f"{s:13} error per piece 32-bit {rep['held'][s]['error 32']:.4f}, 8-bit {rep['held'][s]['error 8']:.4f}; "
          f"top choice the same {100 * rep['held'][s]['top same']:.1f}%; KL {rep['held'][s]['kl']:.5f}", flush=True)
e32 = np.mean([v["error 32"] for v in rep["held"].values()])
e8 = np.mean([v["error 8"] for v in rep["held"].values()])
same = np.mean([v["top same"] for v in rep["held"].values()])
print(f"all 8 sources: error per piece 32-bit {e32:.4f}, 8-bit {e8:.4f} ({100 * (e8 / e32 - 1):+.2f}%); top choice the same {100 * same:.1f}%")
qs = sum(x == y for x, y in zip(a["questions"], b["questions"]))
print(f"34 questions, greedy replies word for word the same: {qs} of 34")
f32, f8 = sum(f["right"] for f in a["facts"]), sum(f["right"] for f in b["facts"])
print(f"117 facts, right in the reply: 32-bit {f32}, 8-bit {f8}; replies word for word the same "
      f"{sum(x['reply'] == y['reply'] for x, y in zip(a['facts'], b['facts']))} of 117")
rep.update({"questions": [{"q": q, "32": x, "8": y} for (_, q), x, y in zip(ev.QUESTIONS, a["questions"], b["questions"])],
            "facts": [{"q": x["q"], "true": x["true"], "32": x["reply"], "right 32": x["right"], "8": y["reply"], "right 8": y["right"]}
                      for x, y in zip(a["facts"], b["facts"])]})
(Path(__file__).parent / "quality8.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
