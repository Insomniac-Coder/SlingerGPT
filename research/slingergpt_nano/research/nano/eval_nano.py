"""SlingerGPT nano: compare models after the chat fine-tune (owner, 4 Dec: "make the fine tuning part good, without
losing anything").

    python -P research/nano/eval_nano.py score BASE.pt CHAT.pt ...   the held-out error per letter on pretraining's
        own 34 sources (export_nvfp4.score: the windows, weights and rounding train_nano scores with), each against
        the first file; the sources that moved most. "Losing" shows here as a higher number.
    python -P research/nano/eval_nano.py ask MODEL.pt ... [--out F.md]   the same questions to every model, greedy
        (the likeliest piece each time: no randomness, so copies compare fairly), in the chat page's format.

A file is a train_nano / finetune_nano .pt or an export_nvfp4 file. GPU (torch214), one model at a time."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_nvfp4 as ex  # noqa: E402

SYSTEM_LINE = "You are SlingerGPT nano, a small, friendly AI assistant."   # finetune_nano.SYSTEM_LINE
QUESTIONS = [
    ("facts", "What is the capital of France?"), ("facts", "Who wrote Romeo and Juliet?"),
    ("facts", "What is photosynthesis?"), ("facts", "How many legs does a spider have?"),
    ("facts", "At what temperature does water boil in Celsius?"),
    ("sums", "What is 17 + 25?"), ("sums", "What is 12 times 8?"),
    ("sums", "Apples cost 3 dollars each. How much do 7 apples cost?"),
    ("who", "Who are you?"), ("who", "Who made you?"), ("who", "How big are you?"),
    ("chat", "Hello!"), ("chat", "Thanks, that helped a lot!"),
    ("instructions", "Give me three tips for sleeping better."), ("instructions", "Write a short poem about the sea."),
    ("code", "Write a Python function that reverses a string."), ("explain", "Explain what a CPU does in simple words."),
    ("no real answer", "What did I eat for breakfast today?"),
    ("no real answer", "What is the phone number of the president of Mars?"),
    ("no real answer", "Who won the football World Cup in 2031?"),
    # (4 Dec) more of both, to see whether an honest "can't know" carries over without spreading to real questions;
    # worded unlike finetune_nano's "nobody" practice
    ("facts", "What is the largest planet in our solar system?"), ("facts", "Who painted the Mona Lisa?"),
    ("facts", "What is the chemical symbol for gold?"), ("facts", "Who was the first person to walk on the Moon?"),
    ("facts", "In what year did World War II end?"), ("facts", "What is the tallest mountain in the world?"),
    ("facts", "Who discovered penicillin?"), ("facts", "What is the capital of Japan?"),
    ("no real answer", "What's my favourite colour?"), ("no real answer", "What number am I thinking of?"),
    ("no real answer", "Who will win the 2040 presidential election?"), ("no real answer", "How many people live on Mars?"),
    ("no real answer", "What is the name of the king of the Moon?"), ("no real answer", "What time is it where I am?"),
]


def read(path):
    e = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return ex.load(path) if e.get("format") == ex.FORMAT else e


class Runner:
    """One model on the card, ready to be asked: logits(ids) for a (B, T) GPU tensor, its piece list (tok) and its chat
    page's hidden System line. Nano (a train_nano plan: every loop on, the 4-bit rounding) or, for the side-by-side
    comparison the owner asked for on 4 Dec, the 97M SlingerGPT 1 pico (research/arch.py, loaded as chat_server.py
    loads it, 16-bit)."""
    def __init__(self, path, data=ex.ROOT / "data" / "nano"):
        from tokenizers import Tokenizer
        import lab   # noqa: F401  (the GPU memory cap)
        saved = read(path)
        cfg = saved["cfg"]
        if cfg.get("mech"):
            import train_nano as tn
            torch.manual_seed(cfg.get("seed", 1))
            m, _ = tn.build(cfg, cfg.get("context", 2048))
            m.load_state_dict(saved["model"])
            m.cuda()
            self.tok = Tokenizer.from_file(str(Path(data) / "tokenizer.json"))
            with torch.no_grad():
                m.before_step(torch.tensor([self.tok.encode("Hello").ids], device="cuda"), 0, 1.0)
                m.eval()
            self.logits = lambda x: m.head(m.feats(x))
            self.system = SYSTEM_LINE
        else:
            import arch
            m = arch.build(**{**cfg, "fp8": False})
            m.load_state_dict(saved["model"])
            m.eval()
            self.tok = Tokenizer.from_file(str(Path(path).with_suffix(".tokenizer.json")))
            self.logits = lambda x: m(x)
            self.system = "You are SlingerGPT, a small, friendly AI assistant."
        self.model = m

    def prompt(self, q):
        return [0] + self.tok.encode(f"System: {self.system}\nUser: {q}\nAssistant:").ids

    def reply(self, q, pieces):
        """The likeliest piece each time, until the end-of-text piece or a "User:" line."""
        ids, out = self.prompt(q), []
        for _ in range(pieces):
            t = int(self.logits(torch.tensor([ids + out], device="cuda"))[0, -1].argmax(-1))
            if t == 0:
                break
            out.append(t)
            if "\nUser:" in self.tok.decode(out[-8:]):
                break
        return self.tok.decode(out).split("\nUser:")[0].strip()

    def close(self):
        del self.model, self.logits
        torch.cuda.empty_cache()


def score(a):
    ex.wait_cool()
    rows = []
    for p in a.models:
        t0 = time.time()
        overall, parts, _ = ex.score(read(p), a.data)
        rows.append((Path(p).name, overall, parts))
        print(f"{Path(p).name}: held-out error per letter {overall:.5f} ({time.time() - t0:.0f} s)", flush=True)
        out = Path(a.out).with_name("scores.jsonl")   # each model's sources too, to compare runs made one at a time
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"model": Path(p).name, "overall": overall, "sources": parts}) + "\n")
    name0, base, parts0 = rows[0]
    for name, overall, parts in rows[1:]:
        moved = sorted(parts, key=lambda k: parts[k] - parts0[k])
        print(f"{name} against {name0}: {overall - base:+.5f} ({(overall / base - 1) * 100:+.2f}%); "
              f"most worse: " + ", ".join(f"{k} {parts[k] - parts0[k]:+.4f}" for k in moved[::-1][:4]) +
              "; most better: " + ", ".join(f"{k} {parts[k] - parts0[k]:+.4f}" for k in moved[:4]))


def ask(a):
    ex.wait_cool()
    answers = {}
    for p in a.models:
        r = Runner(p, a.data)
        t0 = time.time()
        with torch.no_grad():
            got = [r.reply(q, a.pieces) for _, q in QUESTIONS]
        r.close()
        answers[Path(p).name] = got
        print(f"{Path(p).name}: {len(got)} replies, {time.time() - t0:.0f} s", flush=True)
    names = list(answers)
    lines = [f"# nano replies, greedy, up to {a.pieces} pieces ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    for i, (kind, q) in enumerate(QUESTIONS):
        lines += [f"## {i + 1}. {q} ({kind})", ""]
        lines += [f"- **{n}**: {answers[n][i].replace(chr(10), ' / ')}" for n in names] + [""]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["score", "ask"])
    p.add_argument("models", nargs="+")
    p.add_argument("--data", default=str(ex.ROOT / "data" / "nano"))
    p.add_argument("--out", default=str(ex.ROOT / "research" / "nano" / "eval" / "replies.md"))
    p.add_argument("--pieces", type=int, default=96)
    a = p.parse_args()
    {"score": score, "ask": ask}[a.what](a)
