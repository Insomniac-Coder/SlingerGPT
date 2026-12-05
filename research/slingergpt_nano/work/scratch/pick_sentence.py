"""(5 Dec, owner: "run the sentence pick check") fact_test.py's pick, two ways, on the same 117 facts and four answers:
  bare      the reply is only the answer: " Paris."                      (fact_test's pick)
  sentence  the reply is the full sentence: " The capital of France is Paris."
Right if the true answer is the likeliest of the four. Only the answer's own letters are scored (the sentence start
is the same for all four), mean log-probability per letter, as fact_test.

    work/envs/torch214/Scripts/python.exe -P work/scratch/pick_sentence.py MODEL.pt [MODEL2.pt ...]"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research" / "nano"), str(ROOT / "research")]
import fact_test as ft  # noqa: E402


def run(path):
    r = ft.ev.Runner(path)
    tok = r.tok

    def per_letter(prefix, answer):   # as fact_test.run
        a = tok.encode(answer).ids
        x = torch.tensor([prefix + a], device="cuda")
        lp = torch.log_softmax(r.logits(x[:, :-1]).float(), -1)[0]
        return sum(lp[len(prefix) - 1 + i, t].item() for i, t in enumerate(a)) / len(answer)

    rows = []
    with torch.no_grad():
        for i, ((sentence, true, wrong, _), q) in enumerate(zip(ft.QUIZ, ft.QUESTIONS)):
            options = [true] + wrong
            bare = [per_letter(r.prompt(q), " " + o + ".") for o in options]
            start = r.prompt(q) + tok.encode(" " + sentence).ids
            sent = [per_letter(start, " " + o + ".") for o in options]
            rows.append({"i": i, "sentence": f"{sentence} ___", "options": options,
                         "bare": bare.index(max(bare)) == 0, "bare_choice": options[bare.index(max(bare))],
                         "sent": sent.index(max(sent)) == 0, "sent_choice": options[sent.index(max(sent))]})
    r.close()
    return rows


if __name__ == "__main__":
    ft.ex.wait_cool()
    out = ROOT / "research" / "nano" / "eval" / "pick_sentence.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for m in sys.argv[1:]:
        rows = run(m)
        results[Path(m).name] = rows
        print(f"{Path(m).name}: bare pick {sum(r['bare'] for r in rows)}/117, "
              f"sentence pick {sum(r['sent'] for r in rows)}/117", flush=True)
        out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
