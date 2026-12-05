"""(5 Dec, owner: "this check was supposed to check the responses the model gives for the one word test") The 117
fact_test questions asked for one word ("Answer in one word: What is the capital of France?"): the model writes its
own reply (greedy, up to 48 pieces, as fact_test's say) and the one-word pick is scored after that same question.
  reply right  the true answer is in the reply (fact_test's rule: alternatives, surname for people)
  one word     the reply is at most 3 words ("Paris.", "New Delhi.")
  pick         the bare " Paris." is the likeliest of the four bare answers after the one-word question

    work/envs/torch214/Scripts/python.exe -P work/scratch/one_word_check.py MODEL.pt [MODEL2.pt ...]"""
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
        for i, ((_, true, wrong, _), q) in enumerate(zip(ft.QUIZ, ft.QUESTIONS)):
            q1 = "Answer in one word: " + q
            options = [true] + wrong
            pick = [per_letter(r.prompt(q1), " " + o + ".") for o in options]
            reply = r.reply(q1, 48)
            keys = [true.lower()] + ft.SAY.get(i, []) + ([true.split()[-1].lower()] if i in ft.PEOPLE else [])
            rows.append({"i": i, "question": q1, "true": true, "reply": reply,
                         "right": any(k in reply[:150].lower() for k in keys), "one_word": len(reply.split()) <= 3,
                         "pick": pick.index(max(pick)) == 0, "pick_choice": options[pick.index(max(pick))]})
    r.close()
    return rows


if __name__ == "__main__":
    ft.ex.wait_cool()
    out = ROOT / "research" / "nano" / "eval" / "one_word_check.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for m in sys.argv[1:]:
        rows = run(m)
        results[Path(m).name] = rows
        print(f"{Path(m).name}: reply right {sum(r['right'] for r in rows)}/117, one word "
              f"{sum(r['one_word'] for r in rows)}/117, pick {sum(r['pick'] for r in rows)}/117", flush=True)
        out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
