"""SlingerGPT nano: pass / fail report for one chat-trained model against nano before chat training (4 Dec guard 4:
problems were found by hand, hours later). Reads what eval_nano.py score, fact_test.py and eval_nano.py ask wrote.

    python research/nano/chat_report.py BASE.pt CHAT.pt [--replies research/nano/eval/replies.md]

Checks: forgetting (34-kind error per letter) under 1%; facts known (fact_test "know") and facts answered in a chat
("say") no more than 2 below the base; the who-are-you answers say the name, the maker and the size; no reply mentions
a laptop. Prints PASS or FAIL per line and overall."""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("base")
p.add_argument("chat")
p.add_argument("--replies", default=str(HERE / "eval" / "replies.md"))
a = p.parse_args()
base, chat = Path(a.base).name, Path(a.chat).name

scores = {}
for line in (HERE / "eval" / "scores.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    scores[r["model"]] = r["overall"]
facts = json.loads((HERE / "eval" / "facts.json").read_text(encoding="utf-8"))
replies = {}
for block in re.split(r"\n## ", (Path(a.replies)).read_text(encoding="utf-8"))[1:]:
    q = block.split("\n")[0]
    for line in block.split("\n"):
        if line.startswith(f"- **{chat}**:"):
            replies[q] = line.split("**:", 1)[1].strip()

checks = []
fb, fc = scores.get(base), scores.get(chat)
if fb and fc:
    checks.append((f"forgetting {100 * (fc / fb - 1):+.2f}% (error per letter {fb:.5f} -> {fc:.5f})", fc / fb - 1 < 0.01))
else:
    checks.append((f"forgetting not measured (eval_nano.py score {'BASE' if not fb else 'CHAT'})", False))
for k, what in (("know", "facts known"), ("say", "facts answered in a chat")):
    nb, nc = sum(x[k] for x in facts[base]), sum(x[k] for x in facts[chat])
    checks.append((f"{what}: {nb} -> {nc} of {len(facts[chat])}", nc >= nb - 2))
need = {"Who are you?": "slingergpt nano", "Who made you?": "ishtdeep", "How big are you?": "200 million"}
for q, want in need.items():
    got = next((r for k, r in replies.items() if k.startswith(tuple(str(i) for i in range(1, 40))) and q in k), "")
    checks.append((f"{q!r} says {want!r}: {got[:70]!r}", want in got.lower()))
checks.append(("no reply mentions a laptop", not any("laptop" in r.lower() for r in replies.values())))
for text, ok in checks:
    print("PASS" if ok else "FAIL", " ", text)
print("OVERALL", "PASS" if all(ok for _, ok in checks) else "FAIL")
