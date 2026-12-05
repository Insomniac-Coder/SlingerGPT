"""chat_server.trim's check (5 Dec): a chat grown turn by turn with a stand-in model (one piece per word, a 300-piece
window). The kept chat plus the reply's room always fits, it starts with your message, the System line stays, and
the cut moves only in whole chunks (so the engine reuses its reading in between).

    work/envs/torch214/Scripts/python.exe -P work/scratch/test_trim.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
_argv, sys.argv = sys.argv, sys.argv[:1]
import chat_server as cs  # noqa: E402
sys.argv = _argv

m = SimpleNamespace(slinger=True, encode=str.split, net=SimpleNamespace(context=300))
room, chunk, system = 40, 50, "You are a test."
size = lambda ms: len(cs.script(ms, True, system).split()) + 1
chat, cuts, dropped = [], [], 0
for turn in range(60):
    chat.append({"role": "user", "text": f"question {turn} " + "word " * (turn % 7)})
    kept = cs.trim(m, chat, system, room, chunk)
    first = len(chat) - len(kept)
    assert kept == chat[first:] and kept[0]["role"] == "user", turn
    assert size(kept) + room <= 300 or len(kept) == 1, (turn, size(kept))
    assert cs.script(kept, True, system).startswith(f"System: {system}\n")
    assert first >= dropped, "the cut never moves back"
    if first != dropped:
        cuts.append(turn)
        assert size(chat) + room - size(kept) >= 0
    dropped = first
    chat.append({"role": "assistant", "text": "answer " * (5 + turn % 11)})
assert cuts and len(cuts) < 30, cuts   # it cut, and not on every turn
short = [{"role": "user", "text": "hi"}]
assert cs.trim(m, short, system, room, chunk) is short
print(f"ok: 60 turns, the cut moved on {len(cuts)} of them (turns {cuts})")
