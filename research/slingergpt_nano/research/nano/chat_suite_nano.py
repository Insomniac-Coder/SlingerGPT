"""The 97M's big chat test (research/chat_suite.py: facts asked formally and casually, sums, topic switches, a wrong
answer earlier in the chat, follow-ups, long answers, greetings, identity, instructions, facts late in a long chat,
impossible questions, rambling) on nano and the 97M side by side (owner, 4 Dec: "add the big chat test at the end").

Every reply is written by the chat page's own code (chat_server.Model.reply: the page's settings, temperature 0.3,
top-k 50, anti-repetition 0.8, up to 300 words; tiny_gpt.TinyGPT.write). A nano training checkpoint writes the plain
way (the whole chat read again for every piece); its 4-bit file (export_nvfp4.py) runs on the chat page's own nano,
the reply engine with its cache (4 Dec, nano_engine.py). 3 tries per item instead of 10, for both models and with
the same seeds, so the comparison stays fair and takes under an hour. Results go to research/nano/eval/logs/
(the 97M's 10-try results of 16 November in research/logs/ are left as they are).

    python -P research/nano/chat_suite_nano.py run MODEL.pt
    python -P research/nano/chat_suite_nano.py compare CANDIDATE_STEM BASELINE_STEM"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
_argv, sys.argv = sys.argv, sys.argv[:1]
import eval_nano as ev  # noqa: E402
import chat_server as cs  # noqa: E402
import tiny_gpt as t  # noqa: E402
import chat_suite as suite  # noqa: E402
sys.argv = _argv
suite.TRIES = 3
suite.HERE = HERE / "eval"   # its results: research/nano/eval/logs/chat_suite_<stem>.json
(suite.HERE / "logs").mkdir(parents=True, exist_ok=True)


class NanoNet(torch.nn.Module):
    """Nano behind the chat page's write(): scores for every position of (1, t) pieces."""
    write = t.TinyGPT.write

    def __init__(self, runner):
        super().__init__()
        self.r, self.context, self.graph = runner, 2048, True

    def forward(self, idx):
        return self.r.logits(idx).float()

    def stream(self, ids, count, **settings):
        return cs.slow_stream(self, ids, count, **settings)


class NanoModel(cs.Model):
    """chat_server.Model's reply() over nano: its piece list, piece 0 ends a reply, the page's breakers."""
    def __init__(self, path):
        r = ev.Runner(path)
        tok = r.tok
        self.slinger = True
        self.encode, self.decode = (lambda s: tok.encode(s).ids), tok.decode
        self.ban, self.end = None, 0
        self.breakers = {i for s in ("\n", "\n\n", ":", '"') for i in tok.encode(s).ids}
        self.dry_allowed, self.per_word = 4, 1.8
        self.net = NanoNet(r)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "compare":
        suite.compare(*rest)
    else:
        path = Path(rest[0])
        saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if saved["cfg"].get("mech"):
            if saved.get("format") != cs.nano_engine.FORMAT:   # a training checkpoint: the plain way; the 4-bit file
                cs.Model = NanoModel                           # runs on the chat page's own nano (the reply engine)
            plain = cs.script
            cs.script = lambda messages, slinger, system=ev.SYSTEM_LINE: plain(messages, slinger, system)
        with torch.no_grad():
            suite.run(path)
