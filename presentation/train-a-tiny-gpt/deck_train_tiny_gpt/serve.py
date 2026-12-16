"""Serves the deck and lets its live slide train the real model (demo_cpp/tiny_gpt.exe) on this computer.

    start_deck.cmd                       (double-click; or: python -P serve.py)
    python -P serve.py --no-browser      (just serve, for previews)

Open http://localhost:8790/ . Only this computer can reach it (it listens on 127.0.0.1). The live run works in
deck_train_tiny_gpt/live_run/, so it never touches demo_cpp/tiny_gpt.bin. It only ever runs tiny_gpt.exe, one run at
a time, and streams its output to the page as it is printed.
"""
import codecs, json, os, subprocess, sys, threading, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DECK = Path(__file__).resolve().parent
ROOT = DECK.parent
EXE = ROOT / "demo_cpp" / "tiny_gpt.exe"
BOOK = ROOT / "data" / "books" / "tale.txt"
RUN = DECK / "live_run"
PORT = 8790

busy = threading.Lock()   # one tiny_gpt run at a time
current = {"proc": None}


def number(q, key, default, lo, hi, kind=int):
    try:
        return min(hi, max(lo, kind(q.get(key, [default])[0])))
    except ValueError:
        return default


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DECK), **kwargs)

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")   # always the latest slides while editing
        super().end_headers()

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == "/api/ping":
            return self.send_json({"ok": True, "trainer": EXE.exists(), "book": BOOK.exists(),
                                   "trained": (RUN / "tiny_gpt.bin").exists(), "busy": busy.locked()})
        if url.path == "/api/train":
            steps = number(q, "steps", 1000, 1, 5000)
            return self.run(["train", str(BOOK), str(steps)])
        if url.path == "/api/write":
            prompt = "".join(c for c in q.get("prompt", ["It was the"])[0] if 32 <= ord(c) < 127)[:80] or "It was the"
            length = number(q, "length", 300, 1, 1000)
            temperature = number(q, "temperature", 0.8, 0.1, 2.0, float)
            return self.run(["write", prompt, str(length), f"{temperature:.2f}"])
        if url.path == "/api/stop":
            p = current["proc"]
            if p and p.poll() is None:
                p.kill()
            return self.send_json({"stopped": bool(p)})
        return super().do_GET()

    def run(self, args):
        """Start tiny_gpt.exe and send its output to the page as it comes (plain text, until the program ends)."""
        if not EXE.exists():
            return self.send_json({"error": "demo_cpp/tiny_gpt.exe is missing: run demo_cpp/build.cmd"}, 500)
        if not busy.acquire(blocking=False):
            return self.send_json({"error": "a run is already going"}, 409)
        p = None
        try:
            RUN.mkdir(exist_ok=True)
            p = subprocess.Popen([str(EXE), *args], cwd=RUN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
            current["proc"] = p
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            text = codecs.getincrementaldecoder("utf-8")("replace")   # random bytes at step 0 become U+FFFD, as on a console
            while chunk := os.read(p.stdout.fileno(), 4096):
                out = text.decode(chunk).replace("\r", "")
                if out:
                    self.wfile.write(out.encode("utf-8"))
                    self.wfile.flush()
            p.wait()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass   # the page went away: stop the run below
        finally:
            if p and p.poll() is None:
                p.kill()
            current["proc"] = None
            busy.release()


if __name__ == "__main__":
    (RUN / "tiny_gpt.bin").unlink(missing_ok=True)   # each session starts without a model: Write wakes up after today's run
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}/"
    print(f"Deck with live training: {url}   (close this window, or Ctrl+C, to stop)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
