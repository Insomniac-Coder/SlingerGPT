"""Serves the deck and lets its live slide train the real model (demo_cpp/tiny_gpt.exe) on this computer.

    start_deck.cmd                       (double-click; or: python serve.py)
    python -P serve.py --no-browser      (just serve, for previews)

Open http://localhost:8790/ . Only this computer can reach it (it listens on 127.0.0.1). The live run works in
deck_train_tiny_gpt/live_run/, so it never touches demo_cpp/tiny_gpt.bin. It only ever runs the demo's own programs (tiny_gpt*.exe),
one run at a time, and streams its output to the page as it is printed.
"""
import codecs, json, os, subprocess, sys, threading, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Made-up words can read as Hindi slurs; Write output holding one of these is written again (the rehearsed samples
# were checked the same way when the writing seed was chosen).
# The words are kept rot13-encoded, so they never appear in this file.
BAD = tuple(codecs.decode(w, "rot13") for w in "yhaq ynhqn ynjqn yniqn ybqn puhg pubq oubfq obfq znqnepu ourapu orurap tnaq tnnaq ennaq enaqv gnggv wunag unenzv unennz xnzvan xnzvar xhggn xhggv xhggr fnnyn fnnyv puvany uvwen punzne ounatv fhne ounqjn ounqin punxxn anatv anatn pubbg".split())
OK_WORDS = {"parachute", "parachutes", "propaganda"}

R = codecs.decode("enaq", "rot13")   # four letters that read badly unless part of a word like brand or random

def reads_badly(text):
    import re
    for w in re.findall(r"[A-Za-z]+", text):
        lw = w.lower()
        if lw in OK_WORDS:
            continue
        if any(b in lw for b in BAD) or (R in lw and not re.search(r"(b|g|er|st|p)" + R + "|^" + R + "om", lw)):
            return True
    return False

DECK = Path(__file__).resolve().parent
ROOT = DECK.parent
EXE = ROOT / "demo_cpp" / "tiny_gpt.exe"            # trains on the processor
GPU_EXE = ROOT / "demo_cpp" / "tiny_gpt_gpu.exe"    # the same, on the graphics chip (OpenCL)
# model=3m: the live demo's 3x bigger model (4 layers, 8 heads, width 256), built by build.cmd from the same source
EXE_3M = ROOT / "demo_cpp" / "tiny_gpt_3m.exe"
GPU_EXE_3M = ROOT / "demo_cpp" / "tiny_gpt_gpu_3m.exe"
BOOK = ROOT / "data" / "hvac" / "trane_hvac.txt"   # the training text (its sources: data/hvac/SOURCES.md)
RUN = DECK / "live_run"
PORT = 8790

busy = threading.Lock()   # one tiny_gpt run at a time
current = {"proc": None}
GPU_NAME = None           # the graphics chip tiny_gpt_gpu.exe found at start, or None


def find_gpu():
    """Ask tiny_gpt_gpu.exe which graphics chip it would use (None if it has none, or the program is missing)."""
    if not GPU_EXE.exists():
        return None
    try:
        r = subprocess.run([str(GPU_EXE), "device"], capture_output=True, timeout=30)
        name = r.stdout.decode("utf-8", "replace").strip()
        return name if r.returncode == 0 and name else None
    except (OSError, subprocess.SubprocessError):
        return None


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
            return self.send_json({"ok": True, "trainer": EXE.exists(), "gpu": GPU_NAME, "book": BOOK.exists(),
                                   "trained": (RUN / "tiny_gpt.bin").exists(), "busy": busy.locked()})
        if url.path == "/api/train":
            steps = number(q, "steps", 1000, 1, 5000)
            return self.run(["train", str(BOOK), str(steps)], self.exe(q))
        if url.path == "/api/write":
            prompt = "".join(c for c in q.get("prompt", ["Trane"])[0] if 32 <= ord(c) < 127)[:80] or "Trane"
            length = number(q, "length", 300, 1, 1000)
            temperature = number(q, "temperature", 0.6, 0.1, 2.0, float)
            return self.write_clean(["write", prompt, str(length), f"{temperature:.2f}"], self.exe(q))
        if url.path == "/api/stop":
            p = current["proc"]
            if p and p.poll() is None:
                p.kill()
            return self.send_json({"stopped": bool(p)})
        return super().do_GET()

    def exe(self, q):
        gpu = q.get("device", ["cpu"])[0] == "gpu" and GPU_NAME
        if q.get("model", ["1m"])[0] == "3m":
            return GPU_EXE_3M if gpu else EXE_3M
        return GPU_EXE if gpu else EXE

    def write_clean(self, args, exe):
        """Write is random every time, so it is checked before it is shown: if the text holds a word that reads badly in
        Hindi (see reads_badly), it is written again, up to 5 times. Takes about a second, so it is sent in one piece."""
        if not exe.exists():
            return self.send_json({"error": f"demo_cpp/{exe.name} is missing: run demo_cpp/build.cmd"}, 500)
        if not busy.acquire(blocking=False):
            return self.send_json({"error": "a run is already going"}, 409)
        try:
            for _ in range(5):
                r = subprocess.run([str(exe), *args], cwd=RUN, capture_output=True, timeout=120)
                out = r.stdout.decode("utf-8", "replace").replace("\r", "")
                if not reads_badly(out):
                    break
            body = out.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, subprocess.TimeoutExpired):
            pass
        finally:
            busy.release()

    def run(self, args, exe):
        """Start tiny_gpt(_gpu).exe and send its output to the page as it comes (plain text, until the program ends)."""
        if not exe.exists():
            return self.send_json({"error": f"demo_cpp/{exe.name} is missing: run demo_cpp/build.cmd"}, 500)
        if not busy.acquire(blocking=False):
            return self.send_json({"error": "a run is already going"}, 409)
        p = None
        try:
            RUN.mkdir(exist_ok=True)
            p = subprocess.Popen([str(exe), *args], cwd=RUN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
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
    GPU_NAME = find_gpu()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError as e:
        sys.exit(f"Cannot use port {PORT} ({e}). Is the deck already open in another window? Close it and try again.")
    url = f"http://localhost:{PORT}/"
    print(f"Deck with live training: {url}   (close this window, or Ctrl+C, to stop)")
    print(f"Graphics chip for training: {GPU_NAME or 'none found (the live slide trains on the processor)'}")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
