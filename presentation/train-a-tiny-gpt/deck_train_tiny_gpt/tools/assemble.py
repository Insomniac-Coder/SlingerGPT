"""Builds the deck page from tools/head.html + parts/p1.html, p2.html, p3.html + tools/tail.html.
    python -P deck_train_tiny_gpt/tools/assemble.py                 -> index.html (all parts that exist)
    python -P deck_train_tiny_gpt/tools/assemble.py --only p2       -> preview_p2.html (just that part, for checking)"""
import sys
from pathlib import Path

DECK = Path(__file__).resolve().parent.parent
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
parts = [only] if only else ["p1", "p2", "pm", "p3"]   # pm: story slides 10-12
parts = [p for p in parts if (DECK / "parts" / f"{p}.html").exists()]
head = (DECK / "tools" / "head.html").read_text(encoding="utf-8")
tail = (DECK / "tools" / "tail.html").read_text(encoding="utf-8")
css = "\n".join(f'<link rel="stylesheet" href="parts/{f.name}">' for p in parts for f in sorted((DECK / "parts").glob(f"{p}*.css")))
js = "\n".join(f'<script src="parts/{f.name}"></script>' for p in parts for f in sorted((DECK / "parts").glob(f"{p}*.js")))
body = "\n".join((DECK / "parts" / f"{p}.html").read_text(encoding="utf-8") for p in parts)
out = DECK / (f"preview_{only}.html" if only else "index.html")
out.write_text(head.replace("@@PART_CSS@@", css) + body + "\n" + tail.replace("@@PART_JS@@", js), encoding="utf-8", newline="\n")
print("wrote", out.name, "with", ", ".join(parts) or "no parts")
