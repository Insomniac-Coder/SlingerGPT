"""Presenter notes for "Train a tiny GPT, from zero": writes notes.html beside this file and prints it to
presenter-notes.pdf (one folder up) with headless Chrome. Same layout as the Build-your-own-LLM notes.
Per-slide notes come from parts/p1_notes.json, p2_notes.json, p3_notes.json (one object per slide, in slide order);
slide screenshots from notes/shots/ (shoot.sh).
    python -P deck_train_tiny_gpt/notes/make_notes.py"""
import html, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from browser import find_browser   # Chrome or Edge, wherever Windows installed it
E = html.escape

# (id, title, minutes, on screen, say [paragraphs], click [items], facts [(fact, source)], next line, [(question, answer)])
SLIDES = []
for part in ("p1", "p2", "pm", "p3"):
    for n in json.loads((HERE.parent / "parts" / f"{part}_notes.json").read_text(encoding="utf-8")):
        SLIDES.append((n["id"], n["title"], n["time"], n["screen"], n["say"], n.get("click", []),
                       [tuple(f) for f in n.get("facts", [])], n.get("next", ""), [tuple(q) for q in n.get("questions", [])]))

EXTRA = json.loads((HERE / "extra.json").read_text(encoding="utf-8"))   # QA, GLOSSARY, SOURCES, SETUP, INTERACTIVE
QA = [tuple(x) for x in EXTRA["QA"]]
GLOSSARY = [tuple(x) for x in EXTRA["GLOSSARY"]]
SOURCES = EXTRA["SOURCES"]

CSS = """@page { size: A4; margin: 16mm 16mm 18mm; }
body { font: 10.5pt/1.5 "IBM Plex Sans", "Segoe UI", sans-serif; color: #0b1a2c; }
h1 { font: 700 26pt/1.1 "Bricolage Grotesque", "Segoe UI", sans-serif; margin: 0 0 8px; }
h2 { font: 650 17pt/1.2 "Bricolage Grotesque", "Segoe UI", sans-serif; margin: 0 0 6px; }
h3 { font: 600 9pt/1.3 "IBM Plex Mono", monospace; letter-spacing: .1em; text-transform: uppercase; color: #5f6f86; margin: 12px 0 4px; }
.page { page-break-after: always; }
.kick { font: 500 9pt/1.3 "IBM Plex Mono", monospace; letter-spacing: .12em; text-transform: uppercase; color: #047857; }
img { width: 100%; border: 1px solid #dce2ea; border-radius: 6px; margin: 6px 0 4px; }
table { border-collapse: collapse; width: 100%; } td, th { border-top: 1px solid #dce2ea; padding: 4px 6px; text-align: left; vertical-align: top; }
ul { margin: 2px 0; padding-left: 18px; } li { margin: 2px 0; } .src { color: #5f6f86; font-size: 9pt; }
.q b { display: block; } .q { margin: 4px 0 8px; }"""


def build():
    total = sum(int(m) * 60 + int(s) for _, _, t, *_ in SLIDES for m, s in [t.split(":")])
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>Presenter notes</title><style>{CSS}</style></head><body>"]
    out.append("<div class='page'><p class='kick'>Presenter notes</p><h1>Train a tiny GPT, from zero</h1>"
               f"<p>How a 1,022,938-weight GPT learns to write like public text about Trane and HVAC, step by step, with a live training run in C++. {len(SLIDES)} slides in six parts, "
               f"about {round(total / 60)} minutes, then questions.</p>"
               "<p><b>How to use these notes.</b> Each slide has a page: a screenshot, what the audience sees, what to say, "
               "what to click, the facts to have ready with their sources, the line into the next slide and likely questions. "
               "Then grouped questions, a glossary and the sources.</p>"
               "<h3>Set-up</h3><ol>" + "".join(f"<li>{E(s)}</li>" for s in EXTRA["SETUP"]) + "</ol>"
               "<h3>Controls</h3><table><tr><td>\u2192 \u2193 Page Down Space, scroll</td><td>next slide</td></tr>"
               "<tr><td>\u2190 \u2191 Page Up</td><td>previous slide</td></tr><tr><td>G, or click the counter</td><td>slide list; Esc closes</td></tr>"
               "<tr><td>Engineer's note</td><td>bottom bar, on slides with a deeper note</td></tr>"
               "<tr><td>Green dotted link (\u201cslide 17\u201d)</td><td>jumps to the slide that explains a word; a Back button then appears in the bottom bar</td></tr></table>"
               "<h3>Running order</h3><table><tr><th>#</th><th>Slide</th><th>Time</th></tr>")
    for k, (sid, title, t, *_ ) in enumerate(SLIDES, 1):
        out.append(f"<tr><td>{k}</td><td>{E(title)}</td><td>{t}</td></tr>")
    out.append(f"</table><p>Total about {total // 60} minutes {total % 60:02d} seconds.</p></div>")
    for k, (sid, title, t, screen, say, click, facts, nxt, qs) in enumerate(SLIDES, 1):
        out.append(f"<div class='page'><p class='kick'>Slide {k} \u00b7 {t}</p><h2>{E(title)}</h2>")
        out.append(f"<img src='shots/s{k:02d}_{sid}.png' alt=''>")
        out.append(f"<h3>On screen</h3><p>{E(screen)}</p><h3>Say</h3>" + "".join(f"<p>{E(p)}</p>" for p in say))
        if click:
            out.append("<h3>Click</h3><ul>" + "".join(f"<li>{E(c)}</li>" for c in click) + "</ul>")
        if facts:
            out.append("<h3>Facts to have ready</h3><ul>" + "".join(f"<li>{E(f)} <span class='src'>({E(s)})</span></li>" for f, s in facts) + "</ul>")
        if nxt:
            out.append(f"<h3>Into the next slide</h3><p>{E(nxt)}</p>")
        if qs:
            out.append("<h3>Questions it may raise</h3>" + "".join(f"<p class='q'><b>{E(q)}</b>{E(a)}</p>" for q, a in qs))
        out.append("</div>")
    out.append("<div class='page'><h2>Questions and answers</h2>" + "".join(f"<p class='q'><b>{E(q)}</b>{E(a)}</p>" for q, a in QA))
    out.append("<h2>Glossary</h2><table>" + "".join(f"<tr><td><b>{E(a)}</b></td><td>{E(b)}</td></tr>" for a, b in GLOSSARY) + "</table></div>")
    out.append("<div><h2>Sources</h2><ul>" + "".join(f"<li>{E(s)}</li>" for s in SOURCES) + "</ul></div></body></html>")
    (HERE / "notes.html").write_text("".join(out), encoding="utf-8")
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE.parent / 'presenter-notes.pdf'}", (HERE / "notes.html").as_uri()], check=True, capture_output=True)
    print("notes:", len(SLIDES), "slides,", f"{total // 60}:{total % 60:02d} total")


if __name__ == "__main__":
    build()
