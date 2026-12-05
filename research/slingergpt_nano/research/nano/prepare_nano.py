"""SlingerGPT nano's training text (research/nano/PLAN.md): research/prepare_150m.py's pipeline, unchanged in its
rules (sources, formats, filters, exact copies, 1 in 100 held out, decontamination, 16-bit piece files per source),
at the nano's size: 15B pieces trained x 1.25 spare, with the owner's text decisions of 2 Dec (PLAN.md, "Text
decisions"; below). Notes: research/nano/TEXT_NOTES.md.

Folders come from environment variables, so the same command runs on the laptop and on a Linux server (the worker
processes read them too):
    NANO_RAW   the downloaded text: raw150/, raw128/, raw_slinger/ (the laptop's layout; research/nano/download_nano.sh
               fills them on a server) and slinger/ (the 97M's held-out val.bin files + tokenizer.json, copied from
               the laptop's data/slinger). Default: <repo>/data
    NANO_OUT   the output: <source>/train.bin, val.bin, digests.bin, manifest.json, tokenizer.json (made on the laptop
               and copied: the piece list is fixed). Default: <repo>/data/nano. The public tests go to NANO_OUT/../nano_tests.
    NANO_TRAINED  pieces trained (default 15e9; the owner may choose 30e9 after the cloud test)

    python -P research/nano/prepare_nano.py check                     the cleaning rules' self-check + the sizes
    python -P research/nano/prepare_nano.py tests                     the public tests -> nano_tests/ (before cut)
    python -P research/nano/prepare_nano.py sample [N]                N cleaned documents per source, to read
    python -P research/nano/prepare_nano.py tokenizer                 the 16,384-piece list (laptop, done once)
    python -P research/nano/prepare_nano.py cut [--workers W] [--docs N] [SOURCE ...]
                                                                      piece files (all sources when none named;
                                                                      W worker processes, default all cores - 2;
                                                                      --docs: at most N documents per source, a trial)
    python -P research/nano/prepare_nano.py passes                    passes per source at 15B and 30B (cut does it too)

The owner's decisions (2 Dec ~20:15):
1. pdf_cs dropped; its share goes to ew_cs.
2. worked: an equal part of each of its 6 collections. They are cut as worked_<set>, smallest supply first; a set
   smaller than its part is taken whole and the rest shared evenly by the sets after it. Their shares in the manifest
   follow the pieces each one gave (so training reads them equally too).
3. Gutenberg: the producer credits and Project Gutenberg notices at the start of a book are removed.
4. docs: LibreTexts without the "database" match; plus Python's docs (tutorial, HOWTOs, library reference, 3.14.10),
   MDN's guides and Learn pages, tldr-pages (v2.3, English) and Open Data Structures (Java edition), from
   NANO_RAW/raw150/docs-extra/ (in the download list; pinned versions). OpenStax Introduction to Computer Science is
   NOT added: its licence is CC BY-NC-SA 4.0 (non-commercial; data_mix leaves such books out).
5. Short sources are repeated by the trainer; the manifest records each source's passes at 15B and 30B trained
   pieces and flags any above data_mix's caps.
"""
import json, os, re, sys, tarfile, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import prepare_150m as p  # noqa: E402

RAW = Path(os.environ.get("NANO_RAW") or p.ROOT / "data")
p.R150, p.R128, p.RSL, p.PICO = RAW / "raw150", RAW / "raw128", RAW / "raw_slinger", RAW / "slinger"
p.OUT = Path(os.environ.get("NANO_OUT") or p.ROOT / "data" / "nano")
p.SAMPLES, p.TESTS = p.OUT.parent / "nano_samples", p.OUT.parent / "nano_tests"
p.NAME = "SlingerGPT nano training text"
p.TRAINED = int(float(os.environ.get("NANO_TRAINED") or 15e9))   # PLAN.md: 15B pieces trained (x SPARE 1.25 prepared)

# ---------------------------------------------------------------- 1. pdf_cs -> ew_cs
for _tab in (p.MAIN, p.ANNEAL):
    _tab["ew_cs"] += _tab.pop("pdf_cs")

# ---------------------------------------------------------------- 2. worked in six equal parts
WORKED = ["worked_gsm8k", "worked_orca", "worked_metamath", "worked_tinygsm", "worked_omi2", "worked_numina"]
# ^ smallest expected supply first (pieces, measured 2 Dec: GSM8K 1.2M, Orca 52M, MetaMathQA 102M, TinyGSM 139M (one
#   file), OMI-2 163M (one file), NuminaMath ~190M (5 files)), so a set's shortfall goes to sets still to be cut
WORKED_SHARE = {"main": p.MAIN["worked"], "anneal": p.ANNEAL["worked"]}


def _split_worked(d, value):
    return {w: v for k, x in d.items() for w, v in ([(w, value(x)) for w in WORKED] if k == "worked" else [(k, x)])}


p.MAIN = _split_worked(p.MAIN, lambda x: x / len(WORKED))
p.ANNEAL = _split_worked(p.ANNEAL, lambda x: x / len(WORKED))
_base_need = p.need


def need(name):
    """A worked set's part: what worked still needs (its total less what the sets before it gave, read from the
    manifest; a set not cut yet counts as its equal part) shared evenly by this set and the ones after it."""
    if name not in WORKED:
        return _base_need(name)
    i = WORKED.index(name)
    man = p.OUT / "manifest.json"
    srcs = json.loads(man.read_text(encoding="utf-8"))["sources"] if man.exists() else {}
    done = sum(srcs[w]["train"]["pieces"] if "train" in srcs.get(w, {}) else _base_need(w) for w in WORKED[:i])
    return int((sum(_base_need(w) for w in WORKED) - done) / (len(WORKED) - i))


p.need = need

# ---------------------------------------------------------------- 3. Gutenberg credits
CREDIT_START = re.compile(r"^[\[(]?(?:(?:e-?text|etext|e-?book)\b.{0,40}\b(?:prepared|produced|transcribed|scanned)|credit for (?:the )?e-?text|"
                          r"(?:produced|prepared|transcribed|scanned|proof-?read|digiti[sz]ed|converted|edited)"
                          r"(?: and \w+)? (?:by|from)|this (?:e-?text|etext|e-?book|file|book) (?:was|has been) "
                          r"(?:produced|prepared|made|created|transcribed))", re.I)
CREDIT_WORDS = re.compile(r"distributed\s+proofread|project\s+gutenberg|\bPG\b|pgdp\.net|ibiblio|gutenberg\.(?:org|net)|"
                          r"-h\.htm|html\s+version|\*\*\*\s*$|\be-?text\s+(?:produced|prepared)|\[e-?text #?\d+\]|"
                          r"internet\s+archive|online\s+distributed|images\s+(?:generously\s+)?(?:made\s+)?available|"
                          r"\bscans?\s+(?:of|from|provided)", re.I)


def drop_credits(text, look=8):
    """The producer credits and Project Gutenberg notices at the start of a book taken out: the leading paragraphs
    that are credits ("Produced by ...", "E-text prepared by ...") or name Project Gutenberg / its proofreaders, and
    later ones among the first `look` that name them (each under 1,000 letters). The book itself is untouched (a
    story's "Produced by the river..." after the title stays)."""
    paras = re.split(r"(\n[ \t]*\n)", text)   # paragraphs and the breaks between them
    out, seen, lead = [], 0, True
    for i in range(0, len(paras), 2):
        para = paras[i]
        if para.strip():
            seen += 1
            s = para.strip()
            if len(s) < 1000 and ((lead and CREDIT_START.match(s)) or (seen <= look and CREDIT_WORDS.search(s))):
                continue
            lead = False
        out.append(para + (paras[i + 1] if i + 1 < len(paras) else ""))
    return re.sub(r"\A(?:[ \t]*\n)+", "", "".join(out))   # blank lines off the top, indentation kept


p.SOURCES["gutenberg"] = (p._cp("gutenberg", english=True, body=lambda t: drop_credits(p.gutenberg_body(t))), "prose")

# ---------------------------------------------------------------- 4. docs
LIBRETEXTS_SHELF = re.compile(p.CS_SHELF.pattern.replace("database|", ""), re.I)
assert LIBRETEXTS_SHELF.pattern != p.CS_SHELF.pattern


def _members(path, want):
    """(name, text) of an archive's members whose name passes want()."""
    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in sorted(z.namelist()):
                if want(n):
                    yield n, z.read(n).decode("utf-8", "replace")
        return
    with tarfile.open(path) as t:
        for m in t:
            if m.isfile() and want(m.name):
                yield m.name, t.extractfile(m).read().decode("utf-8", "replace")


XREF = {"cssxref", "domxref", "jsxref", "htmlelement", "glossary", "httpheader", "httpmethod", "httpstatus", "svgelement",
        "svgattr", "htmlattrxref", "mathmlelement", "rfc", "webextapiref", "event"}


def _macro(m):
    name, args = m.group(1).lower(), [a or b or c.strip() for a, b, c in
                                      re.findall(r'"([^"]*)"|\'([^\']*)\'|([^,"\']+)', m.group(2) or "")]
    args = [a for a in args if a]
    if name not in XREF or not args:
        return ""
    if name == "rfc":
        return f"RFC {args[0]}"
    if name in ("htmlelement", "svgelement", "mathmlelement"):
        return f"`<{args[0]}>`"
    shown = args[1] if len(args) > 1 and name != "htmlattrxref" else args[0].split("/")[-1]
    return shown if name == "glossary" else f"`{shown}`"


def mdn_text(md):
    """An MDN page (Markdown with front matter and {{macros}}) as plain Markdown: the title as a heading, cross-links
    as their words, live-sample and navigation macros and images taken out, links as their words."""
    title = ""
    m = re.match(r"---\n(.*?)\n---\n", md, re.S)
    if m:
        t = re.search(r"^title:\s*(.+)$", m.group(1), re.M)
        title, md = (t.group(1).strip().strip("\"'") if t else ""), md[m.end():]
    md = re.sub(r"\{\{\s*(\w+)\s*(?:\((.*?)\))?\s*\}\}", _macro, md)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)
    md = re.sub(r"\[([^\]]+)\]\((?:[^()\s]|\([^)]*\))*\)", r"\1", md)
    md = re.sub(r"\[!(\w+)\]", lambda m: m.group(1).capitalize() + ":", md)
    md = re.sub(r"^```([\w+]*)[^\n]*$", r"```\1", md, flags=re.M)
    md = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", md)).strip()
    return f"# {title}\n\n{md}" if title else md


def mdn_wanted(name):
    """MDN's guides and Learn pages (English), not its reference pages."""
    return name.endswith("/index.md") and "/files/en-us/" in name and bool(
        re.search(r"/(?:guide|guides|learn_web_development|learn)/", name))


def java_parts(src, sigs):
    """Open Data Structures' \\javaimport: the named methods (name(params by name)) and fields of a Java file."""
    out, classes = [], set()
    for sig in sigs:
        m = re.fullmatch(r"(\w+)\((.*)\)", sig)
        c = re.match(r"[A-Z]\w*", sig)
        if not m and c:   # an inner class (Node<T>, Location): its whole body
            if c.group(0) not in classes:
                classes.add(c.group(0))
                d = re.search(rf"^[ \t]*[\w ]*\bclass {c.group(0)}\b[^{{]*\{{", src, re.M)
                if d:
                    out.append(src[d.start():_balanced(src, d.end() - 1)])
            continue
        if not m:   # a field
            f = re.search(rf"^[ \t]*[\w<>\[\], ]*\b{re.escape(sig)}\b[^;(\n]*;[^\n]*$", src, re.M)
            if f:
                out.append(f.group(0))
            continue
        want = [a.strip() for a in m.group(2).split(",") if a.strip()]
        for d in re.finditer(rf"^[ \t]*[\w<>\[\], .?]*\b{m.group(1)}\s*\(([^)]*)\)[^;{{]*\{{", src, re.M):
            if [x.split()[-1] for x in d.group(1).split(",") if x.strip()] != want:
                continue
            depth, j = 0, d.end() - 1
            while j < len(src):
                depth += {"{": 1, "}": -1}.get(src[j], 0)
                if depth == 0:
                    break
                j += 1
            out.append(src[d.start():j + 1])
            break
    return "\n".join(out)


def _balanced(text, i):
    """The end (exclusive) of the {...} group opening at text[i]."""
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0) if text[j - 1:j] != "\\" else 0
        if depth == 0:
            return j + 1
    return len(text)


def _drop_or_keep(text, macro, keep):
    out, k = [], 0
    for m in re.finditer(rf"\\{macro}\s*\{{", text):
        if m.start() < k:
            continue
        end = _balanced(text, m.end() - 1)
        out.append(text[k:m.start()] + (text[m.end():end - 1] if keep else ""))
        k = end
    return "".join(out) + text[k:]


MATH = re.compile(r"(\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\]|\\begin\{(equation|align|eqnarray|gather)\*?\}.*?\\end\{\2\*?\})", re.S)
REFS = {"chap": "the chapter", "sec": "the section", "fig": "the figure", "eq": "the equation", "thm": "the theorem",
        "lem": "the lemma", "cor": "the corollary", "exc": "the exercise", "tab": "the table", "page": "the page"}
ENVS = {"thm": "Theorem.", "lem": "Lemma.", "cor": "Corollary.", "proof": "Proof.", "exc": "Exercise.", "prp":
        "Property.", "defn": "Definition.", "example": "Example."}


def latex_text(tex, java):
    """An Open Data Structures chapter (LaTeX, Java edition) as plain text: headings as #, lists as -, code from the
    Java sources fenced, maths kept as LaTeX, figures and index/label commands taken out."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    for macro, keep in (("cpponly", False), ("pcodeonly", False), ("notpcode", True), ("javaonly", True),
                        ("cppimport", False), ("pcodeimport", False), ("htmlonly", False)):
        tex = _drop_or_keep(tex, macro, keep)
    code = []   # the Java parts, kept out of the LaTeX clean-up (braces and backslashes belong to the code there)

    def keep_code(m):
        code.append("\n```java\n" + java_parts(java.get(m.group(1).split(".")[0], ""),
                                               m.group(1).split(".")[1:]) + "\n```\n")
        return f"\x00{len(code) - 1}\x00"
    tex = re.sub(r"\\(?:java|code)import\{([^}]*)\}", keep_code, tex)   # \codeimport: Java in this edition
    tex = re.sub(r"\\begin\{(figure|wrapfigure|table)\*?\}.*?\\end\{\1\*?\}", "", tex, flags=re.S)
    tex = re.sub(r"#([^#\n]+)#", r"`\1`", tex)
    parts = MATH.split(tex)
    out = []
    for i, seg in enumerate(parts):
        if seg is None or (i % 3 == 2):   # the split's inner group
            continue
        if i % 3 == 1:   # maths: the code marks taken off, the rest kept
            out.append(seg.replace("`", ""))
            continue
        s = re.sub(r"\\(?:addcontentsline|markboth|markright)(?:\{[^{}]*\})+", "", seg)
        for k, v in (("LaTeX", "LaTeX"), ("TeX", "TeX"), ("Java", "Java"), ("CPP", "C++"), ("Python", "Python")):
            s = re.sub(rf"\\{k}\b\\? ?", v + " ", s)
        s = re.sub(r"\\footnote\{((?:[^{}]|\{[^{}]*\})*)\}", r" (\1)", s).replace("\\ ", " ")
        s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
        s = re.sub(r"\\chapter\*?\{([^}]*)\}", r"\n# \1\n", s)
        s = re.sub(r"\\section\*?\{([^}]*)\}", r"\n## \1\n", s)
        s = re.sub(r"\\subsection\*?\{([^}]*)\}", r"\n### \1\n", s)
        s = re.sub(r"\\(chap|sec|fig|eq|thm|lem|cor|exc|tab|page)ref\{[^}]*\}", lambda m: REFS[m.group(1)], s)
        s = re.sub(r"\\(?:\w*label|label|index|cite|vspace|hspace|setlength|addtolength|newlength|includegraphics|"
                   r"ipeimage|caption|centering|noindent|newpage|clearpage|qed|pagenumbering)\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*", "", s)
        s = re.sub(r"\\begin\{(\w+)\}(?:\[([^\]]*)\])?",
                   lambda m: (ENVS[m.group(1)] + (f" ({m.group(2)})" if m.group(2) else "") + " ")
                   if m.group(1) in ENVS else "", s)
        s = re.sub(r"\\end\{\w+\}", "", s)
        s = re.sub(r"\\item\s*(?:\[([^\]]*)\])?", lambda m: "\n- " + (m.group(1) + ": " if m.group(1) else ""), s)
        s = re.sub(r"\\texttt\{([^{}]*)\}", r"`\1`", s)
        for _ in range(3):   # \emph{x}, \textbf{x}, ... -> x (nested ones too)
            s = re.sub(r"\\[A-Za-z]+\*?\{([^{}]*)\}", r"\1", s)
        s = s.replace("\\\\", "\n").replace("&", " | ").replace("\\hline", "").replace("~", " ")
        s = re.sub(r"\\[A-Za-z]+\*?", "", s).replace("{", "").replace("}", "")
        out.append(s)
    text = re.sub("\x00(\\d+)\x00", lambda m: code[int(m.group(1))], "".join(out))
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def ods_chapters(path):
    """Open Data Structures (Java edition) in its book order, one chapter per document."""
    tex, java = {}, {}
    for name, text in _members(path, lambda n: re.search(r"/latex/\w+\.tex$|/java/(?:ods|junk)/\w+\.java$", n)):
        if name.endswith(".tex"):
            tex[Path(name).stem] = text
        else:   # by the name the LaTeX uses: ods/ArrayStack, junk/Point3D
            java[f"{Path(name).parent.name}/{Path(name).stem}"] = text
    order = [c for c in re.findall(r"^\\include\{(\w+?)(?:-lang)?\}", tex.get("ods", ""), re.M)
             if c not in ("ack", "cpp-preface") and c in tex]
    for c in dict.fromkeys(order):
        yield latex_text(tex[c], java)


DOCS_EXTRA = [   # (file pattern in docs-extra/, members wanted, to text)
    ("python-*-docs-text.tar.bz2", lambda n: re.search(r"/(tutorial|howto|library)/[^/]+\.txt$", n), lambda t: t),
    ("mdn-content-*.tar.gz", mdn_wanted, mdn_text),
    ("tldr-*-pages.en.zip", lambda n: n.endswith(".md") and "/" in n, lambda t: t),
]


def rust_book(path):
    """The Rust Programming Language (rust-lang/book, Markdown for mdBook): one document per page in SUMMARY.md's
    order, with the code listings pulled in ({{#include}} / {{#rustdoc_include}} of a file, an ANCHOR or lines),
    rustdoc's hidden lines ("# ...") and ANCHOR marks taken out, <Listing> tags as a "Listing N: caption" line, links
    as their words."""
    files = dict(_members(path, lambda n: re.search(r"^[^/]+/(src|listings)/", n) and
                          not re.search(r"\.(png|svg|jpg|gif|ico|woff2?)$", n)))
    root = next(iter(files)).split("/")[0] if files else ""

    def include(m, here):
        spec = m.group(1).split(":")
        target = os.path.normpath(os.path.join(os.path.dirname(here), spec[0])).replace("\\", "/")
        lines = files.get(target, "").split("\n")
        if len(spec) == 2 and not spec[1].isdigit():   # an anchor
            a = [i for i, l in enumerate(lines) if re.search(rf"ANCHOR: {re.escape(spec[1])}\b", l)]
            b = [i for i, l in enumerate(lines) if re.search(rf"ANCHOR_END: {re.escape(spec[1])}\b", l)]
            lines = lines[a[0] + 1:b[0]] if a and b else lines
        elif len(spec) >= 2:   # lines: a, a:b, a: (1-based)
            lo = int(spec[1] or 1) - 1
            hi = int(spec[2]) if len(spec) > 2 and spec[2] else len(lines)
            lines = lines[lo:hi]
        return "\n".join(l for l in lines if not re.search(r"ANCHOR(_END)?:", l)).strip("\n")

    def hide(m):   # rustdoc hides "# " lines inside Rust code blocks
        body = "\n".join(l for l in m.group(2).split("\n") if not re.match(r"\s*#(\s|$)", l))
        return m.group(1) + body + m.group(3)

    def listing(m):   # <Listing number="2-1" file-name="src/main.rs" caption="..."> -> Listing 2-1: ... (src/main.rs)
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(1)))
        return ("Listing " + a.get("number", "")).strip() + (f": {a['caption']}" if a.get("caption") else "") + \
            (f" ({a['file-name']})" if a.get("file-name") else "")

    order = re.findall(r"\]\(([^)]+\.md)\)", files.get(f"{root}/src/SUMMARY.md", ""))
    for page in dict.fromkeys(order):
        here = f"{root}/src/{page}"
        md = files.get(here)
        if not md:
            continue
        md = re.sub(r"\{\{#(?:rustdoc_)?include\s+([^}\s]+)\s*\}\}", lambda m: include(m, here), md)
        md = re.sub(r"(```rust[^\n]*\n)(.*?)(\n```)", hide, md, flags=re.S)
        md = re.sub(r"^```([\w+]*)[^\n]*$", r"```\1", md, flags=re.M)   # ```rust,should_panic -> ```rust
        md = re.sub(r"<Listing\b([^>]*)>", listing, md)
        md = re.sub(r"</Listing>|<img[^>]*>|<span[^>]*>|</span>", "", md)
        md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)
        md = re.sub(r"\[([^\]]+)\]\((?:[^()\s]|\([^)]*\))*\)", r"\1", md)
        md = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", md)
        md = re.sub(r"^\[[^\]]+\]:\s*\S+.*$", "", md, flags=re.M)
        md = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", md)).strip()
        if md:
            yield md


LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "­": ""}
ERICKSON_SKIP = r"Table of Contents|Index|Index of People|Index of Pseudocode|Image Credits|Colophon"
# (Mathematics for Computer Science is not read: its formulas are set in MathTime Pro 2 fonts without a Unicode map,
# so every PDF reader gives "n D 2" for n = 2 and "P .n/" for P(n); see TEXT_NOTES.md)


def pdf_book(path, level, skip):
    """A PDF book as one document per table-of-contents entry down to `level` (pages from one entry to the next),
    each starting with its title: text blocks joined into paragraphs (hyphenated line ends joined; blocks of short
    lines such as pseudocode keep their lines), running headers and footers (a page's first or last blocks seen on 4+
    pages, digits aside) and page numbers taken out, ligatures spelt out. Entries (or parts) matching `skip` left out."""
    import pymupdf   # pip install pymupdf (in the server's venv; pdfium/pypdf lose Erickson's old-style digits)
    doc = pymupdf.open(path)
    pages = [[b[4] for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()] for page in doc]
    key = lambda t: re.sub(r"\d+", "#", re.sub(r"\s+", " ", t.strip()))
    edge = {}
    for blocks in pages:
        for t in {*blocks[:1], *blocks[-1:]}:   # a page's first and last block
            edge[key(t)] = edge.get(key(t), 0) + 1
    toc = [(lv, title.strip(), pg - 1) for lv, title, pg in doc.get_toc() if lv <= level]
    part = ""
    for i, (lv, title, start) in enumerate(toc):
        part = title if lv == 1 else part
        end = toc[i + 1][2] if i + 1 < len(toc) else len(pages)
        if end <= start or re.fullmatch(skip, title) or re.fullmatch(skip, part):
            # an entry sharing its page with the next goes into the next one (no page twice); skipped parts
            continue
        paras = []
        for blocks in pages[start:end]:
            for t in blocks:
                k = key(t)
                if not k or edge.get(k, 0) >= 2 or re.fullmatch(r"[#ivxlc. —-]*", k, re.I):
                    continue
                t = re.sub(r"(\w)-\n(\w)", r"\1\2", t.strip())
                lines = [l for l in t.split("\n") if not re.fullmatch(r"\W{0,3}", l.strip())]   # bracket pieces
                t = "\n".join(lines)
                code = len(lines) >= 2 and sum(map(len, lines)) / len(lines) < 50
                paras.append(t if code else re.sub(r"\s*\n\s*", " ", t))
        text = re.sub(r"[-]", "", "".join(LIGATURES.get(c, c) for c in "\n\n".join(paras)))   # font-private
        text = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", text))
        if text.strip():
            yield f"# {title}\n\n{text}"


def docs_extra(only=None):
    """The documentation data_mix planned beyond Hugging Face and the owner's open books (TEXT_NOTES.md): one
    document per page, chapter or section."""
    folder = p.R150 / "docs-extra"
    for pattern, want, conv in DOCS_EXTRA:
        if only and only not in pattern:
            continue
        for f in sorted(folder.glob(pattern)):
            for _, text in _members(f, want):
                t = conv(text)
                if t.strip():
                    yield t
    if not only or only == "ods":
        for f in sorted(folder.glob("ods-*.tar.gz")):
            yield from ods_chapters(f)
    if not only or only == "rust":
        for f in sorted(folder.glob("rust-book-*.tar.gz")):
            yield from rust_book(f)
    if not only or only == "erickson":
        for f in sorted(folder.glob("Algorithms-JeffE.pdf")):
            yield from pdf_book(f, 2, ERICKSON_SKIP)


def _docs_nano():
    yield from p._docs(libretexts_shelf=LIBRETEXTS_SHELF)
    yield from docs_extra()


p.SOURCES = {k: ((_docs_nano, kind) if k == "docs" else (gen, kind)) for k, (gen, kind) in p.SOURCES.items()
             if k != "pdf_cs"}
p.SOURCES = {w: v for k, x in p.SOURCES.items()   # worked -> its six sets, in the same place of the priority order
             for w, v in ([(w, (p.WORKED_SETS[w[len("worked_"):]], "plain")) for w in WORKED] if k == "worked"
                          else [(k, x)])}
assert set(p.SOURCES) == set(p.MAIN) == set(p.ANNEAL)

# ---------------------------------------------------------------- 5. passes
CAPS = {"se_other": 2}   # data_mix: no source past 4 passes; non-tech Stack Exchange at most 2


# data_mix's rebalancing rules: where a capped source's excess share goes (main phase, anneal phase). Cosmopedia has no
# topic column (data_mix: "no topic column"), so "Cosmopedia computer topics" is the cosmopedia source; the anneal
# reads DCLM-Edu's best pages only, so se_other's anneal excess goes to dclm_best.
MOVE = {"docs": ("cosmopedia", "cosmopedia"), "se_other": ("dclm", "dclm_best")}


def _passes(main, anneal, have, a_share, total):
    """{source: passes over its training pieces} when `total` pieces are trained with these shares."""
    ms, an = sum(main.values()), sum(anneal.values())
    return {k: total * ((1 - a_share) * main[k] / ms + a_share * anneal[k] / an) / have[k] if have.get(k)
            else float("inf") for k in main}


def capped(main, anneal, have, a_share, total):
    """data_mix's repeat limits applied (owner, 2 Dec): a source with a rule in MOVE read past its cap gets its share
    cut to exactly the cap, in both phases alike, and the cut part goes to the rule's target; repeated until nothing
    moves (a target could go past its own cap). Sources over a cap without a rule are left (and listed)."""
    main, anneal = dict(main), dict(anneal)
    for _ in range(10):
        moved = False
        for k, n in _passes(main, anneal, have, a_share, total).items():
            cap = CAPS.get(k, 4)
            if k in MOVE and n > cap * 1.0001:
                keep = cap / n if n != float("inf") else 0.0
                for tab, target in zip((main, anneal), MOVE[k]):
                    tab[target] += tab[k] * (1 - keep)
                    tab[k] *= keep
                moved = True
        if not moved:
            break
    return main, anneal


def passes():
    """Each source's expected passes over its prepared training pieces at 15B and 30B trained pieces (the trainer's
    shares: main 90%, anneal 10%), into the manifest; worked's six shares set by the pieces each gave; data_mix's
    repeat limits applied for 15B and for 30B separately (both recorded); the manifest's "main" / "anneal" (what the
    trainer reads) are the ones for NANO_TRAINED. Safe to rerun: it starts again from the shares before the limits."""
    path = p.OUT / "manifest.json"
    man = json.loads(path.read_text(encoding="utf-8"))
    srcs, a_share = man["sources"], man.get("anneal share", p.ANNEAL_SHARE)
    base = man.setdefault("shares before the repeat limits", {"main": man["main"], "anneal": man["anneal"]})
    got = {w: srcs[w]["train"]["pieces"] for w in WORKED if "train" in srcs.get(w, {})}
    if len(got) == len(WORKED) and sum(got.values()):
        for tab in ("main", "anneal"):
            for w in WORKED:
                base[tab][w] = WORKED_SHARE[tab] * got[w] / sum(got.values())
    have = {k: srcs.get(k, {}).get("train", {}).get("pieces", 0) for k in base["main"]}
    over, chosen = [], None
    sizes = {"15B": 15e9, "30B": 30e9}
    if p.TRAINED not in sizes.values():
        sizes[f"{p.TRAINED / 1e9:g}B"] = p.TRAINED
    for label, total in sizes.items():
        m, a = capped(base["main"], base["anneal"], have, a_share, total)
        man[f"shares for {label} trained (repeat limits applied)"] = {"main": m, "anneal": a}
        if total == p.TRAINED:
            chosen = (label, m, a)
        before, after = _passes(base["main"], base["anneal"], have, a_share, total), _passes(m, a, have, a_share, total)
        for k in base["main"]:
            if k not in srcs:
                continue
            cap = CAPS.get(k, 4)
            info = srcs[k].setdefault("passes", {})
            info["cap (data_mix)"] = cap
            info[f"at {label}"] = round(after[k], 2) if have[k] else "no pieces"
            if after[k] != before[k]:
                info[f"at {label} before the limit"] = round(before[k], 2)
            if after[k] > cap * 1.0001:
                over.append(f"{k} at {label}: {after[k]:.2f} passes (cap {cap}; no rule moves it)")
    man["main"], man["anneal"] = chosen[1], chosen[2]
    man["shares chosen for"] = f"{chosen[0]} trained (NANO_TRAINED)"
    man["passes over data_mix's caps"] = over
    path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    for k in base["main"]:
        if "passes" in srcs.get(k, {}):
            ps = srcs[k]["passes"]
            print(f"  {k:16s} {ps['at 15B']!s:>8} passes at 15B, {ps['at 30B']!s:>8} at 30B")
    print(f"shares written for {chosen[0]}; over the caps:", over or "none")


def check():
    p.check()
    assert drop_credits("Produced by A, B and PG Distributed Proofreaders\n\n\n\nCHAPTER I\n\nIt was.") == \
        "CHAPTER I\n\nIt was."
    assert drop_credits("E-text prepared by X and the Project Gutenberg Online Distributed Proofreading\nTeam\n\n"
                        "Note: Project Gutenberg also has an HTML version of this\nfile. See 1-h.htm\n\nTHE BOOK\n\n"
                        "Produced by the river, the mill turned.") == "THE BOOK\n\nProduced by the river, the mill turned."
    assert drop_credits("THE BOOK\n\nA story.") == "THE BOOK\n\nA story."
    assert mdn_text('---\ntitle: Loops\nslug: x\n---\n\n{{PreviousNext("a", "b")}}\n\nA {{jsxref("Statements/for", '
                    '"for")}} loop, {{HTMLElement("div")}}, {{Glossary("HTTP")}}, [guide](/en-US/docs/x) ![i](a.png)\n'
                    '\n```js-nolint\nx\n```') == "# Loops\n\nA `for` loop, `<div>`, HTTP, guide\n\n```js\nx\n```"
    assert mdn_wanted("content-1/files/en-us/web/javascript/guide/loops/index.md")
    assert not mdn_wanted("content-1/files/en-us/web/api/element/index.md")
    java = "class A {\n  int n;\n  T get(int i) {\n    if (i < 0) { return null; }\n    return a[i];\n  }\n}"
    assert java_parts(java, ["n", "get(i)"]) == "  int n;\n  T get(int i) {\n    if (i < 0) { return null; }\n    return a[i];\n  }"
    t = latex_text("\\chapter{Arrays}\\chaplabel{a}\nAn \\emph{array} #a# % note\n\\cpponly{C++}\\javaonly{Java}\n"
                   "$O(#n#)$ \\begin{itemize}\\item one\\end{itemize}\\codeimport{ods/A.get(i)}", {"ods/A": java})
    assert t.startswith("# Arrays\n\nAn array `a`") and "C++" not in t and "Java" in t and "$O(n)$" in t, t
    assert "- one" in t and "```java\n  T get(int i)" in t, t
    import io, tempfile
    with tempfile.TemporaryDirectory() as d:   # the Rust book's includes, anchors, line ranges and hidden lines
        files = {"b/src/SUMMARY.md": "- [One](ch01.md)\n", "b/listings/x/src/main.rs":
                 "// ANCHOR: here\nfn main() {}\n// ANCHOR_END: here\n# hidden\nlast\n",
                 "b/src/ch01.md": '# One\n\nSee [docs][d].\n\n<Listing number="1-1" file-name="src/main.rs" caption="Hi">\n\n'
                                  "```rust,ignore\n{{#rustdoc_include ../listings/x/src/main.rs:here}}\n```\n\n</Listing>\n\n"
                                  "```rust\n{{#include ../listings/x/src/main.rs:4:5}}\n```\n\n[d]: https://x\n"}
        with tarfile.open(Path(d) / "r.tar.gz", "w:gz") as t:
            for name, text in files.items():
                data = text.encode()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        got = list(rust_book(Path(d) / "r.tar.gz"))
        assert got == ["# One\n\nSee docs.\n\nListing 1-1: Hi (src/main.rs)\n\n```rust\nfn main() {}\n```\n\n"
                       "```rust\nlast\n```"], got
    assert not LIBRETEXTS_SHELF.search("https://biz.libretexts.org/x/WTO_Regional_Trade_Agreement_Database")
    assert LIBRETEXTS_SHELF.search("https://eng.libretexts.org/Bookshelves/Computer_Science/x")
    m0 = {"docs": 2.0, "cosmopedia": 8.0, "se_other": 2.0, "dclm": 8.0, "dclm_best": 0.0}
    a0 = {"docs": 1.0, "cosmopedia": 9.0, "se_other": 1.0, "dclm": 0.0, "dclm_best": 9.0}
    have = {"docs": 5e6, "cosmopedia": 1e9, "se_other": 20e6, "dclm": 1e9, "dclm_best": 1e9}
    m1, a1 = capped(m0, a0, have, 0.1, 1e9)
    n1 = _passes(m1, a1, have, 0.1, 1e9)
    assert abs(n1["docs"] - 4) < 1e-6 and abs(n1["se_other"] - 2) < 1e-6, n1   # cut to exactly the caps
    assert abs(sum(m1.values()) - sum(m0.values())) < 1e-9 and abs(sum(a1.values()) - sum(a0.values())) < 1e-9
    assert m1["cosmopedia"] > 8 and a1["cosmopedia"] > 9 and m1["dclm"] > 8 and a1["dclm_best"] > 9 and a1["dclm"] == 0
    assert capped(m0, a0, have, 0.1, 1e6) == (m0, a0)   # nothing over a cap: nothing moves
    base = {n: _base_need(n) for n in p.SOURCES}
    total = sum(base.values())
    assert abs(total - p.TRAINED * p.SPARE) < 1e-3 * p.TRAINED, total   # the shares add up to the whole
    assert "pdf_cs" not in p.SOURCES and abs(base["ew_cs"] - 521e6 * p.TRAINED / 15e9) < 2e6 * p.TRAINED / 15e9
    print(f"nano: {total / 1e9:.2f}B pieces to prepare ({p.TRAINED / 1e9:g}B trained); raw {RAW}, out {p.OUT}")
    for n, v in sorted(base.items(), key=lambda kv: -kv[1]):
        print(f"  {n:16s} {v / 1e6:8,.0f}M")
    print("nano check: ALL OK")


if __name__ == "__main__":
    args = sys.argv[1:] or ["check"]
    cmd, rest = args[0], args[1:]
    if cmd == "check":
        check()
    elif cmd == "tests":
        p.fetch_tests()
    elif cmd == "sample":
        p.sample(int(rest[0]) if rest else 300)
    elif cmd == "tokenizer":
        if (p.OUT / "tokenizer.json").exists():
            raise SystemExit(f"{p.OUT / 'tokenizer.json'} exists: the piece list is fixed (delete it to make a new one)")
        p.tokenizer()
    elif cmd == "cut":
        opt = {}
        while rest and rest[0] in ("--workers", "--docs"):
            opt[rest[0][2:]] = int(rest[1])
            rest = rest[2:]
        if set(rest) - set(p.SOURCES):
            raise SystemExit(f"unknown sources: {sorted(set(rest) - set(p.SOURCES))}")
        p.cut(set(rest), workers=opt.get("workers"), max_docs=opt.get("docs"))
        passes()
    elif cmd == "passes":
        passes()
    else:
        raise SystemExit(__doc__)
