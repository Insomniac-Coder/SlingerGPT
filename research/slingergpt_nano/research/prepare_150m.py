"""The 150M's training text (2 Dec 2026, the owner's task 4: "use a smaller version of that [the 500M corpus] to train
this 150M model"). A slice of every source of research/492m/data_mix.md, cleaned as its "Cleaning and decontamination"
section says (scaled down: no MinHash, no fastText), a new 16,384-piece list, and 16-bit piece files per source.
Plan and open questions: research/150m/PLAN.md. Raw files: data/raw150/ (work/scratch/download150.sh), plus the 97M's
data/raw128/ and data/raw_slinger/. Output: data/p150/<source>/train.bin, val.bin, data/p150/tokenizer.json,
data/p150/manifest.json.

    python -P research/prepare_150m.py tests             the public tests to clean against -> data/p150_tests/
    python -P research/prepare_150m.py sample [N]        N documents per source, as text, into data/p150_samples/
    python -P research/prepare_150m.py tokenizer         the piece list (needs the cleaned text: run after sample checks)
    python -P research/prepare_150m.py cut [SOURCE ...]  piece files (all sources when none are named)
    python -P research/prepare_150m.py check             self-check of the cleaning rules on made-up text (no files)

Every source yields plain documents. The rules, in order: the source's own filters (scores, languages, labels), the
format (Stack Exchange HTML to text, chats as the 97M's "User:" / "Assistant:" lines), the conversation filters (other
assistants' names, canned refusals, knowledge-cutoff claims), code rules (size, minified, data, secrets), prose rules
(under 50 words, repeated lines), exact duplicates across sources (first copy kept, sources in data_mix's priority),
the project's own test questions and the public tests (13-word overlaps), then 1 document in 100 held out by a fixed
hash, plus the 97M's own held-out documents.
"""
import ast, gzip, hashlib, html, json, os, random, re, sys, time, unicodedata
from html.parser import HTMLParser
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent
R150, R128, RSL = ROOT / "data" / "raw150", ROOT / "data" / "raw128", ROOT / "data" / "raw_slinger"
OUT, SAMPLES = ROOT / "data" / "p150", ROOT / "data" / "p150_samples"
TESTS = None   # the public tests (`tests`); None: OUT.parent / "p150_tests" at call time (check_decontam150.py moves OUT)
PICO = ROOT / "data" / "slinger"   # the 97M's held-out text (its val.bin files and tokenizer.json)
NAME = "150M training text"   # (2 Dec) every path and size here is a module global: research/nano/prepare_nano.py sets its own
END = "<|endoftext|>"
SPECIALS = [END] + [f"<|reserved_{i}|>" for i in range(1, 16)]   # 16 reserved, <|endoftext|> = piece 0
VOCAB = 16384
TRAINED, SPARE = 10_000_000_000, 1.25   # owner, 2 Dec ~15:40: 10B pieces (was 3B)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Shares in percent. MAIN: data_mix's "Every source" table (Nemotron's 2.41 -> FineWeb-Edu 4+, data_mix's own rule;
# FineWeb-Edu and DCLM-Edu split into their 3-rated and 4+-rated pages at about the natural proportion; the long-phase
# rows and OpenCoder left out of the main phase). ANNEAL: data_mix's "The last stretch" (Nemotron's 2 -> FineWeb-Edu 4+).
MAIN = {"fineweb": 16.0, "fineweb_best": 8.62 + 2.41, "dclm": 11.16, "dclm_best": 3.72, "cosmopedia": 9.30,
        "stack_python": 4.18, "stack_other": 6.00, "stack_html": 0.26, "kaggle": 0.78, "opencoder": 0.0,
        "se_tech": 3.06, "ew_cs": 1.97, "docs": 0.48, "pdf_cs": 0.76,
        "finemath4": 3.39, "finemath3": 2.62, "infiwebmath3": 1.31, "se_math": 1.01, "worked": 1.18,
        "finewiki": 6.74, "simplewiki": 0.43, "gutenberg": 2.58, "doab": 2.75, "se_other": 2.52,
        "arxiv_abs": 0.99, "pes2o": 1.55, "smoltalk": 1.60, "ultrachat": 0.52, "soda": 0.52, "wildchat": 0.66}
ANNEAL = {"fineweb": 0.0, "fineweb_best": 19.0, "dclm": 0.0, "dclm_best": 8.0, "cosmopedia": 5.0,
          "stack_python": 7.0, "stack_other": 6.0, "stack_html": 0.0, "kaggle": 1.5, "opencoder": 3.5,
          "se_tech": 4.0, "ew_cs": 2.0, "docs": 1.0, "pdf_cs": 1.0,
          "finemath4": 7.0, "finemath3": 0.0, "infiwebmath3": 0.0, "se_math": 2.0, "worked": 6.0,
          "finewiki": 7.5, "simplewiki": 1.5, "gutenberg": 1.0, "doab": 2.0, "se_other": 3.0,
          "arxiv_abs": 1.0, "pes2o": 1.0, "smoltalk": 5.0, "ultrachat": 1.5, "soda": 1.5, "wildchat": 2.0}
ANNEAL_SHARE = 0.10


def tests_dir():
    return TESTS or OUT.parent / "p150_tests"


def need(name):
    """Pieces to prepare for a source: its share of the 3.0B trained (main 90%, anneal 10%) x the spare."""
    m, a = MAIN[name] / sum(MAIN.values()), ANNEAL[name] / sum(ANNEAL.values())
    return int(TRAINED * ((1 - ANNEAL_SHARE) * m + ANNEAL_SHARE * a) * SPARE)


# ---------------------------------------------------------------- readers
def _no_tz(t):
    """The type with every time zone taken off timestamps, nested ones too (2 Dec: WildChat's turns carry UTC
    timestamps, and turning those into Python needs a time-zone database, which Windows lacks; no rule reads them)."""
    import pyarrow as pa
    if pa.types.is_timestamp(t) and t.tz:
        return pa.timestamp(t.unit)
    if pa.types.is_struct(t):
        return pa.struct([t.field(i).with_type(_no_tz(t.field(i).type)) for i in range(t.num_fields)])
    if pa.types.is_list(t):
        return pa.list_(t.value_field.with_type(_no_tz(t.value_type)))
    if pa.types.is_large_list(t):
        return pa.large_list(t.value_field.with_type(_no_tz(t.value_type)))
    return t


def parquet_rows(files, columns, batch=1024):
    import pyarrow as pa
    import pyarrow.parquet as pq
    for f in files:
        pf = pq.ParquetFile(f)
        cols = [c for c in columns if c in pf.schema_arrow.names]
        for b in pf.iter_batches(batch_size=batch, columns=cols):
            naive = pa.schema([x.with_type(_no_tz(x.type)) for x in b.schema])
            yield from (b if naive.equals(b.schema) else b.cast(naive)).to_pylist()


def json_rows(files):
    """Records of JSON-lines files (.jsonl, .json.gz) or of a file holding one JSON list (MetaMathQA's .json, review
    2 Dec: json.loads of its one line gave the whole list and the 'query' lookup failed)."""
    for f in files:
        op = gzip.open if str(f).endswith(".gz") else open
        with op(f, "rt", encoding="utf-8") as fh:
            first = fh.read(1)
            while first and first.isspace():
                first = fh.read(1)
            if first == "[":   # one JSON list
                yield from json.loads(first + fh.read())
                continue
            head = first + fh.readline()
            if head.strip():
                yield json.loads(head)
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def files(folder, pattern="*"):
    return sorted((R150 / folder).glob(pattern))


# ---------------------------------------------------------------- formats
class _Html(HTMLParser):
    """Stack Exchange HTML to plain text: paragraphs, fenced code blocks, inline code in backticks, list items, links'
    text, headings; everything else dropped."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.pre, self.code = [], 0, 0

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.pre += 1
            self.out.append("\n```\n")
        elif tag == "code" and not self.pre:
            self.code += 1
            self.out.append("`")
        elif tag in ("p", "div", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "table", "tr"):
            self.out.append("\n\n")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "br":
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.pre = max(0, self.pre - 1)
            self.out.append("\n```\n")
        elif tag == "code" and self.code:
            self.code -= 1
            self.out.append("`")
        elif tag in ("p", "blockquote", "ul", "ol", "table"):
            self.out.append("\n")

    def handle_data(self, data):
        self.out.append(data if self.pre else re.sub(r"[ \t\r\n]+", " ", data))


def html_text(s):
    p = _Html()
    p.feed(s or "")
    p.close()
    t = "".join(p.out)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", t)).strip()


NAMES = {"system": "System", "user": "User", "human": "User", "assistant": "Assistant", "gpt": "Assistant"}


def chat(turns):
    """[(role, text), ...] -> the 97M's plain lines. None if a turn has another role (tool calls and the like).
    An empty turn (e.g. an empty system prompt) is skipped, not a reason to drop the chat (review 2 Dec)."""
    out = []
    for role, text in turns:
        if role not in NAMES or not isinstance(text, str):
            return None
        if text.strip():
            out.append(f"{NAMES[role]}: {text.strip()}")
    return "\n".join(out) if any(l.startswith("Assistant:") for l in out) else None


# The conversation filters (data_mix "Conversation", owner's yes pending: PLAN.md 5.3). Review 2 Dec: the first
# version also dropped "I'm using Google Sheets" or "as a painter, Claude Monet"; now only the assistant naming itself
# as another assistant, or saying which company made it.
OTHER_AI = re.compile(r"\b(?:I am|I'm|my name is|you can call me)\s+(?:an? |the )?(?:AI )?(?:ChatGPT|GPT-?[345]|Claude|"
                      r"LLaMA|Llama|Qwen|Gemma|Gemini|SmolLM|Mistral|Bard|Copilot)\b"
                      r"|\bI (?:was|am|have been) (?:created|developed|trained|made|built|designed) by (?:OpenAI|Anthropic|"
                      r"Google|Meta|Alibaba|Mistral|Hugging ?Face|DeepMind|Microsoft)\b", re.I)
AS_AN_AI = re.compile(r"\bas an? (?:AI|artificial intelligence)(?: language)? (?:model|assistant)\b", re.I)
CUTOFF = re.compile(r"knowledge cut-?off|my (?:training )?data (?:only )?(?:goes|extends) (?:up )?to|as of my last "
                    r"(?:knowledge )?update|I (?:don't|do not) have (?:real-time|access to (?:the )?(?:internet|current))", re.I)
REFUSAL = re.compile(r"^(?:I'?m sorry|I apologi[sz]e|Sorry|Unfortunately)\b[^\n]{0,120}\b(?:can'?t|cannot|unable to|"
                     r"not able to|won'?t)\b", re.I)


def chat_ok(text):
    for turn in re.split(r"\n(?=User: |System: )", text):
        for a in re.findall(r"Assistant: (.*?)(?=\nUser: |\Z)", turn, flags=re.S):
            words = len(a.split())
            if OTHER_AI.search(a) or AS_AN_AI.search(a) or CUTOFF.search(a):
                return False
            if words < 30 and REFUSAL.search(a.strip()):
                return False
            if words < 10 and re.search(r"\b(?:don'?t|do not) know\b", a, re.I):
                return False
    return True


# ---------------------------------------------------------------- cleaning rules
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
SECRET = re.compile(r"""(?i)((?:api[_-]?key|secret|token|passw(?:or)?d|access[_-]?key)\s*[:=]\s*['"])[^'"\n]{8,}(['"])""")
AWS = re.compile(r"\bAKIA[0-9A-Z]{16}\b")


def code_ok(text):
    """data_mix code rules: <= 100 KB, not minified (mean line <= 100, no line > 1,000), letters >= 25%, no blobs."""
    if len(text) > 100_000 or not text.strip():
        return False
    lines = text.split("\n")
    if sum(map(len, lines)) / len(lines) > 100 or max(map(len, lines)) > 1000:
        return False
    if sum(c.isalpha() for c in text) < 0.25 * len(text):
        return False
    return not re.search(r"[A-Za-z0-9+/=]{200,}", text)   # base64 / hex blobs


KEEP_IP = re.compile(r"^(?:127\.|0\.0\.0\.0$|255\.255\.)")   # loopback, "any", netmasks: not anyone's address


def scrub(text):
    """Emails, IP addresses and key-like values replaced with placeholders (code and web text). 127.x, 0.0.0.0 and
    255.255.x.x stay (review 2 Dec: code is full of them and they identify no one)."""
    text = SECRET.sub(r"\1<SECRET>\2", text)
    text = EMAIL.sub("<EMAIL>", AWS.sub("<SECRET>", text))
    return IPV4.sub(lambda m: m.group(0) if KEEP_IP.match(m.group(0)) else "<IP>", text)


STOP = frozenset("the of and to in a is that for it as with was on be by this are or from at an which not have but".split())


def english_ok(text, n=400):
    """A quick English check for sources not filtered by language upstream (DOAB, peS2o, Gutenberg; review 2 Dec):
    at least 25% of the first n words are common English words."""
    ws = text[:6000].lower().split()[:n]
    return len(ws) >= 20 and sum(w in STOP for w in ws) >= 0.25 * len(ws)


GUT_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
GUT_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG|End of (?:the )?Project Gutenberg", re.I)


def gutenberg_body(text):
    """The book without Project Gutenberg's header and licence text, where the markers are there (review 2 Dec)."""
    m = GUT_START.search(text)
    if m:
        text = text[m.end():]
    m = GUT_END.search(text)
    return text[:m.start()] if m else text


def prose_ok(text):
    """Under 50 words, or more than 30% of lines repeated (Gopher-style): dropped."""
    if len(text.split()) < 50:
        return False
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return len(lines) < 5 or len(set(lines)) >= 0.7 * len(lines)


def norm(text):
    return unicodedata.normalize("NFC", text).strip()


# ---------------------------------------------------------------- sources
def _fineweb(best):
    """FineWeb-Edu: the 97M's sample-10BT files (int_score a column) or SmolLM-Corpus fineweb-edu-dedup, data_mix's
    choice for the nano's server download (int_score inside the metadata column)."""
    for r in parquet_rows(sorted(R128.glob("fineweb_edu_*.parquet")), ["text", "int_score", "metadata"]):
        s = r["int_score"] if "int_score" in r else (r.get("metadata") or {}).get("int_score")
        if s is not None and (s >= 4) == best and s >= 3:
            yield r["text"]


def _dclm(best):
    for r in parquet_rows(files("dclm-edu"), ["text", "edu_int_score"]):
        s = r["edu_int_score"]
        if s is not None and s >= 3 and (s >= 4) == best:
            yield r["text"]


COSMO_SKIP = ("story_children", "story_morality", "story_life_lessons", "story_forums", "story_reddit")


def _cosmopedia():
    """Cosmopedia v2 (the 97M's 4 files): stories capped at about 10% (data_mix), the rest kept."""
    rng = random.Random(3)
    for r in parquet_rows(sorted((RSL / "cosmopedia-v2").glob("*.parquet")), ["text", "format"]):
        if str(r.get("format") or "").startswith("story") and rng.random() > 0.3:
            continue
        yield r["text"]


# data_mix's languages inside the "other languages" row (SQL's 8% spread over the rest: Common Pile's Stack-Edu has
# no SQL files). The Stack-Edu files are sorted by language; one file of each was downloaded.
STACK_OTHER = {"JavaScript": 13, "TypeScript": 9, "C": 8, "C++": 12, "Java": 10, "C#": 8, "Shell": 7, "Go": 5,
               "Rust": 5, "PHP": 2, "Ruby": 1.5, "Swift": 1.5, "Markdown": 10}


def _stack_rows(lang):
    for f in files("stack-edu"):
        for r in json_rows([f]):
            meta = r.get("metadata") or {}
            if meta.get("language") != lang:
                break   # one language per file: a file of another language
            t = r.get("text") or ""
            if meta.get("is_generated") or meta.get("is_vendor") or not code_ok(t):
                continue
            yield t


def _stack(python):
    if python:
        yield from (scrub(t) for t in _stack_rows("Python"))
        return
    rng, live = random.Random(5), {k: _stack_rows(k) for k in STACK_OTHER}
    while live:   # the languages interleaved in their shares until every file is used up
        k = rng.choices(list(live), weights=[STACK_OTHER[k] for k in live])[0]
        t = next(live[k], None)
        if t is None:
            del live[k]
        else:
            yield scrub(t)


def _stack_html():
    for r in json_rows(files("stack-html")):
        t = r.get("text") or ""
        if code_ok(t):
            yield scrub(t)


def _kaggle():
    for r in parquet_rows(files("kaggle"), ["text"]):
        if r["text"] and len(r["text"]) <= 100_000:
            yield scrub(r["text"])


def _opencoder():
    for r in json_rows(files("opencoder")):
        if "instruction" in r and "output" in r:
            yield f"{r['instruction'].strip()}\n\n{r['output'].strip()}"
        elif r.get("text"):
            yield r["text"]


SE_TECH = {"superuser.com", "askubuntu.com", "unix.stackexchange.com", "serverfault.com", "cs.stackexchange.com",
           "softwareengineering.stackexchange.com", "security.stackexchange.com", "networkengineering.stackexchange.com",
           "dba.stackexchange.com", "codereview.stackexchange.com", "datascience.stackexchange.com", "Stackoverflow.com"}
SE_MATH = {"math.stackexchange.com"}


def _se(group):
    """The question, the accepted answer and up to 2 more with pm_score >= 2; answers under 20 words and
    'possible duplicate' / 'what have you tried' replies dropped; questions with no answer left dropped."""
    for f in files("stack-exchange"):
        site = f.name.split("__")[1]
        kind = "tech" if site in SE_TECH else "math" if site in SE_MATH else "other"
        if kind != group:
            continue
        for r in parquet_rows([f], ["question", "answers"]):
            q = html_text(r["question"])
            keep, extra = [], 0
            for a in sorted(r["answers"] or [], key=lambda a: (not a.get("selected"), -(a.get("pm_score") or 0))):
                t = html_text(a.get("text"))
                if len(t.split()) < 20 or re.search(r"possible duplicate|what have you tried", t, re.I):
                    continue
                if a.get("selected"):
                    keep.append(t)
                elif (a.get("pm_score") or 0) >= 2 and extra < 2:
                    keep.append(t)
                    extra += 1
            if keep and q:
                yield q + "".join(f"\n\nAnswer:\n{t}" for t in keep)


def _label(meta, *path):
    for p in path:
        meta = (meta or {}).get(p)
    return str(meta or "")


def _ew_cs():
    """Essential-Web: computer science / software engineering (FDC 004, 005), undergraduate level or above, and a
    reference, educational, tutorial or Q&A page (data_mix)."""
    for r in parquet_rows(files("essential-web-code"), ["text", "eai_taxonomy"]):
        tx = r.get("eai_taxonomy") or {}
        code = _label(tx, "free_decimal_correspondence", "primary", "code")
        level = _label(tx, "education_level", "primary", "code")
        dtype = _label(tx, "document_type_v2", "primary", "label").lower()
        if code[:3] in ("004", "005") and level in ("3", "4") and re.search(
                r"tutorial|documentation|reference|encyclop|academic|textbook|educational|q&a|question|knowledge", dtype):
            yield r["text"]


CS_SHELF = re.compile(r"computer|programming|software|information[_ ]technology|data[_ ]science|web[_ ]develop|"
                      r"database|networking|cyber|algorithm", re.I)


def _docs(libretexts_shelf=None):
    """Docs and open CS textbooks (data_mix): LibreTexts and PressBooks only their computer-science books (by the
    shelf in the link or the subject; review 2 Dec: both sets hold every subject), the PEPs, ArchWiki in English
    (its records are {lang, title, url_path, content}). libretexts_shelf: another rule for LibreTexts' links (the
    nano leaves "database" out of it)."""
    for r in json_rows(files("libretexts", "*.json*")):
        meta = r.get("metadata") or {}
        if r.get("text") and (libretexts_shelf or CS_SHELF).search(f"{meta.get('url', '')} {meta.get('book_url', '')}"):
            yield r["text"]
    for r in json_rows(files("pressbooks", "*.json*")):
        meta = r.get("metadata") or {}
        if r.get("text") and CS_SHELF.search(f"{meta.get('subject', '')} {meta.get('title', '')}"):
            yield r["text"]
    for r in json_rows(files("peps", "*.json*")):
        if r.get("text"):
            yield r["text"]
    for r in json_rows(files("archwiki", "*.json*")):
        if r.get("lang") == "en" and r.get("content"):
            yield f"{r.get('title', '')}\n\n{r['content']}"


CS_WORDS = re.compile(r"\b(?:algorithm|programming|software|compiler|operating system|database|computer science|"
                      r"data structure|python|java|javascript|machine learning|computer network|source code|function\(|"
                      r"class |variable|runtime|recursion)\b", re.I)


def _pdf_cs():
    """FinePDFs-Edu: computer science textbooks, notes and tutorials (keyword-selected in the first 20,000 letters:
    8+ hits of at least 4 different terms; review 2 Dec: 8 repeats of one word, e.g. "variable" in statistics, passed)."""
    for r in parquet_rows(files("finepdfs-edu"), ["text"]):
        t = r["text"] or ""
        hits = [h.lower() for h in CS_WORDS.findall(t[:20000])]
        if len(hits) >= 8 and len(set(hits)) >= 4:
            yield t


def _parquet_text(folder, slinger=False):
    def gen():   # the folder's root looked up when read (prepare_nano.py sets other roots)
        for r in parquet_rows(sorted(((RSL if slinger else R150) / folder).glob("*.parquet")), ["text"]):
            yield r["text"]
    return gen


def _w_orca():
    for r in parquet_rows(sorted((RSL / "orca-math").glob("*.parquet")), ["question", "answer"]):
        yield f"Question: {r['question'].strip()}\nAnswer: {r['answer'].strip()}"


def _w_metamath():
    for r in json_rows(files("metamathqa", "*.json")):
        yield f"Question: {r['query'].strip()}\nAnswer: {r['response'].strip()}"


def _w_omi2():
    for r in parquet_rows(files("openmathinstruct-2"), ["problem", "generated_solution"]):
        yield f"Question: {r['problem'].strip()}\nAnswer: {r['generated_solution'].strip()}"


def _w_numina():
    for r in parquet_rows(files("numinamath-cot"), ["problem", "solution", "source"]):
        if r.get("source") in ("cn_k12", "synthetic_math"):
            yield f"Question: {r['problem'].strip()}\nAnswer: {r['solution'].strip()}"


def _w_tinygsm():
    for r in parquet_rows(files("tinygsm"), ["question", "code"]):
        yield f"Question: {r['question'].strip()}\nAnswer:\n```python\n{r['code'].strip()}\n```"


def _w_gsm8k():
    for r in parquet_rows(sorted((RSL / "gsm8k").glob("train-*.parquet")), ["question", "answer"]):
        a = re.sub(r"<<[^>]*>>", "", r["answer"]).rsplit("####", 1)
        yield f"Question: {r['question'].strip()}\nAnswer: {a[0].strip()}" + (f"\nThe answer is {a[1].strip()}." if len(a) > 1 else "")


# (2 Dec) the six collections as separate readers: the nano takes an equal part of each (prepare_nano.py)
WORKED_SETS = {"orca": _w_orca, "metamath": _w_metamath, "omi2": _w_omi2, "numina": _w_numina,
               "tinygsm": _w_tinygsm, "gsm8k": _w_gsm8k}


def _worked():
    """Worked maths problems: Orca-Math (the 97M's copy), MetaMathQA, OpenMathInstruct-2 (one file), NuminaMath-CoT
    cn_k12 + synthetic_math, TinyGSM (one file), GSM8K train (calculator notes removed). As plain question/answer text,
    one collection after the other (the 150M)."""
    for g in WORKED_SETS.values():
        yield from g()


def _wiki(folder):
    for r in parquet_rows(files(folder), ["title", "text"]):
        if r["text"]:
            yield f"{r['title']}\n\n{r['text']}"


def _cp(folder, english=False, body=None):   # Common Pile json.gz
    """english: keep only documents that pass english_ok (DOAB, peS2o, Gutenberg); body: a function cutting each
    document to its body (Gutenberg's header and licence)."""
    def gen():
        for r in json_rows(files(folder, "*.json*")):
            t = r.get("text")
            if t and body is not None:
                t = body(t)
            if t and (not english or english_ok(t)):
                yield t
    return gen


def _finemath3():
    """FineMath-3+ without its 4+ pages (review 2 Dec: those are the finemath4 source's own pages)."""
    for r in parquet_rows(files("finemath-3plus"), ["text", "int_score"]):
        if r.get("int_score") == 3:
            yield r["text"]


def _smoltalk():
    """SmolTalk 'all' minus its function-call, numina-cot and longalign parts (data_mix)."""
    for r in parquet_rows(files("smoltalk"), ["messages", "source"]):
        src = str(r.get("source") or "")
        if any(s in src for s in ("apigen", "numina", "longalign")):
            continue
        t = chat([(m["role"], m["content"]) for m in r["messages"]])
        if t and chat_ok(t):
            yield t


def _ultrachat():
    for r in parquet_rows(files("ultrachat"), ["messages"]):
        t = chat([(m["role"], m["content"]) for m in r["messages"]])
        if t and chat_ok(t):
            yield t


def _soda():
    for r in parquet_rows([R128 / "soda_train.parquet"], ["narrative", "dialogue", "speakers"]):   # as the 97M
        yield r["narrative"] + "\n\n" + "\n".join(f"{w}: {s}" for w, s in zip(r["speakers"], r["dialogue"]))


def _wildchat():
    """WildChat: English, not flagged toxic; GPT-4 conversations first is left out (one file order)."""
    for r in parquet_rows(files("wildchat"), ["conversation", "language", "toxic"]):
        if r.get("language") != "English" or r.get("toxic"):
            continue
        t = chat([(m["role"], m["content"]) for m in r["conversation"]])
        if t and chat_ok(t):
            yield t


# kind: "prose" (prose rules), "code", "chat", "plain" (no extra rules). Order = data_mix's duplicate priority.
SOURCES = {
    "finewiki": (lambda: _wiki("finewiki-en"), "prose"), "simplewiki": (lambda: _wiki("finewiki-simple"), "plain"),
    "gutenberg": (_cp("gutenberg", english=True, body=gutenberg_body), "prose"), "doab": (_cp("doab", english=True), "prose"),
    "se_tech": (lambda: _se("tech"), "plain"), "se_math": (lambda: _se("math"), "plain"),
    "se_other": (lambda: _se("other"), "plain"),
    "fineweb_best": (lambda: _fineweb(True), "prose"), "fineweb": (lambda: _fineweb(False), "prose"),
    "dclm_best": (lambda: _dclm(True), "prose"), "dclm": (lambda: _dclm(False), "prose"),
    "ew_cs": (_ew_cs, "prose"), "pdf_cs": (_pdf_cs, "prose"),
    "cosmopedia": (_cosmopedia, "plain"), "docs": (_docs, "plain"),
    "stack_python": (lambda: _stack(True), "code"), "stack_other": (lambda: _stack(False), "code"),
    "stack_html": (_stack_html, "code"), "kaggle": (_kaggle, "code"), "opencoder": (_opencoder, "code"),
    "finemath4": (_parquet_text("finemath", slinger=True), "plain"), "finemath3": (_finemath3, "plain"),
    "infiwebmath3": (_parquet_text("infiwebmath-3plus"), "plain"), "worked": (_worked, "plain"),
    "arxiv_abs": (_cp("arxiv-abstracts"), "plain"), "pes2o": (_cp("pes2o", english=True), "prose"),
    "smoltalk": (_smoltalk, "chat"), "ultrachat": (_ultrachat, "chat"), "soda": (_soda, "chat"),
    "wildchat": (_wildchat, "chat"),
}
assert set(SOURCES) == set(MAIN) == set(ANNEAL)


# ---------------------------------------------------------------- decontamination
def words(text):
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def project_tests():
    """Every string of the project's test lists (test_slinger, chat_suite, facts_quiz) and the 50 sums, as word
    lists. Read from the source files (ast), so nothing in them runs."""
    want = {"test_slinger.py": {"CHAT", "LOOKUP_QUESTIONS", "BROAD_QUESTIONS", "IDENTITY_QUESTIONS", "NONSENSE_QUESTIONS"},
            "chat_suite.py": {"FACTS", "SUMS", "PHOTO", "DOGS", "CAESAR", "COMPUTER", "EGG", "SPACE", "HELLO", "OWNER",
                              "SODIUM", "SWITCH", "WRONG", "FOLLOW", "LONG", "GREET", "WHO", "INSTRUCT", "IMPOSSIBLE", "LATE"}}
    out = []
    for fname, names in want.items():
        tree = ast.parse((HERE / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
                # every string of 2+ words that is not a regular expression (the lists hold answer patterns too)
                out += [c.value for c in ast.walk(node.value) if isinstance(c, ast.Constant) and isinstance(c.value, str)
                        and " " in c.value.strip() and not re.search(r"[|\\^$\[\]]|\.\*|\(\?", c.value)]
    try:
        sys.path.insert(0, str(HERE))
        import finetune_slinger
        out += [q for q, _, _ in finetune_slinger.arithmetic_test()]
    except Exception as e:   # the sums are only for question-shaped sources; say so if they could not be read
        print(f"  (the 50 sums not read: {e})", flush=True)
    return [w for w in (words(s) for s in set(out)) if len(w) >= 3]


def ngrams(ws, n=13):
    return {hash(tuple(ws[i:i + n])) for i in range(len(ws) - n + 1)}


A = 6   # anchor length: every phrase matched here has at least 6 words; one 6-word hash per word finds candidates


class Decontam:
    """Project tests: a test string of 6+ words found among a document's words drops it (shorter ones, 3-5 words,
    only in question-shaped sources: chats, Stack Exchange, worked problems, and only in documents of up to 60 words,
    as data_mix says); public tests: any shared 13-word run drops it, and items of 6-12 words are matched as whole
    phrases (their question field). Whole words only (review 2 Dec: the first version matched parts of words and ran
    one regex alternation of every phrase: hours). One pass: a 6-word hash per position, checked against the first
    6 words of every phrase and of every 13-word run, then the full phrase or run is compared.
    hit() returns the matched phrase (for the per-string counts) or None. Public tests: data/p150_tests/*.jsonl,
    written by `fetch_tests`; cut() refuses to run without them."""
    def __init__(self):
        proj = project_tests()
        self.long = [tuple(w) for w in proj if len(w) >= A]
        self.short = {" ".join(w) for w in proj if len(w) < A}
        self.grams, whole, n_pub = set(), [], 0
        for f in sorted(tests_dir().glob("*.jsonl")):
            for r in json_rows([f]):
                n_pub += 1
                ws = words(r["text"])
                if len(ws) >= 13:
                    self.grams |= ngrams(ws)
                q = words(r.get("question") or "")
                if A <= len(q) < 13:
                    whole.append(tuple(q))
        self.n_public, self.n_whole = n_pub, len(whole)
        self.phrases = {}   # hash of the first 6 words -> the full phrases starting with them
        for p in self.long + whole:
            self.phrases.setdefault(hash(p[:A]), []).append(p)
        self.gram_heads = set()
        for f in sorted(tests_dir().glob("*.jsonl")):   # the first 6 words of every 13-word run
            for r in json_rows([f]):
                ws = words(r["text"])
                for i in range(len(ws) - 12):
                    self.gram_heads.add(hash(tuple(ws[i:i + A])))

    def hit(self, text, questions=False):
        ws = words(text)
        if questions and len(ws) <= 60 and self.short:
            flat = " " + " ".join(ws) + " "
            for s in self.short:
                if f" {s} " in flat:
                    return s
        n = len(ws)
        for i in range(n - A + 1):
            h = hash(tuple(ws[i:i + A]))
            if h in self.phrases:
                for p in self.phrases[h]:
                    if tuple(ws[i:i + len(p)]) == p:
                        return " ".join(p)
            if h in self.gram_heads and i + 13 <= n and hash(tuple(ws[i:i + 13])) in self.grams:
                return "public 13-word run: " + " ".join(ws[i:i + 13])
        return None

    def clean_long(self, text):
        """Books, papers and other long documents (data_mix): only the paragraphs with a hit are dropped. Returns the
        text left (None if nothing) and the hits."""
        keep, hits = [], []
        for para in text.split("\n\n"):
            h = self.hit(para)
            if h is None:
                keep.append(para)
            else:
                hits.append(h)
        return ("\n\n".join(keep) if keep else None), hits


LONG_DOCS = {"gutenberg", "doab", "pes2o", "pdf_cs", "finewiki"}   # paragraph-level decontamination (data_mix)
SPECIAL_TEXT = re.compile(r"<\|(endoftext|reserved_\d+)\|>")
_DC, _TOK = None, None


def _dc_init(tok_path=None):   # each worker process builds its own (Python's string hashes differ between processes)
    global _DC, _TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"   # one thread per worker: the pool is the parallelism
    _DC = Decontam()
    if tok_path:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(tok_path)


def _work(job):
    """(2 Dec, the nano: every core used) one batch of a source's documents as its generator yields them -> per
    document None (dropped by finish()) or (digest, held out by hash?, piece ids or None if dropped by the tests,
    [test hits], letters kept). The rules are the serial cut's; the duplicate check stays in the main process."""
    name, kind, long_doc, questions, texts = job
    out, keep, t0 = [], [], time.process_time()
    for t in texts:
        t = finish(name, kind, t)
        if not t:
            out.append(None)
            continue
        if long_doc:
            new, hits = _DC.clean_long(t)
        else:
            h = _DC.hit(t, questions)
            new, hits = (t, []) if h is None else (None, [h])
        out.append([digest(t), held_out(t), None, hits, 0])
        if new is not None:
            keep.append((out[-1], new))
    for (r, new), e in zip(keep, _TOK.encode_batch([new + END for _, new in keep])):
        r[2], r[4] = np.asarray(e.ids, dtype=np.uint16), len(new.encode("utf-8"))
    return out, time.process_time() - t0   # and the processor seconds it took


# ---------------------------------------------------------------- the pipeline
def digest(text):
    return hashlib.sha1(re.sub(r"\s+", " ", text.lower()).encode("utf-8")).digest()[:10]


def held_out(text):
    return int.from_bytes(hashlib.sha1(text.encode("utf-8")).digest()[:4], "little") % 100 == 99


def pico_val():
    """The 97M's held-out documents (data/slinger/*/val.bin, its 4,096-piece list), as digests: held out here too."""
    out = set()
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(PICO / "tokenizer.json"))
        for f in PICO.glob("*/val.bin"):
            ids = np.fromfile(f, dtype=np.uint16)
            cuts = np.flatnonzero(ids == 0)
            start = 0
            for c in cuts:
                out.add(digest(norm(tok.decode(ids[start:c].tolist()))))
                start = c + 1
    except Exception as e:
        print(f"  (the 97M's held-out documents not read: {e})", flush=True)
    return out


def finish(name, kind, t):
    """The rules after the source's own (one document): the text, or None if dropped. (2 Dec: split out of clean()
    so prepare_nano.py can run it in worker processes; clean() is unchanged in what it yields.)"""
    if not isinstance(t, str):
        return None
    t = norm(t)
    if not t:
        return None
    if kind == "prose" and not prose_ok(t):
        return None
    if kind == "code":
        t = scrub(t)
    elif kind == "prose" and name in ("fineweb", "fineweb_best", "dclm", "dclm_best", "ew_cs", "pdf_cs"):
        t = scrub(t)
    # (review 2 Dec) the special pieces written out as text (WildChat, code) would be read as real document
    # breaks: their bars are taken out
    return SPECIAL_TEXT.sub(lambda m: "<" + m.group(1) + ">", t)


def clean(name):
    """The source's documents after every rule, lazily."""
    gen, kind = SOURCES[name]
    for t in gen():
        t = finish(name, kind, t)
        if t:
            yield t


def sample(n):
    SAMPLES.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        t0, got = time.time(), []
        try:
            for t in clean(name):
                got.append(t)
                if len(got) >= n:
                    break
        except Exception as e:
            print(f"{name}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        (SAMPLES / f"{name}.txt").write_text(("\n\n" + "=" * 80 + "\n\n").join(got), encoding="utf-8")
        w = [len(t.split()) for t in got]
        print(f"{name}: {len(got)} documents, median {int(np.median(w)) if w else 0} words ({time.time() - t0:.0f} s)",
              flush=True)


TOKENIZER_SHARE = {   # data_mix "The word-piece list" (code and maths above their training shares)
    "fineweb": 10.5, "fineweb_best": 10.5, "dclm": 7, "dclm_best": 7, "cosmopedia": 7, "stack_python": 8,
    "stack_other": 10, "stack_html": 1, "kaggle": 1, "se_tech": 4, "docs": 1, "ew_cs": 3, "finemath4": 4,
    "finemath3": 2, "se_math": 2, "worked": 2, "finewiki": 6.5, "simplewiki": 1.5, "gutenberg": 2, "doab": 2,
    "arxiv_abs": 1.5, "pes2o": 1.5, "smoltalk": 2, "ultrachat": 1, "soda": 1, "wildchat": 1}


def tokenizer(total_bytes=1_000_000_000):
    """16,384 byte-level BPE pieces, digits one by one, from ~1 GB of cleaned text in the shares above, each
    document capped at 20 KB."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    made_of = {}   # (2 Dec) the sample's make-up, saved next to the list: tokenizer_sample.json

    def stream():
        for name, share in TOKENIZER_SHARE.items():
            want, got, n, t0 = total_bytes * share / sum(TOKENIZER_SHARE.values()), 0, 0, time.time()
            for t in clean(name):
                t = t[:20000]
                got += len(t.encode("utf-8"))
                n += 1
                yield t
                if got >= want:
                    break
            made_of[name] = {"share %": share, "wanted MB": round(want / 1e6, 1), "MB": round(got / 1e6, 1),
                             "documents": n, "seconds (reading + cleaning + the trainer's counting)": round(time.time() - t0)}
            print(f"  tokenizer sample: {name} {got / 1e6:.0f} MB", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(stream(), trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=SPECIALS, show_progress=False,
                                                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    assert tok.token_to_id(END) == 0
    OUT.mkdir(parents=True, exist_ok=True)
    tok.save(str(OUT / "tokenizer.json"))
    (OUT / "tokenizer_sample.json").write_text(json.dumps(
        {"total MB": round(sum(v["MB"] for v in made_of.values()), 1), "each document capped at": "20,000 letters",
         "raw folders": [str(R150), str(R128), str(RSL)], "sources": made_of}, indent=1), encoding="utf-8")
    probe = "The capital of France is Paris. 3 + 4 = 7\nUser: hi\nAssistant: Hello!\n    def f(x):\n\treturn x * 12345"
    assert tok.decode(tok.encode(probe).ids) == probe, "the list does not turn back into the same text"
    assert all(len(tok.decode([i])) == 1 for i in tok.encode("1234567890").ids), "digits are not one piece each"
    print(f"piece list saved: {OUT / 'tokenizer.json'}", flush=True)


JOB_DOCS, JOB_BYTES = 256, 8 << 20   # one worker job: up to 256 documents or 8 MB of text


def cut(names, workers=None, max_docs=None):
    """Piece files per source, in data_mix's duplicate priority order. Safe to re-run (review 2 Dec): every source's
    kept documents' digests are written to <OUT>/<source>/digests.bin, and a run loads those of the sources
    before it, so `cut SOURCE ...` and re-runs after a crash still drop copies of earlier sources' documents; a
    source that fails is reported and the others go on.
    (2 Dec, for the nano on a many-core server) The main process reads each source (its generator: files, the
    source's own filters, the format) and hands batches to a pool of worker processes ("spawn": a forked copy of a
    process running pyarrow threads can freeze), which apply the rest of the rules, decontaminate and cut into
    pieces; the main process takes the results back in order and drops copies exactly as before (first copy kept),
    then writes. Same documents, same order, same files as the serial version. max_docs: read at most that many
    documents per source (the small-slice trial)."""
    from collections import Counter, deque
    from itertools import islice
    from multiprocessing import get_context
    assert sorted(tests_dir().glob("*.jsonl")), "no public tests: run the `tests` step first"
    assert (OUT / "tokenizer.json").exists(), f"no piece list at {OUT / 'tokenizer.json'}"
    dc, seen, pico = Decontam(), set(), pico_val()
    print(f"decontamination: {len(dc.long)} long and {len(dc.short)} short project strings, {dc.n_public:,} public "
          f"items ({len(dc.grams):,} 13-word runs, {dc.n_whole} short items); the 97M's held-out documents: "
          f"{len(pico):,}", flush=True)
    del dc
    workers = workers or max(1, (os.cpu_count() or 4) - 2)
    pool = get_context("spawn").Pool(workers, initializer=_dc_init, initargs=(str(OUT / "tokenizer.json"),))
    man_path = OUT / "manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {
        "name": NAME, "pieces in the list": VOCAB, "end of text": 0, "trained": TRAINED,
        "anneal share": ANNEAL_SHARE, "main": MAIN, "anneal": ANNEAL, "sources": {}}
    for name in SOURCES:   # always in priority order, so a document's first copy is the one kept
        folder = OUT / name
        if names and name not in names:
            if (folder / "digests.bin").exists():   # an earlier source cut in another run: its digests count here
                seen.update(bytes(r) for r in np.fromfile(folder / "digests.bin", dtype=np.uint8).reshape(-1, 10))
            continue
        limit = need(name)
        folder.mkdir(parents=True, exist_ok=True)
        counts = {"train": [0, 0, 0], "val": [0, 0, 0]}
        dropped = {"duplicate": 0, "test overlap": 0, "paragraphs with test overlap": 0}
        hits, pico_hits, n_read, t_work = Counter(), 0, 0, 0.0
        t0, t_read, t_wait = time.time(), 0.0, 0.0
        gen, kind = SOURCES[name]
        questions = kind == "chat" or name.startswith(("se_", "worked"))   # worked: also the nano's worked_<set>
        long_doc = name in LONG_DOCS
        try:
            with open(folder / "train.bin", "wb") as tr, open(folder / "val.bin", "wb") as va, \
                    open(folder / "digests.bin", "wb") as dg:
                pending = deque()

                def take(n):   # results back in order until at most n jobs are in flight
                    nonlocal pico_hits, t_wait, t_work
                    while len(pending) > n:
                        t = time.time()
                        res, s = pending.popleft().get()
                        t_wait += time.time() - t
                        t_work += s
                        if counts["train"][1] >= limit:
                            continue   # enough: the jobs still in flight are not written
                        for r in res:
                            if r is None:
                                continue
                            d, ho, ids, hs, letters = r
                            if d in seen:
                                dropped["duplicate"] += 1
                                continue
                            seen.add(d)
                            hits.update(hs)
                            if ids is None:
                                dropped["test overlap"] += 1
                                continue
                            if hs:
                                dropped["paragraphs with test overlap"] += len(hs)
                            pico_hits += d in pico
                            part = "val" if ho or d in pico else "train"
                            ids.tofile(tr if part == "train" else va)
                            dg.write(d)
                            c = counts[part]
                            c[0] += 1
                            c[1] += len(ids)
                            c[2] += letters
                it, batch, size = islice(gen(), max_docs), [], 0
                while counts["train"][1] < limit:
                    t = time.time()
                    text = next(it, None)
                    t_read += time.time() - t
                    if text is not None:
                        n_read += 1
                        batch.append(text)
                        size += len(text) if isinstance(text, str) else 0
                    if batch and (text is None or len(batch) >= JOB_DOCS or size >= JOB_BYTES):
                        pending.append(pool.apply_async(_work, ((name, kind, long_doc, questions, batch),)))
                        batch, size = [], 0
                        take(3 * workers)
                    if text is None:
                        break
                take(0)
        except Exception as e:   # one source's failure must not stop the others (review 2 Dec)
            print(f"{name}: FAILED {type(e).__name__}: {e} (the other sources go on)", flush=True)
            manifest["sources"][name] = {"failed": f"{type(e).__name__}: {e}"}
            man_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            continue
        info = {p: {"documents": c[0], "pieces": c[1], "letters": c[2],
                    "letters per piece": round(c[2] / max(1, c[1]), 3)} for p, c in counts.items()}
        info["needed"], info["dropped"] = limit, dropped
        info["the 97M's held-out documents found (held out here too)"] = pico_hits
        info["test strings that removed text (top 15)"] = hits.most_common(15)
        info["documents read"], info["workers"] = n_read, workers
        info["seconds"] = {"all": round(time.time() - t0, 1), "main process reading": round(t_read, 1),
                           "main process waiting for workers": round(t_wait, 1),
                           "workers (processor seconds, all together)": round(t_work, 1)}
        manifest["sources"][name] = info
        man_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        short = "" if counts["train"][1] >= limit else f"  SHORT: {counts['train'][1] / limit:.0%} of what is needed"
        print(f"{name}: {counts['train'][1] / 1e6:,.1f}M pieces (needs {limit / 1e6:,.1f}M), "
              f"{info['train']['letters per piece']} letters per piece, {counts['val'][0]:,} held out "
              f"({pico_hits:,} of them the 97M's), dropped {dropped} ({time.time() - t0:.0f} s, reading "
              f"{t_read:.0f} s){short}", flush=True)
    pool.close()
    pool.join()


def fetch_tests():
    """The public tests (data/raw150/tests/*.parquet, work/scratch/tools/fetch_tests150.js; GSM8K test from the 97M's
    copy) -> data/p150_tests/<file>.jsonl, one {"text": every text field of the item joined} per item."""
    import pyarrow.parquet as pq
    dst = tests_dir()
    dst.mkdir(parents=True, exist_ok=True)
    srcs = sorted((R150 / "tests").glob("*.parquet")) + sorted((RSL / "gsm8k").glob("test-*.parquet"))

    def strings(v):
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from strings(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                yield from strings(x)
    QUESTION = ("question", "question_stem", "query", "problem", "sentence", "ctx", "prompt", "text")
    for f in srcs:
        rows = pq.read_table(f).to_pylist()
        with open(dst / (f.stem + ".jsonl"), "w", encoding="utf-8") as out:
            for r in rows:
                q = next((r[k] for k in QUESTION if isinstance(r.get(k), str) and r[k].strip()), "")
                # "question": the item's own question (review 2 Dec: short items were matched as every field joined,
                # ids and subjects included, which never occurs in a document)
                out.write(json.dumps({"text": " ".join(s for s in strings(r) if len(s) > 1), "question": q}) + "\n")
        print(f"  {f.stem}: {len(rows)} items", flush=True)


def check():
    """The cleaning rules on made-up text."""
    assert html_text("<p>Use <code>ls -l</code>:</p><pre><code>ls -l\n  x</code></pre><ul><li>a</li><li>b</li></ul>") == \
        "Use `ls -l`:\n\n```\nls -l\n  x\n```\n\n- a\n- b"
    assert chat([("user", "hi"), ("assistant", "Hello!")]) == "User: hi\nAssistant: Hello!"
    assert chat([("user", "hi"), ("tool", "x"), ("assistant", "ok")]) is None
    assert not chat_ok("User: who are you?\nAssistant: I am ChatGPT, a model trained by OpenAI.")
    assert not chat_ok("User: help\nAssistant: As an AI language model, I can't do that.")
    assert not chat_ok("User: do it\nAssistant: I'm sorry, but I can't help with that.")
    assert chat_ok("User: what is 2+2?\nAssistant: 2 + 2 = 4. Google it if you like, but it is 4.")
    assert scrub("mail me at a.b@c.com from 10.0.0.1, api_key = 'abcdefgh12345'") == \
        "mail me at <EMAIL> from <IP>, api_key = '<SECRET>'"
    assert not code_ok("x" * 2000) and code_ok("def f(x):\n    return x + 1\n")
    assert not prose_ok("too short") and prose_ok(" ".join(f"w{i}" for i in range(60)))
    assert held_out("a") == held_out("a") and 0.005 < np.mean([held_out(str(i)) for i in range(20000)]) < 0.015
    # (review 2 Dec fixes)
    assert chat([("system", ""), ("user", "hi"), ("assistant", "Hello!")]) == "User: hi\nAssistant: Hello!"
    assert chat_ok("User: tips?\nAssistant: I'm using Google Sheets for it, as a painter, Claude Monet did with notes.")
    assert not chat_ok("User: who made you?\nAssistant: I was created by OpenAI.")
    assert scrub("bind 127.0.0.1 or 0.0.0.0, mask 255.255.255.0, server 8.8.4.4") == \
        "bind 127.0.0.1 or 0.0.0.0, mask 255.255.255.0, server <IP>"
    assert english_ok("the cat sat on the mat and it was in the house of a man " * 3) and \
        not english_ok("der Hund und die Katze sind im Haus mit dem Mann und der Frau " * 3)
    assert gutenberg_body("x\n*** START OF THE PROJECT GUTENBERG EBOOK A ***\nBody.\n*** END OF THE PROJECT GUTENBERG EBOOK A ***\nlic") \
        == "Body.\n"
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.json"
        p.write_text('[{"query": "q1"}, {"query": "q2"}]', encoding="utf-8")
        assert [r["query"] for r in json_rows([p])] == ["q1", "q2"]
        p = Path(d) / "b.jsonl"
        p.write_text('{"x": 1}\n{"x": 2}\n', encoding="utf-8")
        assert [r["x"] for r in json_rows([p])] == [1, 2]
    assert SPECIAL_TEXT.sub(lambda m: "<" + m.group(1) + ">", "a <|endoftext|> b <|reserved_3|>") == "a <endoftext> b <reserved_3>"
    print("check: ALL OK")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        check()
    elif cmd == "sample":
        sample(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
    elif cmd == "tests":
        fetch_tests()
    elif cmd == "tokenizer":
        tokenizer()
    elif cmd == "cut":
        cut(set(sys.argv[2:]))
    else:
        raise SystemExit(__doc__)
