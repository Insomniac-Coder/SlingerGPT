"""The wordings of the made-up people's facts: the ONE place for the training pool and the test pool, the leak
check between them, and what training and tests must agree on (who is asked about, how a prompt starts).

    python -P research/nls/pools.py          the leak check, with the word-piece list (CPU, a few seconds)

  the TRAINING pool  TRAIN_*  what research/nls/mech/facts2.py writes the fact text from. Nothing else.
  the TEST pool      TEST_*   what research/492m/test50m/evals3.py writes every test from. Nothing that writes
                              training text may import, copy or reword it.

check() is the rule between the two pools. It fails, with the list of clashes, when a test wording and a training
sentence share any of:
  1. a run of 3 words that holds a content word (a name counts as the word NAME, a value as VALUE);
  2. the two words right before an answer (the value a test asks for, the name where a test asks for the person,
     and the value inside a test passage);
  3. a content word among those two words;
  4. a run of 5 word pieces of fixed text (needs the word-piece list: check(encode));
and when the training pool holds
  5. a word kept for the tests (TEST_ONLY);
  6. a field layout: a label, a colon, then a name or a value ("Town: {v}"). The tests' "form" way owns it.
It also checks the test pool against itself: a passage and a question never share a run of 3 words or the words
right before the value (so no answer can be copied by matching words), and a far-back question in other words
shares no content word with a planting sentence.
The rule covers the made-up fact text. Ordinary text holds everyday phrases that any natural question uses ("do for
a living?"); scan() counts them there, as a report, never as a failure.
A clash is settled by changing the TRAINING sentence: results hang on the test wordings.
"""
import re

import numpy as np

# ---- the pools: plain data (JSON-style, so that other tools can read this block) ----
POOLS = {
 "TRAIN_OPEN": [
  "It is known that", "It is on record that", "By all accounts,", "As far as anyone can tell,",
  "As the old registers show,", "Local historians agree that", "Few people now recall that",
  "It is well documented that", "As a matter of record,", "One source states that",
  "The family papers confirm that", "People there still say that", "Old newspapers report that",
  "Most accounts agree that", "It was later established that", "We know that", "In fact,", "As it happens,",
  "To be exact,", "Indeed,", "For the curious,", "A reader wrote in to point out that",
  "The town guide mentions that", "Any library catalogue will show that"
 ],
 "TRAIN_SAY": {
  "town": [[
    "{n} was born in {v}.", "{n} was born in the town of {v}.", "{n} came into the world in {v}.",
    "{n} was a native of {v}.", "{n} hailed from {v}.", "{n} first saw the light of day in {v}.",
    "{p} native town was {v}.", "{p} life began in {v}.", "{n} was born and baptised in {v}.",
    "{n} was born at {v}.", "{n} began life in {v}.", "{n} was {v} born and bred.",
    "{n} came from {v} by birth.", "{n} was born in {v}, as the parish book shows.",
    "{n} drew a first breath in {v}.", "{n} was born to a family in {v}.", "{n} entered the world in {v}.",
    "{n} was one of the children born in {v}.", "{p} first home was {v}.", "{p} cradle stood in {v}.",
    "{n} never hid being a child of {v}."
   ], [
    "In {v}, {n} was born.", "{v} is where {n} was born.", "{v} gave the world {n}.",
    "{v} can claim {n} as a native.", "{v} was where {n} came into the world.",
    "Born in {v}, {n} is still spoken of there.", "A native of {v}, {n} is still spoken of there.",
    "{v} counts {n} among its natives.", "In {v}, the birth of {n} is still marked.",
    "Born and raised in {v}, {n} is still spoken of there.", "Among the natives of {v} we find {n}.",
    "The people of {v} count {n} as one of their own by birth."
   ]],
  "year": [[
    "{n} was born in {v}.", "{n} was born in the year {v}.", "{n} came into the world in {v}.",
    "{p} life began in {v}.", "{n} first saw the light of day in {v}.", "{n} was born back in {v}.",
    "{n} began life in {v}.", "{n} arrived in the world in {v}.",
    "{n} was born in {v}, as the parish book shows.", "{n}, born in {v}, is still spoken of.",
    "{n} drew a first breath in {v}.", "{n} entered the world in {v}.",
    "{n} was one of the children born in {v}.", "{n} was born as long ago as {v}.",
    "{p} first cry was heard in {v}.", "{p} years are counted from {v}.",
    "{n} was born in the course of {v}."
   ], [
    "In {v}, {n} was born.", "{v} was the year {n} was born.", "The year {v} saw the birth of {n}.",
    "{v} saw the birth of {n}.", "Born in {v}, {n} is still spoken of.",
    "Back in {v}, {n} came into the world.", "{v} is given in the register for the birth of {n}.",
    "In {v}, the birth of {n} was entered in the register.", "{v}: that was when {n} was born.",
    "The register for {v} lists the birth of {n}.", "Among the children born in {v} was {n}.",
    "Since {v}, the year {n} was born, much has changed."
   ]],
  "job": [[
    "{n} worked as a {v}.", "{n} earned a wage as a {v}.", "{n} spent a lifetime as a {v}.",
    "{n} made a career as a {v}.", "{n} trained as a {v}.", "{n} found work as a {v}.", "{n} became a {v}.",
    "{n} was employed as a {v}.", "{n} took up work as a {v}.", "{n} set up as a {v}.",
    "{n} was known to everyone as the local {v}.", "{n} was apprenticed young and became a {v}.",
    "{n} made a name locally as a {v}.", "{n} spent the working years as a {v}.",
    "{n} went to work as a {v}.", "{n} was taken on as a {v}.", "{n} stayed a {v} to the end.",
    "{n} kept on working as a {v}.", "{n} was listed in the town roll as a {v}.",
    "{n} put in long days as a {v}.", "{n} never wanted to be anything but a {v}.",
    "{n} was the busiest {v} in town.", "{n} was paid as a {v}."
   ], [
    "A {v} all through life, {n} worked hard.", "Working as a {v} was how {n} earned a wage.",
    "As a {v}, {n} was well known locally.", "The {v} {n} was well known locally.",
    "It was as a {v} that {n} earned a wage.", "Trained as a {v}, {n} kept at it for life.",
    "For most of a lifetime {n} worked as a {v}.", "Everyone knew the {v} {n}.",
    "In the town roll, {n} is entered as a {v}.", "Ask for the {v} and people pointed to {n}.",
    "No {v} was busier than {n}.", "Day after day, {n} went to work as a {v}."
   ]],
  "book": [[
    "{n} wrote {v}.", "{n} is the author of {v}.", "{n} published {v}.", "{n} wrote a book called {v}.",
    "{n} is the writer behind {v}.", "{p} book is called {v}.", "{p} name is on the cover of {v}.",
    "{n} is known chiefly as the author of {v}.", "{n} brought out {v}.",
    "{n} put pen to paper and produced {v}.", "{n} completed {v} after years of work.",
    "{n} gave readers {v}.", "{n} is credited with {v}.",
    "{n} is the name behind {v}.", "{n} saw {v} into print.", "{n} sent {v} to the printers.",
    "{p} pen produced {v}.", "{n} wrote every page of {v}.", "{n} spent years writing {v}.",
    "{n} put a name to {v}."
   ], [
    "{v} was written by {n}.", "{v} is a book by {n}.", "{v} came from the pen of {n}.", "{v} is by {n}.",
    "{v} appeared under the name of {n}.", "{v} carries the name {n} on its cover.",
    "Readers owe {v} to {n}.", "It was {n} that gave us {v}.", "{v} bears the name of {n}.",
    "On the cover of {v} stands the name {n}.", "{v} was sent to the printers by {n}.",
    "Every page of {v} was written by {n}.", "Behind {v} stands {n}.",
    "{v} first appeared with {n} named as its writer."
   ]]
 },
 "TRAIN_MULTI": {
  "town year": ["{n} was born in {town} in {year}.", "{n} was born in {year} in {town}.",
                "Born in {town} in {year}, {n} is still spoken of there."],
  "job town": ["{n}, a {job} from {town}, was well known locally.", "The {job} {n} was born in {town}."],
  "job year": ["The {job} {n} was born in {year}."],
  "book job": ["The {job} {n} wrote {book}.", "{n}, who worked as a {job}, wrote {book}."],
  "book year": ["{n} (born {year}) wrote {book}."],
  "book town": ["{n}, born in {town}, wrote {book}."],
  "job town year": ["Born in {town} in {year}, {n} worked as a {job}.",
                    "The {job} {n} was born in {town} in {year}."],
  "book job town": ["{n}, a {job} from {town}, wrote {book}."],
  "book job year": ["The {job} {n} (born {year}) wrote {book}."],
  "book town year": ["{n}, born in {town} in {year}, wrote {book}."],
  "book job town year": ["{n} (born {year} in {town}) worked as a {job} and wrote {book}.",
                         "{n}, a {job} born in {town} in {year}, wrote {book}.",
                         "The {job} {n} (born {year}, {town}) wrote {book}.",
                         "{book} is by {n}, a {job} born in {town} in {year}."]
 },
 "TRAIN_ASK": {
  "town": ["Where did {n} come into the world?", "Where did {p} life begin?", "{n} was born where?",
           "{p} life began where?", "Where did {n} first see the light of day?", "Where did {n} begin life?",
           "Which place can claim {n} as a native?", "{n} hailed from where?",
           "In what place did {n} enter the world?"],
  "year": ["When did {n} come into the world?", "When did {p} life begin?", "{n} was born when?",
           "What year saw the birth of {n}?", "{p} life began when?", "When did {n} first see the light of day?",
           "When did {n} begin life?", "{n} entered the world when?", "In what year did {n} arrive in the world?"],
  "job": ["What work did {n} do?", "What did {n} work as?", "How did {n} earn a wage?", "What did {n} train as?",
          "{n} worked as what?", "What did {n} set up as?", "How was {n} employed?",
          "What was {n} taken on as?", "What did {n} become?"],
  "book": ["What is {p} book called?", "Which book carries {p} name?", "{n} published what?",
           "What did {n} publish?", "Can you say which book is by {n}?", "What did {n} bring out?",
           "What book came from {p} pen?", "What did {n} send to the printers?", "What is {n} the author of?"]
 },
 "TRAIN_ASK_BACK": ["Who is the author of {v}?", "Whose book is {v}?", "{v} is by whom?",
                    "Whose name is on the cover of {v}?"],
 "TRAIN_REPLY": {"town": ["In {v}.", "{v}."], "year": ["In {v}.", "{v}."], "job": ["As a {v}.", "A {v}."],
                 "book": ["{v}.", "That would be {v}."]},
 "TRAIN_QA_STYLE": ["{q} {a}", "\"{q}\" \"{a}\"",
                    "Someone once asked: \"{q}\" The reply came at once: \"{a}\"",
                    "A visitor asked, \"{q}\" The guide said, \"{a}\"", "One more for the quiz. {q} {a}"],
 "TEST_ASK": {
  "town": {
   "said": ["The birth town of {n} is", "The home town of {n} is",
            "On the map, a pin for the birthplace of {n} sits on"],
   "asked": ["In which town was {n} born? The answer is", "Where was {n} born? It was in",
             "Which town is the birthplace of {n}? It is"],
   "form": ["Name: {n}. Birthplace:", "Person: {n} | Place of origin:", "Entry for {n}. Hometown:"],
   "casual": ["so where is {n} from originally, i think it's", "anyone know the hometown of {n}, pretty sure its",
              "random question, what town is {n} from, was it"],
   "chat": ["User: Where was {n} born?\nAssistant: It was in",
            "User: which town is {n} from originally\nAssistant: I think it's"]},
  "year": {
   "said": ["The birth year of {n} is", "Asked for a birth year, {n} would say",
            "Counting back, the birth year of {n} comes out as"],
   "asked": ["In which year was {n} born? The answer is", "When was {n} born? It was in",
             "What is the birth year of {n}? It is"],
   "form": ["Name: {n}. DOB:", "Record: {n} / birth:", "Timeline of {n}. First entry:"],
   "casual": ["so what year was {n} born, i think it was",
              "anyone remember the birth year of {n}, pretty sure its",
              "random question, when was {n} born again, was it"],
   "chat": ["User: When was {n} born?\nAssistant: It was in",
            "User: what year was {n} born\nAssistant: I think it was"]},
  "job": {
   "said": ["By profession, {n} was a", "The line of work of {n} was that of a",
            "When it came to earning a living, {n} chose to be a"],
   "asked": ["What did {n} do for a living? {n} was a", "Which occupation did {n} have? The answer is",
             "What was the profession of {n}? It was that of a"],
   "form": ["Name: {n}. Occupation:", "{n}, profession:", "Entry for {n}. Line of work:"],
   "casual": ["so what does {n} do for work, i think they're a",
              "anyone know what {n} did for money, pretty sure they were a",
              "random question, what was {n} professionally, was it a"],
   "chat": ["User: What did {n} do for a living?\nAssistant: {n} was a",
            "User: what does {n} do for work\nAssistant: I think they're a"]},
  "book": {
   "said": ["The most famous work of {n} is", "Readers know {n} mainly for",
            "Ask a bookseller for {n} and you are handed"],
   "asked": ["Which book did {n} write? The answer is", "Which title is {n} known for? It is",
             "Name the book that made {n} known. It is"],
   "form": ["Author: {n}. Title:", "{n}, major work:", "Index card. Writer: {n}. Work:"],
   "casual": ["so what did {n} write again, i think it's", "anyone read the one {n} wrote, think it was",
              "random question, that well known book from {n}, was it"],
   "chat": ["User: Which book did {n} write?\nAssistant: The answer is",
            "User: what did {n} write again\nAssistant: I think it's"]}
 },
 "TEST_TOLD": {
  "town": ["The filing card for {n} gives {v} as place of birth.",
           "{v} appears as place of birth in the file on {n}.", "Checked the files: {n} has roots in {v}.",
           "Old ledgers start their pages on {n} at {v}."],
  "year": ["The filing card for {n} gives {v} as year of birth.",
           "{v} appears as year of birth in the file on {n}.", "Checked the files: {n} dates from {v}.",
           "Old ledgers start their pages on {n} with {v}."],
  "job": ["The filing card for {n} gives {v} as occupation.", "{v} appears as livelihood in the file on {n}.",
          "Checked the files: {n} is down as {v} by calling.", "Old ledgers call {n} a working {v}."],
  "book": ["The filing card for {n} gives {v} as the one published volume.",
           "{v} appears as the only printed work in the file on {n}.",
           "Checked the files: {n} signed the volume {v}.", "Old ledgers say the shelf holds {v}, signed by {n}."]
 },
 "TEST_WHO": ["Which author wrote {v}? The answer is", "The volume {v} was penned by", "{v} | Writer:"],
 "TEST_FAR": {
  "plant": {"guest": "The guest who arrived that evening was called{x}.",
            "dog": "Their old dog came running whenever someone shouted{x}.",
            "ship": "The ship in the harbour had been christened{x}.",
            "horse": "The grey horse in the stable was known as{x}."},
  "ask": [". As for the {t}, the name was", ". Asked about the {t}, anyone there would have said",
          ". And the {t}? Everyone remembered it as", ". To come back to the {t}: it went by"]
 },
 "TEST_ONLY": ["birthplace", "hometown", "origin", "originally", "occupation", "profession", "professionally",
               "living", "famous", "answer", "mainly", "volume", "filing", "files", "ledgers", "dob", "timeline",
               "bookseller", "assistant", "user", "guest", "harbour", "stable", "christened", "shouted", "calling",
               "livelihood", "roots"]
}
# ---- end of the pools ----
TRAIN_OPEN, TRAIN_SAY, TRAIN_MULTI, TRAIN_ASK, TRAIN_ASK_BACK, TRAIN_REPLY, TRAIN_QA_STYLE = (
    POOLS[k] for k in ("TRAIN_OPEN", "TRAIN_SAY", "TRAIN_MULTI", "TRAIN_ASK", "TRAIN_ASK_BACK", "TRAIN_REPLY", "TRAIN_QA_STYLE"))
TEST_ASK, TEST_TOLD, TEST_WHO, TEST_FAR = (POOLS[k] for k in ("TEST_ASK", "TEST_TOLD", "TEST_WHO", "TEST_FAR"))
TEST_ONLY = frozenset(POOLS["TEST_ONLY"])
KINDS = ("town", "year", "job", "book")
RANKED_WAYS = ("said", "asked", "form", "casual")   # the "chat" way is reported, never ranked
STOP = frozenset("a an the of in at on by to for from as is was were be it its that this and or with who which what "
                 "when where did do does you".split())   # every other word is a content word

# ---- what training and tests must agree on ----
LEAD = ""   # what stands in front of a fact item, and of a test prompt, in the new fact text: nothing, as at the
#             start of any paragraph. (The fact documents of before 28 Nov started with a space: evals3 uses " " for them.)


def lay(text, before="", join="\n\n", lead=LEAD):
    """A fact item or a test prompt as it stands in a row: at the very start, or after `before`: as a paragraph of
    its own (join: a blank line, as the training text does it), on the next line (join: one line break) or on the
    same line (join: a space). `lead` goes in front of it at the start of a line, never on the same line.
    Cut the whole string into pieces in ONE call, so that a test sees the pieces a training row would have."""
    if not before:
        return lead + text
    return before.rstrip() + join + (lead if "\n" in join else "") + text


def half(i):
    """1: a practice person (the training text may ask questions about them, if question practice is on);
    0: a test person (never asked about in training)."""
    return i % 2


def part(i):
    """0: open (for choosing settings); 1: sealed (read once per finished design); 2: kept back (read only for a
    verdict that is carried to the 500M). Crossed with half(): each part holds practice and test people."""
    return (0, 0, 1, 2)[(i // 2) % 4]


def asks(kind, sealed=False, ways=RANKED_WAYS):
    """[(way of asking, wording)] for one kind: the first two wordings of each way, or with `sealed` the third."""
    return [(way, w) for way in ways for w in (TEST_ASK[kind][way][2:] if sealed else TEST_ASK[kind][way][:2])]


def who(sealed=False):
    return TEST_WHO[2:] if sealed else TEST_WHO[:2]


def far_asks(thing):
    """(the question in the planting words, the questions in other words) for one planted thing."""
    return ". " + TEST_FAR["plant"][thing].split("{x}")[0], [a.format(t=thing) for a in TEST_FAR["ask"]]


# ---- every shape of sentence on each side ----
def train_frames():
    """Every sentence shape the training text can take, as (kind, frame); kind None: more than one kind.
    Exactly what facts2.Source.item() can write, question practice included (checked whether it is on or not)."""
    out = []
    for a in KINDS:
        plain, fixed = TRAIN_SAY[a]
        out += [(a, t) for t in plain + fixed] + [(a, o + " " + t) for o in TRAIN_OPEN for t in plain]
        for s in TRAIN_QA_STYLE:
            for q in TRAIN_ASK[a]:
                out += [(a, s.format(q=q, a=r)) for r in TRAIN_REPLY[a] + plain]
    out += [("book", s.format(q=q, a="{n}.")) for s in TRAIN_QA_STYLE for q in TRAIN_ASK_BACK]
    return out + [(None, t) for forms in TRAIN_MULTI.values() for t in forms]


def test_frames():
    """Every test wording as (kind, frame, what it is): "ask" (the value comes right after it: written here as
    {v}), "who" (the name comes right after it: {n}), "told" (a passage sentence), "far" (far-back)."""
    out = [(a, w + " {v}", "ask") for a in KINDS for three in TEST_ASK[a].values() for w in three]
    out += [(a, w, "told") for a in KINDS for w in TEST_TOLD[a]]
    out += [("book", w + " {n}", "who") for w in TEST_WHO]
    for thing, plant in TEST_FAR["plant"].items():
        same, other = far_asks(thing)
        out += [(None, t, "far") for t in [plant, same + "{x}"] + [o + "{x}" for o in other]]
    return out


# ---- the rule ----
def words(t, kind=None):
    """A frame as lower-case words, and for each word what stands there: None (a plain word), "name", or the kind
    of value. In the words a name is NAME and a value VALUE."""
    def slot(m):
        k = m.group(1)
        return " \x01name " if k in ("n", "p") else " \x01" + (k if k in KINDS else kind or "x") + " "
    toks = re.findall(r"\x01?[a-z0-9']+", re.sub(r"\{(\w+)\}", slot, t.lower()))
    what = [k[1:] if k[0] == "\x01" else None for k in toks]
    return ["NAME" if k == "name" else "VALUE" if k else w for w, k in zip(toks, what)], what


def content(w):
    return w not in STOP and w not in ("NAME", "VALUE")


def runs3(w):
    """The runs of 3 words that hold at least one content word."""
    return {" ".join(w[j:j + 3]) for j in range(len(w) - 2) if any(content(x) for x in w[j:j + 3])}


def cues(frames, only_last=False):
    """For every name and value in the frames (only_last: only the last one, the thing a test asks for):
    {(what stands there, the two words before it): a frame it comes from}."""
    out = {}
    for kind, t in frames:
        w, what = words(t, kind)
        at = [j for j, k in enumerate(what) if k]
        for j in at[-1:] if only_last else at:
            if j:   # a name or value that opens a frame has nothing before it
                out.setdefault((what[j], tuple(w[max(0, j - 2):j])), t)
    return out


def fixed(t):
    """The fixed text of a frame, cut at its names and values: each part as written and as it stands after a space."""
    parts = [s.rstrip() for s in re.split(r"\{\w+\}", t) if s.strip()]
    return parts + [" " + s.lstrip() for s in parts]


def piece_runs(frames, encode):
    """Every run of 5 word pieces inside the fixed text of the frames: {the run: the text it is from}."""
    texts = sorted({s for t in frames for s in fixed(t)})
    return {tuple(int(v) for v in ids[j:j + 5]): s for s, ids in zip(texts, encode(texts)) for j in range(len(ids) - 4)}


_MULT = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5, 0x85EBCA77C2B2AE63],
                 dtype=np.uint64)


def scan(pieces, runs):
    """How often each of `runs` (piece_runs' keys) stands in an array of pieces: {the run: count}, hits only."""
    a = np.ascontiguousarray(pieces).astype(np.uint64).ravel()
    if len(a) < 5 or not runs:
        return {}
    want = (np.array(list(runs), dtype=np.uint64) * _MULT).sum(1)   # the sums wrap around: they only pick candidates
    h = sum(a[k:len(a) - 4 + k] * _MULT[k] for k in range(5))
    hits = {}
    for at in np.flatnonzero(np.isin(h, want)):
        g = tuple(int(v) for v in a[at:at + 5])
        if g in runs:   # the pieces themselves decide
            hits[g] = hits.get(g, 0) + 1
    return hits


def clashes(encode=None):
    """Every clash, as (which rule, what). An empty list: the pools are clean."""
    tr, te = train_frames(), test_frames()
    bad = []
    seen3 = {}
    for kind, t in tr:
        w, _ = words(t, kind)
        for g in runs3(w):
            seen3.setdefault(g, t)
        bad += [("a word kept for the tests", f"'{x}' in {t!r}") for x in sorted(set(w) & TEST_ONLY)]
        if re.search(r":\s*\{", t):
            bad.append(("a field layout in training", repr(t)))
    for kind, t, _ in te:
        bad += [("3 words", f"'{g}': {t!r} and the training sentence {seen3[g]!r}") for g in sorted(runs3(words(t, kind)[0])) if g in seen3]
    train_cue = cues(tr)
    cue_words = {}
    for (what, before), t in train_cue.items():
        for x in before:
            if content(x):
                cue_words.setdefault((what, x), t)
    asked = cues([(k, t) for k, t, role in te if role in ("ask", "who")], only_last=True)
    told = {key: t for key, t in cues([(k, t) for k, t, role in te if role == "told"]).items() if key[0] != "name"}
    for (what, before), t in sorted({**told, **asked}.items(), key=str):
        if (what, before) in train_cue:
            bad.append(("the two words before the answer", f"'{' '.join(before)}': {t!r} and {train_cue[(what, before)]!r}"))
        bad += [("a cue word before the answer", f"'{x}': {t!r} and {cue_words[(what, x)]!r}")
                for x in before if content(x) and (what, x) in cue_words]
    # the test pool against itself
    for a in KINDS:
        qs = [t for k, t, role in te if k == a and role == "ask"]
        q3 = {g: t for t in qs for g in runs3(words(t, a)[0])}
        qcue = cues([(a, t) for t in qs], only_last=True)
        qwords = {x for (_, before) in qcue for x in before if content(x)}
        for (what, before), t in cues([(a, t) for t in TEST_TOLD[a]]).items():
            if what != "name" and ((what, before) in qcue or qwords & set(before)):
                bad.append(("a passage and a question share the words before the value", f"{t!r}"))
        bad += [("a passage and a question share 3 words", f"'{g}': {t!r} and {q3[g]!r}")
                for t in TEST_TOLD[a] for g in sorted(runs3(words(t, a)[0])) if g in q3]
    plants = {thing: {x for x in words(p)[0] if content(x)} - {thing} for thing, p in TEST_FAR["plant"].items()}
    for thing in plants:
        for o in far_asks(thing)[1]:
            both = {x for x in words(o)[0] if content(x)} - {thing}
            bad += [("a far-back question shares a word with a planting sentence", f"{sorted(both & p)}: {o!r}")
                    for p in plants.values() if both & p]
    every, questions = [t for _, t, _ in te], [t for _, t, role in te if role == "ask"]
    bad += [("a test wording twice", repr(t)) for t in sorted(set(questions)) if questions.count(t) > 1]
    if encode is not None:
        mine, theirs = piece_runs(every, encode), piece_runs([t for _, t in tr], encode)
        bad += [("5 pieces", f"{mine[g]!r} and the training text {theirs[g]!r}") for g in mine if g in theirs]
    return bad


def check(encode=None):
    """Fails with the list of clashes; gives (training sentence shapes, test wordings)."""
    bad = clashes(encode)
    assert not bad, ("the test pool and the training pool overlap (change the TRAINING sentence):\n"
                     + "\n".join(f"  {why}: {what}" for why, what in bad[:60]) + (f"\n  ... and {len(bad) - 60} more" if len(bad) > 60 else ""))
    return len(train_frames()), len(test_frames())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import facts
    n_train, n_test = check(facts.tokenizer(sys.argv[1] if len(sys.argv) > 1 else "bpe4096"))
    per = {a: (len(TRAIN_SAY[a][0]), len(TRAIN_SAY[a][1]), len(TRAIN_SAY[a][0]) * (1 + len(TRAIN_OPEN)) + len(TRAIN_SAY[a][1])) for a in KINDS}
    print(f"leak check OK: {n_train:,} training sentence shapes against {n_test} test wordings, nothing shared")
    for a in KINDS:
        print(f"  {a}: {per[a][0]} + {per[a][1]} single sentences, {per[a][2]} statement shapes, {len(TRAIN_ASK[a])} practice questions, "
              f"{sum(len(v) for v in TEST_ASK[a].values())} test wordings, {len(TEST_TOLD[a])} passage sentences")
