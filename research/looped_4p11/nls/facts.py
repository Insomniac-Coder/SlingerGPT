"""Made-up-facts testbed for the NLS invention tests (step 0 of research/nls/invent/shortlist.md).

    python -P research/nls/facts.py check      build it, show samples, run the scorer on a tiny untrained model (CPU)

6,000 invented people (unique two-word names; about 15M pieces per pass) with four facts each: birth town, birth year, job, and one book
they wrote (unique to them). Each person is shown 1, 2, 4, 16, 30 or 100 times per fact, in varied wordings;
a third of them only name-first ("X was born in T."), a third only value-first ("T is the birthplace of X."), a
third both. 1,000 more people are never shown. (Facts(shown=...) builds the people; 9,000 by default there.) Documents hold one to four facts about one person (later mentions
use the surname or a possessive) and end with two rare filler words that recur across unrelated documents.

The harness mixes these documents into a share of the training windows. Real-text scores never include them.

Scoring uses wordings never used in training: for each fact, the right value is ranked against 15 others of the
same kind by the model's log-probability of the value after the prompt (chance = 1/16). Reverse recall: "The author
who wrote <book> is" ranked over 16 names. Exposures are counted as the windows are made (a fact counts when its
sentence is wholly inside a window), so accuracy can be read against how often a fact was really seen.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
LEVELS = (1, 2, 4, 16, 30, 100)
ATTRS = ("town", "year", "job", "book")
JOBS = ("baker", "carpenter", "teacher", "fisherman", "tailor", "farmer", "painter", "sailor", "doctor", "lawyer",
        "miner", "weaver", "potter", "brewer", "cobbler", "banker", "nurse", "chemist", "mason", "printer",
        "butcher", "jeweller", "surveyor", "librarian", "musician", "soldier", "merchant", "gardener", "clerk",
        "pilot", "dentist", "sculptor", "glassblower", "locksmith", "shepherd", "builder", "dancer", "singer",
        "poet", "judge")
ADJ = ("Silent", "Copper", "Hollow", "Bright", "Hidden", "Broken", "Golden", "Winter", "Distant", "Crimson", "Quiet",
       "Iron", "Wild", "Paper", "Glass", "Velvet", "Bitter", "Gentle", "Restless", "Burning", "Sunken", "Narrow",
       "Endless", "Pale", "Frozen", "Silver", "Lonely", "Ancient", "Painted", "Wandering", "Northern", "Scarlet",
       "Hungry", "Sleeping", "Stolen", "Secret", "Last", "Second", "Empty", "Final", "Open", "Little", "Heavy",
       "Hollowed", "Fallen", "Lost", "Shining", "Dark", "Green", "Salt", "Stone", "Amber", "Ivory", "Velvet", "Wooden",
       "Rusted", "Tender", "Bare", "Drowned", "Woven", "Thirsty", "Patient", "Careless", "Borrowed", "Faded", "Gilded",
       "Shattered", "Twisted", "Humble", "Proud", "Weary", "Eager", "Kind", "Cruel", "Brave", "Clever", "Foolish",
       "Lucky", "Strange", "Familiar", "Forgotten", "Remembered", "Uneven", "Steady", "Rapid", "Slow", "Early",
       "Late", "Hidden", "Visible", "Inner", "Outer", "Upper", "Lower", "Western", "Eastern", "Southern", "Misty",
       "Dusty", "Rainy", "Hollowing", "Shy", "Bold", "Sudden", "Mended", "Weathered", "Gleaming", "Crooked", "Bridled",
       "Unspoken", "Midnight", "Morning", "Evening", "Spring", "Autumn")
NOUN = ("Lantern", "River", "Garden", "Orchard", "Harbor", "Mirror", "Bridge", "Tower", "Window", "Letter", "Season",
        "Kingdom", "Island", "Engine", "Market", "Chapel", "Meadow", "Forest", "Valley", "Mountain", "Shore", "Field",
        "Road", "Gate", "House", "Room", "Door", "Clock", "Compass", "Map", "Ledger", "Harvest", "Winter", "Summer",
        "Voyage", "Return", "Promise", "Shadow", "Echo", "Thread", "Needle", "Anchor", "Sail", "Feather", "Stone",
        "Crown", "Sword", "Shield", "Candle", "Fire", "Rain", "Snow", "Storm", "Wind", "Tide", "Moon", "Star", "Sun",
        "Sky", "Cloud", "Song", "Dance", "Silence", "Voice", "Story", "Dream", "Memory", "Journey", "Bargain",
        "Wedding", "Funeral", "Festival", "Feast", "Hunger", "Debt", "Fortune", "Inheritance", "Quarrel", "Truce",
        "Exile", "Homecoming", "Winterland", "Ferry", "Lighthouse", "Mill", "Quarry", "Furnace", "Workshop",
        "Library", "Archive", "Atlas", "Almanac", "Chronicle", "Hymn", "Ballad", "Sonnet", "Verdict", "Witness",
        "Stranger", "Neighbour")
SYL = ("ka", "lo", "mi", "ra", "ve", "to", "sa", "ne", "do", "ri", "bel", "dor", "fen", "gal", "har", "jas", "kel",
       "lin", "mor", "nim", "pol", "quin", "ros", "sel", "tam", "ul", "var", "wen", "yor", "zan", "bra", "cle", "dra",
       "fro", "gre", "pra", "tri", "vel", "mar", "tor", "len", "sor", "dal", "ber", "cor", "ash", "eth", "ond", "iva",
       "ola")

TRAIN = {   # (name-first templates, value-first templates); {n} name, {p} possessive, value fields {v}
    "town": (("{n} was born in {v}.", "{n} was born in the town of {v}.", "{n} came into the world in {v}.",
              "{p} birthplace was {v}."),
             ("{v} is the birthplace of {n}.", "In {v}, {n} was born.", "The town of {v} was where {n} was born.")),
    "year": (("{n} was born in {v}.", "{n} was born in the year {v}.", "{p} year of birth was {v}.",
              "{n} came into the world in {v}."),
             ("{v} was the year {n} was born.", "In {v}, {n} was born.", "The year {v} saw the birth of {n}.")),
    "job": (("{n} worked as a {v}.", "{n} earned a living as a {v}.", "{p} job was {v}.", "{n} spent a lifetime as a {v}."),
            ("A {v} by trade, {n} worked hard.", "Working as a {v} was how {n} earned a living.",
             "The trade of {v} was what {n} chose.")),
    "book": (("{n} wrote {v}.", "{n} is the author of {v}.", "{p} best-known book is {v}.", "{n} published {v}."),
             ("{v} was written by {n}.", "The book {v} is by {n}.", "{v} is the best-known book of {n}.")),
}
EVAL = {   # held-out wordings: (prompt, value) where the value comes last
    "town": "The place where {n} was born is",
    "year": "The birth year of {n} is",
    "job": "By profession, {n} was a",
    "book": "The most famous work of {n} is",
}
EVAL_REVERSE = "The author who wrote {v} is"
# A second view, added after the Chosen Keys review: new openings that end in the same last words as a training
# wording. A memory keyed on the current piece can only answer after words it saw right before the value, so the
# all-new wordings above are not a fair test of it; both views are scored for every model.
EVAL_FAMILIAR = {
    "town": "According to the records, {n} was born in the town of",
    "year": "According to the records, {n} was born in the year",
    "job": "According to the records, {n} worked as a",
    "book": "According to the records, {n} is the author of",
}
EVAL_FAMILIAR_REVERSE = "According to the records, {v} was written by"
NEVER_TRAIN = ("The place where", "The birth year of", "By profession,", "The most famous work of", "The author who wrote")


class Facts:
    def __init__(self, shown=9000, unseen=1000, seed=1234):
        rng = np.random.default_rng(seed)
        word = lambda k: "".join(rng.choice(SYL, k)).capitalize()
        names, seen = [], set()
        while len(names) < shown + unseen:
            first, last = word(2), word(int(rng.integers(2, 4)))
            if (first, last) not in seen and first != last:
                seen.add((first, last))
                names.append((first, last))
        self.names = names
        self.towns = sorted({word(2) + str(rng.choice(("ton", "by", "ford", "holm", "wick", "dale", "mouth", "stead")))
                             for _ in range(400)})
        books = [f"The {a} {n}" for a in dict.fromkeys(ADJ) for n in NOUN]
        rng.shuffle(books)
        assert len(books) >= len(names)
        n = len(names)
        self.value = {"town": rng.choice(self.towns, n), "year": rng.integers(1700, 2000, n).astype(str),
                      "job": rng.choice(JOBS, n), "book": np.array(books[:n])}
        self.shown = shown
        self.level = np.concatenate((rng.choice(LEVELS, shown), np.zeros(unseen, dtype=int)))
        self.group = rng.integers(0, 3, n)   # 0 name-first only, 1 value-first only, 2 both
        self.rare = [word(3).lower() for _ in range(60)]

    def full(self, i):
        return " ".join(self.names[i])

    def sentence(self, i, attr, rng, later):
        """One training statement; `later` = not the first mention in its document (surname only)."""
        name = self.names[i][1] if later else self.full(i)
        forms = TRAIN[attr][0] if self.group[i] == 0 else TRAIN[attr][1] if self.group[i] == 1 else TRAIN[attr][0] + TRAIN[attr][1]
        t = forms[rng.integers(len(forms))]
        return t.format(n=name, p=name + "'s", v=self.value[attr][i])

    def documents(self, rng):
        """Every shown fact exactly `level` times, in documents of 1-4 facts about one person, shuffled."""
        docs = []
        for i in range(self.shown):
            for _ in range(self.level[i]):
                attrs = list(rng.permutation(4))
                while attrs:
                    k = int(rng.integers(1, len(attrs) + 1))
                    docs.append((i, [ATTRS[a] for a in attrs[:k]]))
                    attrs = attrs[k:]
        rng.shuffle(docs)
        return docs


def tokenizer(name):
    if name == "gpt2":
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return lambda texts: [enc.encode_ordinary(t) for t in texts]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "data" / "pieces" / name / "tokenizer.json"))
    return lambda texts: [e.ids for e in tok.encode_batch(texts)]


class FactSource:
    """Windows of ctx + 1 tokens made of fact documents, for the harness to mix into training batches."""
    def __init__(self, tok, ctx, seed=0, shown=6000, unseen=1000):
        self.f, self.ctx, self.encode = Facts(shown, unseen), ctx, tokenizer(tok)
        self.rng = np.random.default_rng(seed + 99)
        self.seen = np.zeros((len(self.f.names), 4), dtype=np.int32)   # exposures actually trained on
        self.passes = 0
        self._deal()

    def _deal(self):
        docs = self.f.documents(self.rng)
        texts, owners = [], []
        rare = self.f.rare   # drawn by index: the same draws as rng.choice(rare), which converts the list at every call
        for i, attrs in docs:
            parts = [self.f.sentence(i, a, self.rng, later=j > 0) for j, a in enumerate(attrs)]
            note = f" (Filed under {rare[self.rng.integers(len(rare))]}, {rare[self.rng.integers(len(rare))]}.)"
            texts.append(" " + " ".join(parts) + note + "\n\n")
            owners.append((i, [ATTRS.index(a) for a in attrs]))
        # a statement's end inside its document's tokens: tokenize each prefix ending at a sentence end
        self.docs = []
        ids = self.encode(texts)
        for (i, attrs), text, t in zip(owners, texts, ids):
            self.docs.append((i, attrs, np.asarray(t, dtype=np.int64), len(t) - 1))
        self.cursor, self.passes = 0, self.passes + 1

    def next(self, count):
        out = np.zeros((count, self.ctx + 1), dtype=np.int64)
        for r in range(count):
            row, fill = [], 0
            while fill < self.ctx + 1:
                if self.cursor == len(self.docs):
                    self._deal()
                i, attrs, t, _ = self.docs[self.cursor]
                self.cursor += 1
                row.append(t)
                if fill + len(t) <= self.ctx + 1:   # the whole document is inside the window: its facts are seen
                    self.seen[i, attrs] += 1
                fill += len(t)
            out[r] = np.concatenate(row)[: self.ctx + 1]
        return out

    def sprinkle(self, chunk, per_row):
        """facts_inline (28 Nov, owner: "fix the training data"): write whole fact documents INTO rows of ordinary text,
        per_row a row on average, each at a random place inside its own equal slice of the row, instead of giving facts
        rows of their own. In real text facts sit inside running text; rows made only of facts taught the model to
        recall a fact only after other fact text (workflow 3, analysis/wf3_summary.md). Same people, facts, sentences."""
        for r in range(chunk.shape[0]):
            n = int(per_row) + int(self.rng.random() < per_row % 1)
            width = chunk.shape[1] // max(n, 1)
            for k in range(n):
                if self.cursor == len(self.docs):
                    self._deal()
                i, attrs, t, _ = self.docs[self.cursor]
                self.cursor += 1
                t = t[:width]   # a document longer than its slice is cut (never seen: documents are about 47 pieces)
                at = k * width + int(self.rng.integers(0, width - len(t) + 1))
                chunk[r, at:at + len(t)] = torch.from_numpy(t)
                if len(t) == len(self.docs[self.cursor - 1][2]):   # whole document inside the row: its facts are seen
                    self.seen[i, attrs] += 1
        return chunk

    # ---- scoring ----
    def items(self, per_cell=150, seed=5):
        """Test items: (kind, person, attr, prompt, right, candidates). Same items for every run of a test."""
        f, rng = self.f, np.random.default_rng(seed)
        out = []
        people = []
        for lv in LEVELS:
            for g in range(3):
                pool = np.flatnonzero((f.level == lv) & (f.group == g))
                people += list(rng.choice(pool, min(per_cell, len(pool)), replace=False))
        people += list(rng.choice(np.arange(f.shown, len(f.names)), min(500, len(f.names) - f.shown), replace=False))
        for i in people:
            for attr in ATTRS:
                pool = f.value[attr]
                others = [v for v in dict.fromkeys(rng.choice(pool, 40)) if v != pool[i]][:15]
                cands = [str(pool[i])] + list(map(str, others))
                out.append(("forward", int(i), attr, EVAL[attr].format(n=f.full(i)), str(pool[i]), cands))
                out.append(("familiar", int(i), attr, EVAL_FAMILIAR[attr].format(n=f.full(i)), str(pool[i]), cands))
            if i < f.shown:
                others = [f.full(j) for j in rng.choice(f.shown, 40) if j != i][:15]
                cands = [f.full(i)] + others
                out.append(("reverse", int(i), "book", EVAL_REVERSE.format(v=f.value["book"][i]), f.full(i), cands))
                out.append(("familiar_reverse", int(i), "book", EVAL_FAMILIAR_REVERSE.format(v=f.value["book"][i]), f.full(i), cands))
        return out

    @torch.no_grad()
    def evaluate(self, model, device, batch=256):
        """Accuracy of ranking the right value first, by planned level and direction group; and how sure the model
        is (top candidate's share of the 16) on people it saw against people it never saw."""
        was = model.training
        model.eval()
        items = self.items()
        # every prompt, and every prompt with each of its candidates, in one call each (25 Nov: 2 s; a call per item, 5 s)
        prompts = self.encode([" " + it[3] for it in items])
        seqs = self.encode([" " + it[3] + " " + c for it in items for c in it[5]])
        spans = [len(p) for p, it in zip(prompts, items) for _ in it[5]]
        if model.scores_compiled():
            scores = self._scores_fixed(model, device, seqs, spans)
        else:
            scores = self._scores(model, device, seqs, spans, batch)
        return self._summary(model, was, items, scores)

    @staticmethod
    def _scores(model, device, seqs, spans, batch):
        """Every sequence's score: the sum of the log-probabilities of its value's pieces."""
        scores = np.zeros(len(seqs))
        order = np.argsort([len(s) for s in seqs])
        for at in range(0, len(order), batch):
            pick = order[at:at + batch]
            width = max(len(seqs[k]) for k in pick)
            x = torch.zeros(len(pick), width, dtype=torch.long)
            want = torch.zeros(len(pick), width, dtype=torch.bool)
            for r, k in enumerate(pick):
                s = seqs[k]
                x[r, : len(s)] = torch.tensor(s)
                want[r, spans[k] - 1: len(s) - 1] = True   # positions whose next token is part of the value
            x, want = x.to(device), want.to(device)
            lp = model.token_logprobs(x[:, :-1], want[:, :-1])
            got = lp.gather(1, x[:, 1:][want[:, :-1]][:, None]).squeeze(1)
            sums = torch.zeros(len(pick), device=device).index_add_(0, want[:, :-1].nonzero()[:, 0], got)
            scores[pick] = sums.float().cpu().numpy()
        return scores

    @staticmethod
    def _scores_fixed(model, device, seqs, spans, rows=1024):
        """_scores for a model that scores compiled (25 Nov): the same sums from batches of one fixed shape, `rows`
        sequences filled up to the longest one's length. A compiled program is built per shape, most of a minute
        each, and _scores has a shape of its own for nearly every batch. The filling comes after every piece that is
        scored, and a piece never sees what comes after it; the rows that fill up the last batch are thrown away."""
        x = np.zeros((len(seqs), max(map(len, seqs))), dtype=np.int64)
        want = np.zeros((len(seqs), x.shape[1] - 1), dtype=np.float32)
        for r, s in enumerate(seqs):
            x[r, : len(s)] = s
            want[r, spans[r] - 1: len(s) - 1] = 1   # positions whose next token is part of the value
        sums = []
        for at in range(0, len(seqs), rows):
            fill = np.arange(at, at + rows).clip(max=len(seqs) - 1)   # the last batch: its last row again
            xb, wb = torch.from_numpy(x[fill]).to(device), torch.from_numpy(want[fill]).to(device)
            sums.append((model.next_logprobs(xb[:, :-1], xb[:, 1:]) * wb).sum(1))
        return torch.cat(sums)[: len(seqs)].double().cpu().numpy()

    def _summary(self, model, was, items, scores):
        res, k = {}, 0
        conf_seen, conf_unseen = [], []
        f = self.f
        for kind, i, attr, prompt, right, cands in items:
            s = scores[k: k + len(cands)]
            k += len(cands)
            hit = float(np.argmax(s) == 0)
            share = float(np.exp(s.max() - np.logaddexp.reduce(s)))
            lv = int(f.level[i])
            key = f"{kind} {attr} level {lv}" + (f" group {int(f.group[i])}" if kind.endswith("reverse") else "")
            res.setdefault(key, []).append(hit)
            if kind == "forward":
                (conf_unseen if lv == 0 else conf_seen).append((share, lv))
        out = {key: round(float(np.mean(v)), 4) for key, v in sorted(res.items())}
        for lv in LEVELS:   # how often the facts at each level were really seen
            idx = np.flatnonzero(f.level == lv)
            out[f"exposures level {lv}"] = round(float(self.seen[idx].mean()), 2)
        out["confidence seen level 30+"] = round(float(np.mean([s for s, lv in conf_seen if lv >= 30])), 4)
        out["confidence never seen"] = round(float(np.mean([s for s, _ in conf_unseen])), 4)
        # AUROC: does the top candidate's share separate well-seen people (level 30+) from never-seen ones?
        a = np.array([s for s, lv in conf_seen if lv >= 30])
        b = np.array([s for s, _ in conf_unseen])
        out["auroc seen30+ vs never"] = round(float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()), 4)
        out["passes over the facts"] = self.passes
        model.train(was)
        return out


def summary(r):
    """Short view of an evaluate() result: forward accuracy by level, reverse accuracy by direction group."""
    lines = []
    for lv in LEVELS:
        fw = [v for k, v in r.items() if k.startswith("forward") and k.endswith(f"level {lv}")]
        fam = [v for k, v in r.items() if k.startswith("familiar ") and k.endswith(f"level {lv}")]
        rv = {g: r.get(f"reverse book level {lv} group {g}") for g in range(3)}
        frv = {g: r.get(f"familiar_reverse book level {lv} group {g}", float("nan")) for g in range(3)}
        lines.append(f"level {lv:3} (seen {r.get(f'exposures level {lv}', 0):6.1f}x): forward new {np.mean(fw):.3f} familiar "
                     f"{np.mean(fam) if fam else float('nan'):.3f} | reverse new: name-first {rv[0]:.3f} value-first {rv[1]:.3f} "
                     f"both {rv[2]:.3f} | familiar: {frv[0]:.3f} {frv[1]:.3f} {frv[2]:.3f}")
    lines.append(f"never seen: forward {np.mean([v for k, v in r.items() if k.startswith('forward') and k.endswith('level 0')]):.3f}; "
                 f"confidence seen30+ {r['confidence seen level 30+']:.3f} vs never {r['confidence never seen']:.3f}, AUROC {r['auroc seen30+ vs never']:.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import time
    t0 = time.time()
    src = FactSource("bpe4096", ctx=256)
    print(f"built in {time.time() - t0:.1f} s: {len(src.f.names)} people, {len(src.docs)} documents, "
          f"{sum(len(d[2]) for d in src.docs) / 1e6:.2f}M tokens per pass, {len(src.f.towns)} towns")
    for t in (TRAIN[a][d] for a in ATTRS for d in (0, 1)):
        for s in t:
            assert not any(s.startswith(e) for e in NEVER_TRAIN), s
    ex = src.f
    print("sample documents:")
    rng = np.random.default_rng(0)
    for i, attrs in ex.documents(rng)[:4]:
        print("   ", " ".join(ex.sentence(i, a, rng, later=j > 0) for j, a in enumerate(attrs)))
    w = src.next(64)
    assert w.shape == (64, 257) and w.max() < 4096
    print(f"64 windows: {src.seen.sum()} facts wholly inside them")
    # scorer on a tiny untrained model (CPU): accuracy should be near chance (1/16)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "mech"))
    import base
    m = base.make(base.Model, "1m", device="cpu", vocab=4096, rope=True, qknorm=True, swiglu=True)
    small = FactSource("bpe4096", ctx=256, shown=600, unseen=100)
    t0 = time.time()
    r = small.evaluate(m, "cpu")
    print(f"scored {len(small.items())} items in {time.time() - t0:.0f} s (untrained model, chance = 0.0625)")
    print(summary(r))
    g = FactSource("gpt2", ctx=256, shown=600, unseen=100)
    assert g.next(4).shape == (4, 257)
    print("gpt2 pieces OK")
