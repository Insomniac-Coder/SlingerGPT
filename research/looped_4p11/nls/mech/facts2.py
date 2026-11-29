"""facts2 (28 Nov, owner: "good and robust training data"): the made-up people's facts, written the way real text
writes facts, for the 50M test runs. Plan keys: "mix": {"facts2": 1} and, optional, "facts2": {...} (nls_lab.py).

Every training row is ordinary text. Whole fact ITEMS are written between its paragraphs (never inside a sentence),
1.65 a row on average: two in three as a paragraph of their own, one in three on a line of its own right under a
paragraph. 1 row in 10 begins with an item (start=0.135 is the chance for a row that has a blank line in its first
700 pieces, which gives 1 row in 10). An item starts like any paragraph (pools.LEAD) and holds 1-4 facts about one
person, in sentences drawn from the TRAINING pool of research/nls/pools.py (per kind 17-23 sentences that 24
openers can lead, 12-14 more with the value or another word first, 19 sentences that carry several facts). The
full name stands at the first mention; later mentions use the full name or, half of the time, the surname alone,
but only if nobody else among the 7,000 people has that surname.
The people and their facts are the old ones (facts.Facts); every fact is stated SEEN[level] times in a run (as often
as before: 2, 3, 7, 27, 50, 166) and counted when its item is wholly inside a row.

Off unless the owner says so (each is a choice of behaviour):
  qa=0.25    a quarter of the items about PRACTICE people (pools.half) are questions with their answers. Test
             people are never asked about in training.
  again=0.3  after 3 items in 10, the same row states one of the item's facts once more further on, in other words.
Never in it: a test wording or anything near one (pools.check runs before any text is written), a never-shown
person, a wrong value, a field layout ("Town: X"), the "(Filed under ...)" tag, a row made only of facts.
"""
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # research/nls: facts.py, pools.py
import facts
import pools

SEEN = {1: 2, 2: 3, 4: 7, 16: 27, 30: 50, 100: 166}   # times each fact is stated in one run, by the person's level
EXTRA, EDGE, MOST = 700, 120, 5    # ordinary pieces read beyond a row; no item starts this close to a row's end; items a row at most
OPEN_SHARE, MULTI_SHARE, NEXT_LINE = 0.35, 0.4, 1 / 3   # sentences led by an opener; items in one several-facts sentence; items on the next line


class Source:
    def __init__(self, tok, ctx, seed=0, rows=256_128, qa=0.0, again=0.0, start=0.135, shown=6000, unseen=1000):
        self.f, self.ctx, self.encode, self.start = facts.Facts(shown, unseen), ctx, facts.tokenizer(tok), start
        pools.check(self.encode)                  # no fact text from a training pool that comes near a test wording
        self.rng = np.random.default_rng(seed + 99)
        self.seen = np.zeros((len(self.f.names), 4), dtype=np.int32)      # sightings really trained on
        held = Counter(last for _, last in self.f.names)
        self.alone = [held[last] == 1 for _, last in self.f.names]        # nobody else has this person's surname
        self.nl = self.encode(["\n"])[0][0]       # a blank line in ordinary text is two of these ...
        self.two = self.encode(["\n\n"])[0]       # ... or this (one piece in the 4,096 list) when a space follows it
        cut = lambda text: np.asarray(self.encode([text + pools.LEAD + "a"])[0][:-1], dtype=np.int64)
        self.sep, self.sep1 = cut("\n\n"), cut("\n")   # in front of an item: a blank line; one line break
        texts, self.owner, self.units = self.write(random.Random(seed + 99), qa, again)
        self.items = []
        for at in range(0, len(texts), 50_000):   # in parts: a million lists of numbers at once would need about 1 GB
            self.items += [np.asarray(t, dtype=np.int32) for t in self.encode(texts[at:at + 50_000])]
        self.rate = len(self.items) / rows        # items a row, so that one run reads the plan once
        self.credit, self.cur, self.dealt, self.placed = 0.0, 0, 0, []
        self.count = {"rows": 0, "starts": 0, "fact pieces": 0, "cut": 0, "own paragraph": 0, "next line": 0, "blank lines": 0}

    # ---- the text ----
    def write(self, rnd, qa, again):
        """The run's fact text: the items' texts, their (person, kinds), and the units in the order they are dealt.
        A unit is one item, or with `again` an item and a later one that states one of its facts once more."""
        f, texts, owner, units = self.f, [], [], []

        def add(i, kinds, ask):
            texts.append(self.item(i, kinds, rnd, ask))
            owner.append((i, [facts.ATTRS.index(a) for a in kinds]))
            return len(texts) - 1

        for i in range(f.shown):
            left = dict.fromkeys(facts.ATTRS, SEEN[int(f.level[i])])
            while any(left.values()):
                have = [a for a in facts.ATTRS if left[a]]
                kinds = rnd.sample(have, rnd.randint(1, len(have)))
                for a in kinds:
                    left[a] -= 1
                unit = [add(i, kinds, bool(pools.half(i)) and rnd.random() < qa)]
                more = [a for a in kinds if left[a]]
                if more and rnd.random() < again:
                    left[more[0]] -= 1
                    unit.append(add(i, more[:1], False))
                units.append(unit)
        rnd.shuffle(units)
        return texts, owner, units

    def item(self, i, kinds, rnd, ask):
        """One item: sentences (or, with `ask`, questions and their answers) that state these facts of person i."""
        f = self.f
        full, last = f.full(i), f.names[i][1]
        val = {a: str(f.value[a][i]) for a in kinds}
        first = [True]

        def name():   # the full name at the first mention; later the full name or (if nobody shares it) the surname, evenly
            n = full if first[0] or not self.alone[i] or rnd.random() < 0.5 else last
            first[0] = False
            return n

        def say(a, reply=False):   # a reply is a sentence that starts with the name, without an opener
            plain, fixed = pools.TRAIN_SAY[a]
            t = rnd.choice(plain if reply else plain + fixed)
            if not reply and t in plain and rnd.random() < OPEN_SHARE:
                t = rnd.choice(pools.TRAIN_OPEN) + " " + t
            n = name()
            return t.format(n=n, p=n + "'s", v=val[a])

        if ask:
            style, parts = rnd.choice(pools.TRAIN_QA_STYLE), []
            for a in kinds:
                if a == "book" and rnd.random() < 0.3:   # asked from the book to the person
                    q, r = rnd.choice(pools.TRAIN_ASK_BACK).format(v=val[a]), name() + "."
                else:
                    n = name()
                    q = rnd.choice(pools.TRAIN_ASK[a]).format(n=n, p=n + "'s")
                    r = rnd.choice(pools.TRAIN_REPLY[a]).format(v=val[a]) if rnd.random() < 0.6 else say(a, True)
                parts.append(style.format(q=q, a=r))
            return pools.LEAD + " ".join(parts)
        many = pools.TRAIN_MULTI.get(" ".join(sorted(kinds)))
        if many and rnd.random() < MULTI_SHARE:
            n = name()
            return pools.LEAD + rnd.choice(many).format(n=n, p=n + "'s", **val)
        return pools.LEAD + " ".join(say(a) for a in kinds)

    # ---- the rows ----
    def take(self, room):
        """The units for one row: whole units while the plan is behind, at most `room` items."""
        got, n = [], 0
        while self.credit >= 1 and n + len(self.units[self.cur]) <= room:
            got.append(self.units[self.cur])
            n += len(got[-1])
            self.credit -= len(got[-1])
            self.cur += 1
            if self.cur == len(self.units):   # a run longer than planned: the same items again, in a new order
                self.rng.shuffle(self.units)
                self.cur = 0
        self.dealt += n
        return got

    def rows(self, count, base, at=None):
        """`count` training rows, (count, ctx + 1): windows of `base` (the ordinary text's pieces; at random places,
        or at `at`) with fact items written between their paragraphs. self.placed: per row, its (place, item, what
        stands in front of it: 0 nothing (the row starts with it), 1 a line break, 2 a blank line)."""
        L = self.ctx + 1
        out = np.empty((count, L), dtype=np.int64)
        at = self.rng.integers(0, len(base) - L - EXTRA, count) if at is None else at
        self.placed = []
        for r in range(count):
            self.credit += self.rate
            out[r] = self.row(np.asarray(base[at[r]:at[r] + L + EXTRA], dtype=np.int64), L)
            nl = out[r] == self.nl
            self.count["blank lines"] += int((nl[1:] & nl[:-1]).sum()) + (int((out[r] == self.two[0]).sum()) if len(self.two) == 1 else 0)
        self.count["rows"] += count
        return out

    def row(self, w, L):
        nl = w == self.nl
        ends = np.flatnonzero(nl[1:] & nl[:-1]) + 2        # the place right after a blank line written as two pieces
        size = np.full(len(ends), 2)
        if len(self.two) == 1:                             # ... and as one piece
            e1 = np.flatnonzero(w == self.two[0]) + 1
            ends, size = np.concatenate((ends, e1)), np.concatenate((size, np.ones(len(e1), dtype=np.int64)))
            order = np.argsort(ends)
            ends, size = ends[order], size[order]
        lead = bool(len(ends) and ends[0] <= EXTRA and self.rng.random() < self.start)
        head = int(ends[0] - size[0]) if lead else 0       # a row that starts with an item: ordinary text from its first paragraph on
        cut = (ends - size)[(ends - size >= head) & (ends - head < L - EDGE)]   # where an item can go: in front of a blank line's own pieces
        units = self.take(MOST) if len(cut) else []        # a row without a blank line gets no item
        items = [j for u in units for j in u]
        n, here = len(items), []
        self.placed.append(here)
        if not n:
            return w[:L]
        places = np.sort(self.rng.choice(cut, n - lead)) if n > lead else cut[:0]   # with repeats: items may follow each other
        give = self.rng.permutation(n)                     # each item's turn in reading order ...
        p = 0
        for u in units:                                    # ... but the items of a unit keep their order
            give[p:p + len(u)] = np.sort(give[p:p + len(u)])
            p += len(u)
        order = np.argsort(give)
        parts, pos, k = [], 0, head
        for s in range(n):
            j = items[order[s]]
            t = self.items[j]
            if lead and s == 0:
                front = 0
                parts.append(t)
                self.count["starts"] += 1
            else:                                          # ... paragraph, a blank line or a line break, the item, the old blank line, paragraph ...
                q = int(places[s - lead])
                front = 1 if self.rng.random() < NEXT_LINE else 2
                sep = self.sep1 if front == 1 else self.sep
                parts += [w[k:q], sep, t]
                pos += q - k + len(sep)
                k = q
            here.append((pos, j, front))
            i, kinds = self.owner[j]
            if pos + len(t) <= L:                          # the whole item is inside the row: its facts are seen
                self.seen[i, kinds] += 1
                self.count["fact pieces"] += len(t)
                self.count["own paragraph"] += front == 2
                self.count["next line"] += front == 1
            else:
                self.count["cut"] += 1
            pos += len(t)
        parts.append(w[k:])
        return np.concatenate(parts)[:L]

    def evaluate(self, model=None, device=None, batch=256):
        """No quiz at the end of training (the tests are their own script, run on the saved model): what the run read."""
        lv, c = self.f.level, self.count
        out = {f"sightings level {v}": round(float(self.seen[lv == v].mean()), 2) for v in facts.LEVELS}
        out.update({"share of pieces in fact items": round(c["fact pieces"] / max(1, c["rows"] * (self.ctx + 1)), 4),
                    "rows that start with an item": round(c["starts"] / max(1, c["rows"]), 4),
                    "blank lines followed by a fact item": round(c["own paragraph"] / max(1, c["blank lines"]), 4),
                    "items on the next line, of all items inside a row": round(c["next line"] / max(1, c["next line"] + c["own paragraph"] + c["starts"]), 4),
                    "items cut at a row's end": c["cut"], "items a row": round(self.rate, 3),
                    "the plan was read this many times": round(self.dealt / max(1, len(self.items)), 4)})
        return out
