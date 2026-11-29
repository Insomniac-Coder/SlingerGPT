# Notes in front of a fact (27 Nov; the smallest form of search-native pretraining, arXiv 2611.26809).
# One document: a fact about a made-up person, then 0-6 sentences about other people, then the same fact again in
# other training words. Every value is drawn fresh for its document, so memory cannot know it: only reading the
# earlier sentence gives it. The people are never the quiz's people; nothing counts as a sighting.
# Specified by the analysis workflow (research/492m/test50m/analysis/wf1_results.json, extra run 4); used with
# "mix": {"facts": 0.1, "notes": 0.05} (nls_lab.py loads research/nls/mech/<name>.py and its Source class).
import numpy as np

import facts


class Source(facts.FactSource):
    def __init__(self, tok, ctx, seed=0):
        self.f, self.ctx, self.encode = facts.Facts(3000, 0, seed=777), ctx, facts.tokenizer(tok)
        quiz = set(facts.Facts(6000, 1000).names)   # the quiz's people (FactSource's defaults)
        self.pool = [i for i, n in enumerate(self.f.names) if n not in quiz]
        self.rng = np.random.default_rng(seed + 500)
        self.seen = np.zeros((len(self.f.names), 4), dtype=np.int32)
        self.passes = 0
        self._deal()

    def _line(self, i, attr=None, value=None, skip=None):
        # a name-first training sentence about person i -> (sentence, kind, value, which wording)
        f, rng = self.f, self.rng
        if attr is None:
            attr = facts.ATTRS[int(rng.integers(4))]
            value = {'town': str(rng.choice(f.towns)), 'year': str(rng.integers(1700, 2000)),
                     'job': str(rng.choice(facts.JOBS)),
                     'book': f'The {rng.choice(facts.ADJ)} {rng.choice(facts.NOUN)}'}[attr]
        forms = facts.TRAIN[attr][0]
        k = int(rng.choice([j for j in range(len(forms)) if j != skip]))
        name = f.full(int(i))
        return forms[k].format(n=name, p=name + "'s", v=value), attr, value, k

    def _deal(self):
        rng, texts, owners = self.rng, [], []
        for i in rng.permutation(self.pool):
            note, attr, value, k = self._line(i)
            others = [self._line(j)[0] for j in rng.choice(self.pool, int(rng.integers(0, 7))) if j != i]
            again = self._line(i, attr, value, skip=k)[0]
            texts.append(' ' + ' '.join([note] + others + [again]) + '\n\n')
            owners.append(int(i))
        ids = self.encode(texts)
        self.docs = [(i, [], np.asarray(t, dtype=np.int64), len(t) - 1) for i, t in zip(owners, ids)]
        self.cursor, self.passes = 0, self.passes + 1

    def evaluate(self, model, device, batch=256):
        return {}   # needed: nls_lab.py calls this before the model is saved; the facts quiz does not fit these people
