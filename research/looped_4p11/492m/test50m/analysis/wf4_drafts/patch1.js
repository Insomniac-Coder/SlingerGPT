const fs = require("fs");
let s = fs.readFileSync("evals3.py", "utf8");
const rep = (a, b) => { if (!s.includes(a)) throw new Error("missing: " + a.slice(0, 80)); if (s.split(a).length !== 2) throw new Error("not unique: " + a.slice(0, 80)); s = s.replace(a, () => b); };
rep(`from collections import Counter
`, ``);
// tf: nothing to score
rep(`    lens, spans = np.array([len(s) for s in seqs]), np.asarray(spans)
    assert spans.min() >= 1`, `    if not len(seqs):
        return np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    lens, spans = np.array([len(s) for s in seqs]), np.asarray(spans)
    assert spans.min() >= 1`);
// decode: each prompt in the first shape it fits
const d0 = s.indexOf("@torch.no_grad()\ndef decode(");
const d1 = s.indexOf("def piece_kinds(");
if (d0 < 0 || d1 < 0) throw new Error("decode");
s = s.slice(0, d0) + `@torch.no_grad()
def decode(m, prompts, steps):
    """The model's own first answer: \`steps\` pieces after each prompt, each the top piece after the ones before (no
    sampling). Returns the pieces (len(prompts), steps) and their log-probabilities. Each prompt goes into the first
    shape that holds it and its answer."""
    shapes = (SHAPES["short"], SHAPES["long"])
    lens = np.array([len(p) for p in prompts])
    ids, lps = np.zeros((len(prompts), steps), dtype=np.int64), np.zeros((len(prompts), steps))
    assert lens.max() + steps <= shapes[-1][1], "a prompt and its answer do not fit the widest shape"
    fits = np.array([next(j for j, (_, w) in enumerate(shapes) if n + steps <= w) for n in lens])
    for j, (rows, width) in enumerate(shapes):
        idx = np.flatnonzero(fits == j)
        ar = torch.arange(rows, device=DEV)
        for at in range(0, len(idx), rows):
            fill = idx[np.arange(at, at + rows).clip(max=len(idx) - 1)]   # the last batch: its last row again
            x = np.zeros((rows, width), dtype=np.int64)
            for r, k in enumerate(fill):
                x[r, : lens[k]] = prompts[k]
            xb, last = torch.from_numpy(x).to(DEV), torch.from_numpy(lens[fill] - 1).to(DEV)
            n = min(rows, len(idx) - at)
            for s in range(steps):
                lp, a = F.log_softmax(m.head(m.feats(xb)[ar, last + s]).float(), -1).max(1)
                xb[ar, last + s + 1] = a
                ids[fill[:n], s], lps[fill[:n], s] = a[:n].cpu().numpy(), lp[:n].double().cpu().numpy()
    return ids, lps


` + s.slice(d1);
rep(`                    truth = pools.lay(both(told(a, i, v), told(a, o1, v1)), lead=lead)
                    far = pools.lay(gaps[int(rng.integers(len(gaps)))], truth, lead="")
                    todo = [(0, "", v, 0), (1, truth, v, 0), (4, far, v, 0), (5, far[len(truth):].lstrip(), v, 0)]`,
`                    truth, gap = pools.lay(both(told(a, i, v), told(a, o1, v1)), lead=lead), gaps[int(rng.integers(len(gaps)))]
                    far = pools.lay(gap, truth, lead="")   # the passage, a blank line, ordinary text
                    todo = [(0, "", v, 0), (1, truth, v, 0), (4, far, v, 0), (5, gap, v, 0)]`);
rep(`"training text": "facts2" if lead == pools.LEAD and "facts2" in cfg.get("mix", {}) else "before 28 Nov",`, `"training text": "facts2" if "facts2" in cfg.get("mix", {}) else "before 28 Nov",`);
rep(`        read = sum(1 for _ in log.open(encoding="utf-8")) if log.exists() else 0`, `        read = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0`);
fs.writeFileSync("evals3.py", s);
let p = fs.readFileSync("pools.py", "utf8");
const a = `    """A fact item or a test prompt as it stands in a row: at the very start, or after \`before\`, as a paragraph of
    its own (join "\n\n", as the training text does it), on the next line ("\n") or on the same line (" ").
    Cut the whole string into pieces in ONE call, so that a test sees the pieces a training row would have."""`;
if (!p.includes(a)) throw new Error("lay doc");
p = p.replace(a, () => `    """A fact item or a test prompt as it stands in a row: at the very start, or after \`before\`: as a paragraph of
    its own (join: a blank line, as the training text does it), on the next line (join: one line break) or on the
    same line (join: a space). \`lead\` goes in front of it at the start of a line, never on the same line.
    Cut the whole string into pieces in ONE call, so that a test sees the pieces a training row would have."""`);
fs.writeFileSync("pools.py", p);
console.log("patched");
