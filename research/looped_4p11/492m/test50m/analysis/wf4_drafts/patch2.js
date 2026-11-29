const fs = require("fs");
let s = fs.readFileSync("evals3.py", "utf8");
const rep = (a, b) => { if (s.split(a).length !== 2) throw new Error("not exactly once: " + a.slice(0, 70)); s = s.replace(a, () => b); };
rep(`    ids, lps = np.zeros((len(prompts), steps), dtype=np.int64), np.zeros((len(prompts), steps))
    assert lens.max() + steps <= shapes[-1][1], "a prompt and its answer do not fit the widest shape"`,
`    ids, lps = np.zeros((len(prompts), steps), dtype=np.int64), np.zeros((len(prompts), steps))
    if not len(prompts):
        return ids, lps
    assert lens.max() + steps <= shapes[-1][1], "a prompt and its answer do not fit the widest shape"`);
rep(`pieces. 3. (--base) no far-back planting sentence in the ordinary text, and a count of the everyday English the
    test wordings share with it (a report: the rule covers the made-up fact text)."""`,
`pieces. 3. (--base) none of the 16 far-back names in the ordinary text, and a count of the everyday English the
    test wordings share with it (a report: the rule covers the made-up fact text)."""`);
rep(`            part = np.asarray(data[at:at + 2_000_004])
            for g, c in pools.scan(part, mine).items():`, `            chunk = np.asarray(data[at:at + 2_000_004])
            for g, c in pools.scan(chunk, mine).items():`);
rep(`                here = np.ones(len(part) - len(x) + 1, dtype=bool)
                for k, piece in enumerate(x):
                    here &= part[k:len(part) - len(x) + 1 + k] == piece`, `                here = np.ones(len(chunk) - len(x) + 1, dtype=bool)
                for k, piece in enumerate(x):
                    here &= chunk[k:len(chunk) - len(x) + 1 + k] == piece`);
fs.writeFileSync("evals3.py", s);
console.log("ok");
