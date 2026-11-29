const fs = require("fs");
let s = fs.readFileSync("evals3.py", "utf8");
const rep = (a, b) => { if (s.split(a).length !== 2) throw new Error("not exactly once: " + a.slice(0, 70)); s = s.replace(a, () => b); };
const a0 = s.indexOf("    # the old number, for comparison with the 38 runs scored by evals2");
const a1 = s.indexOf("    return out, {\"made_meta\"");
if (a0 < 0 || a1 < a0) throw new Error("old number");
s = s.slice(0, a0) + s.slice(a1);
rep(`import evals2 as e2  # noqa: E402  (candidates, among, engram_off, NAMES; through it evals.load, the paths, the GPU/CPU switch)`,
    `import evals2 as e2  # noqa: E402  (engram_off, NAMES; through it evals.load, facts.py, the paths, the GPU/CPU switch)`);
fs.writeFileSync("evals3.py", s);
console.log("ok", s.split("\n").length);
