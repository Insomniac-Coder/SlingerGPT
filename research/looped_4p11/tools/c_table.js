// C-format rows for saved runs: node c_table.js NAME... (reads runs.jsonl and evals.jsonl; no Python)
const fs = require("fs");
const R = "D:/Code_secondary/llm-demo/research/";
const rows = fs.readFileSync(R + "nls/logs/runs.jsonl", "utf8").split("\n").filter(l => l.trim()).map(l => JSON.parse(l));
const ev = {}; for (const l of fs.readFileSync(R + "492m/test50m/evals.jsonl", "utf8").split("\n")) if (l.trim()) { const d = JSON.parse(l); ev[d.name] = d; }
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const names = process.argv.slice(2), out = {};
for (const n of names) {
  const r = rows.filter(x => (x.key || "").includes(`save="${n}"`) || x.name === n).pop(); const f = r.evals.facts; const e = ev[n];
  const lv = (pre, l) => (100 * mean(Object.keys(f).filter(k => k.startsWith(pre) && k.endsWith(`level ${l}`)).map(k => f[k]))).toFixed(1) + "%";
  const c = {
    "Loss per letter (lower is better)": r.per_letter.toFixed(4),
    "Near loss (lower is better)": e ? e.near_loss.toFixed(4) : "not scored",
    "Far loss (lower is better)": e ? e.far_loss.toFixed(4) : "not scored",
    "Far-back quiz, 100 back": e ? (100 * e.far_back["100"].right).toFixed(1) + "%" : "-",
    "Far-back quiz, 400 back": e ? (100 * e.far_back["400"].right).toFixed(1) + "%" : "-",
    "Far-back quiz, 900 back (chance 6.25%)": e ? (100 * e.far_back["900"].right).toFixed(1) + "%" : "-",
    "Facts seen 166 times": lv("forward", 100), "Facts seen 50 times": lv("forward", 30), "Facts seen 27 times": lv("forward", 16),
    "Facts seen 166 times, asked in training wording": lv("familiar ", 100),
    "Seen vs never seen (0.5 = can't tell)": f["auroc seen30+ vs never"].toFixed(3),
    "Training time": (r.seconds / 60).toFixed(1) + " min", "Memory": r.peak_GB.toFixed(1) + " GB", "Size (parameters_M)": r.parameters_M,
  };
  for (const a of ["year", "book", "town", "job"]) { c[`166x ${a} new`] = (100 * f[`forward ${a} level 100`]).toFixed(1); c[`166x ${a} training`] = (100 * f[`familiar ${a} level 100`]).toFixed(1); }
  out[n] = c;
}
const keys = Object.keys(out[names[0]]);
console.log("| Score | " + names.join(" | ") + " |"); console.log("|---|" + names.map(() => "---|").join(""));
for (const k of keys) console.log(`| ${k} | ` + names.map(n => out[n][k]).join(" | ") + " |");
