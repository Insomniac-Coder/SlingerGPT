// Builds the data pack for the analysis workflow (27 Nov) from the results site's data and definitions.
//   node dashboard/update.js && node research/492m/test50m/analysis/build_pack.js
// -> analysis/pack/{models.json, metrics.md, results_table.md, seed_pairs.md, one_change_pairs.md}
const fs = require("fs");
const ROOT = "D:/Code_secondary/llm-demo/", OUT = ROOT + "research/492m/test50m/analysis/pack/";
fs.mkdirSync(OUT, { recursive: true });
global.window = {}; eval(fs.readFileSync(ROOT + "dashboard/data/results.js", "utf8"));
const R = window.RESULTS;
const html = fs.readFileSync(ROOT + "dashboard/index.html", "utf8");
const METRICS = new Function("return " + html.match(/const METRICS = (\[[\s\S]*?\n\]);/)[1])();
const MK = Object.fromEntries(METRICS.map(m => [m.k, m]));
const IMP = ["does not separate the models", "minor", "matters", "matters most"];
const scored = R.models.filter(m => m.status === "scored");
const f = (k, v) => v === null || v === undefined ? "-" : (+v).toFixed(MK[k] ? MK[k].f : 1);
const label = m => `${m.name} (seed ${m.seed}; run \`${m.run}\`)`;

fs.writeFileSync(OUT + "models.json", JSON.stringify(R, null, 1));

let md = "# Every number on the new tests: what it measures, which way is better, how much it matters\n\n" +
  "All quiz numbers are % right out of 100 unless stated (guessing = 6.25 with 16 choices). Importance is the committee's real-use ranking (27 Nov).\n\n" +
  "| Key | Group | Name | Better | Importance | What it measures | Use |\n|---|---|---|---|---|---|---|\n";
for (const m of METRICS) md += `| \`${m.k}\` | ${m.g} | ${m.label} | ${m.better === "none" ? "for reference" : m.better} | ${IMP[m.imp]} | ${m.what} | ${m.judge} |\n`;
md += "\nOld tests (before 27 Nov, in `models.json` under `old`): the old far-back quiz (one wording, 16 story names, 300 questions), the old facts quiz (one new wording, book wrong answers from any people), the old seen vs never seen (all questions). Kept for comparison only.\n";
fs.writeFileSync(OUT + "metrics.md", md);

const imp = METRICS.filter(m => m.imp >= 2 && m.better !== "none");
let t = "# All scored models, the numbers that matter (new tests)\n\nOne row per run. Settings are in `models.json`.\n\n| Run | " + imp.map(m => m.label + " (" + m.better + ")").join(" | ") + " | Loss per letter |\n|" + "---|".repeat(imp.length + 2) + "\n";
for (const m of scored) t += `| ${label(m)} | ${imp.map(c => f(c.k, m.m[c.k])).join(" | ")} | ${f("loss", m.m.loss)} |\n`;
fs.writeFileSync(OUT + "results_table.md", t);

// the same design trained with different seeds
const by = {}; for (const m of scored) (by[m.name] = by[m.name] || []).push(m);
let s = "# Seed pairs on the new tests: the same design, only the seed changed\n\nThe difference is luck (seed 2 minus seed 1).\n\n";
const nums = METRICS.filter(m => m.better !== "none" || m.k === "note_no_note");
for (const [name, g] of Object.entries(by)) { if (g.length < 2) continue; g.sort((a, b) => a.seed - b.seed);
  s += `## ${name}\n\n| Number | Better | ${g.map(m => "seed " + m.seed).join(" | ")} | Difference |\n|---|---|${g.map(() => "---|").join("")}---|\n`;
  for (const c of nums) { const a = g[0].m[c.k], b = g[1].m[c.k];
    s += `| ${c.label} | ${c.better} | ${g.map(m => f(c.k, m.m[c.k])).join(" | ")} | ${a == null || b == null ? "-" : (b - a >= 0 ? "+" : "") + f(c.k, b - a)} |\n`; }
  s += "\n"; }
fs.writeFileSync(OUT + "seed_pairs.md", s);

// pairs of runs on the same seed that differ in 1 to 3 settings
const keys = Object.keys(scored[0].settings).filter(k => k !== "Seed");
let p = "# Runs on the same seed that differ in only a few settings\n\nThe closest thing to a controlled test of one change. The difference is B minus A, so a positive number means B is higher; check the \"Better\" direction. One run each, so luck applies (see `seed_pairs.md`). Note: `t50_B_experts` was trained before the speed fixes, so code also differs between it and later runs although its settings look the same.\n\n";
const show = METRICS.filter(m => m.imp >= 2 && m.better !== "none");
const pairs = [];
for (let i = 0; i < scored.length; i++) for (let j = i + 1; j < scored.length; j++) { const A = scored[i], B = scored[j];
  if (A.seed !== B.seed) continue;
  const diff = keys.filter(k => String(A.settings[k]) !== String(B.settings[k]));
  if (diff.length >= 1 && diff.length <= 3) pairs.push({ A, B, diff }); }
pairs.sort((x, y) => x.diff.length - y.diff.length);
for (const { A, B, diff } of pairs) {
  p += `## A: ${label(A)}\n## B: ${label(B)}\n\nSettings that differ: ${diff.map(k => `${k}: ${A.settings[k]} -> ${B.settings[k]}`).join("; ")}\n\n| Number | Better | A | B | B - A |\n|---|---|---|---|---|\n`;
  for (const c of show) { const a = A.m[c.k], b = B.m[c.k]; p += `| ${c.label} | ${c.better} | ${f(c.k, a)} | ${f(c.k, b)} | ${a == null || b == null ? "-" : (b - a >= 0 ? "+" : "") + f(c.k, b - a)} |\n`; }
  p += "\n"; }
fs.writeFileSync(OUT + "one_change_pairs.md", p);
console.log(`pack: ${scored.length} scored models, ${Object.values(by).filter(g => g.length > 1).length} seed pairs, ${pairs.length} few-change pairs`);
