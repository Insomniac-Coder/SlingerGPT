// The winner rule on the new tests (27 Nov): points 0-10 per ability (best model 10, worst 0, linear), weighted
// facts 40%, confident made-up answers 30%, using what is in front 30% (far-back 100/400 mean, how much a right note
// just before helps, how often a right note made a right answer wrong; equal parts). node evals2_score.js
const fs = require("fs");
const ev = {};
for (const l of fs.readFileSync("D:/Code_secondary/llm-demo/research/492m/test50m/evals2.jsonl", "utf8").split("\n").filter(Boolean)) { const j = JSON.parse(l); if (!j.engram_off) ev[j.name] = j; }
const names = Object.keys(ev);
const v = n => { const e = ev[n], s = e.note["seen (7-166 sightings)"];
  return { facts: (e.facts["level 100"].right + e.facts["level 30"].right + e.facts["level 16"].right) / 3 * 100,
           made: e.made_up["confident made-up answers (over 50% on one answer)"] * 100,
           far: (e.far_back["100"].right + e.far_back["400"].right) / 2 * 100,
           help: (s.right["right note"] - s.right["no note"]) * 100, worse: s["made worse by a right note"] * 100 }; };
const raw = Object.fromEntries(names.map(n => [n, v(n)]));
const pts = (k, higher) => { const xs = names.map(n => raw[n][k]); const lo = Math.min(...xs), hi = Math.max(...xs);
  return Object.fromEntries(names.map(n => [n, 10 * (higher ? raw[n][k] - lo : hi - raw[n][k]) / (hi - lo)])); };
const P = { facts: pts("facts", true), made: pts("made", false), far: pts("far", true), help: pts("help", true), worse: pts("worse", false) };
const rows = names.map(n => { const front = (P.far[n] + P.help[n] + P.worse[n]) / 3;
  return [n, P.facts[n], P.made[n], front, 0.4 * P.facts[n] + 0.3 * P.made[n] + 0.3 * front]; }).sort((a, b) => b[4] - a[4]);
rows.forEach((r, i) => console.log([i + 1, r[0], ...r.slice(1).map(x => x.toFixed(1))].join(" | ")));
