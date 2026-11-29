// Tonight's extra runs (asked for by workflow 1) and the runs they are judged against, on the numbers that matter,
// for workflow 2 and the report. node research/492m/test50m/analysis/build_extra_runs.js -> analysis/extra_runs.md
const fs = require("fs");
const ROOT = "D:/Code_secondary/llm-demo/", A = ROOT + "research/492m/test50m/analysis/";
global.window = {}; eval(fs.readFileSync(ROOT + "dashboard/data/results.js", "utf8"));
const M = Object.fromEntries(window.RESULTS.models.map(m => [m.run, m]));
const COLS = [["facts_166", "Facts 166"], ["facts_50", "Facts 50"], ["facts_27", "Facts 27"], ["facts_7", "Rare facts 7"],
  ["made_confident", "Confident made-up % (lower)"], ["made_svn", "Seen vs never seen"], ["note_right_near", "Right with the right note"],
  ["note_help_near", "Note just before helps by"], ["note_worse", "Right note made it wrong % (lower)"], ["note_help_far", "Note 100 words earlier helps by"],
  ["note_never_right_near", "Never-seen people right with the note"], ["note_copies_wrong", "Copies a wrong note % (lower)"],
  ["fb_100", "Far-back 100"], ["fb_400", "Far-back 400"], ["training_wording_166", "Training wording"], ["loss", "Loss per letter (lower)"]];
const f = (k, v) => v == null ? "-" : (+v).toFixed(k === "loss" ? 4 : k === "made_svn" ? 3 : 1);
const GROUPS = [
  ["1-2. The control: 512 + sink, no Engram (seeds 1 and 2)", ["t50_sink512_noengram", "t50_sink512_noengram_s2", "t50_D_local_sink", "t50_C2_local512", "t50_C2_s2", "t50_sink512_engram_share98_lr10", "t50_sink512_engram_share98_lr10_s2"]],
  ["3. Dense feed-forward with the Engram", ["t50_sink512_engram_share98_lr10_dense", "t50_sink512_engram_share98_lr10", "t50_A_dense", "t50_B2_new"]],
  ["4. Notes in the training text", ["t50_sink512_engram_share98_lr10_notes", "t50_sink512_engram_share98_lr10", "t50_sink512_engram_share98_lr10_s2"]],
  ["5. 2 key/value sets, seed 2", ["t50_sink512_engram_kv2_s2", "t50_sink512_engram_kv2"]],
  ["6. Loop-matched Engram, seed 2", ["t50_sink512_engram_share98_loopmatched_s2", "t50_sink512_engram_share98_loopmatched"]],
];
let md = "# Tonight's extra runs (27-28 Nov), asked for by workflow 1\n\nEach group: the new run(s) first, then the runs it is judged against. New tests; out of 100 unless stated.\n\n";
for (const [title, runs] of GROUPS) {
  md += `## ${title}\n\n| Run | Seed | Status | ${COLS.map(c => c[1]).join(" | ")} |\n|---|---|---|${COLS.map(() => "---").join("|")}|\n`;
  for (const r of runs) { const m = M[r]; if (!m) { md += `| ${r} | - | missing | ${COLS.map(() => "-").join(" | ")} |\n`; continue; }
    md += `| ${m.name} (\`${r}\`) | ${m.seed} | ${m.status} | ${COLS.map(([k]) => f(k, m.m[k])).join(" | ")} |\n`; }
  md += "\n";
}
// seed pairs among tonight's runs
md += "## New seed pairs (seed 2 minus seed 1)\n\n| Design | " + COLS.map(c => c[1]).join(" | ") + " |\n|---|" + COLS.map(() => "---").join("|") + "|\n";
for (const [a, b] of [["t50_sink512_noengram", "t50_sink512_noengram_s2"], ["t50_sink512_engram_kv2", "t50_sink512_engram_kv2_s2"], ["t50_sink512_engram_share98_loopmatched", "t50_sink512_engram_share98_loopmatched_s2"]]) {
  if (!M[a] || !M[b] || M[b].status !== "scored") continue;
  md += `| ${M[a].name} | ${COLS.map(([k]) => M[a].m[k] == null || M[b].m[k] == null ? "-" : ((M[b].m[k] - M[a].m[k] >= 0 ? "+" : "") + f(k, M[b].m[k] - M[a].m[k]))).join(" | ")} |\n`;
}
fs.writeFileSync(A + "extra_runs.md", md);
console.log("extra_runs.md written");
