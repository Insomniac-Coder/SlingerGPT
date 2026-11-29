// Builds the committee's data files (27 Nov) from runs.jsonl, evals.jsonl and the run queue log. No Python.
//   node build_committee_pack.js   -> work/scratch/committee/{runs_all.json, runs_table.md, seed_pairs.md, groups.md}
const fs = require("fs"), { execSync } = require("child_process");
const R = "D:/Code_secondary/llm-demo/research/", OUT = "D:/Code_secondary/llm-demo/work/scratch/committee/";
const rows = fs.readFileSync(R + "nls/logs/runs.jsonl", "utf8").split("\n").filter(l => l.trim()).map(l => JSON.parse(l));
const ev = {}; for (const l of fs.readFileSync(R + "492m/test50m/evals.jsonl", "utf8").split("\n")) if (l.trim()) { const d = JSON.parse(l); ev[d.name] = d; }
const qlog = fs.readFileSync(R + "nls/logs/queue.log", "utf8").split("\n");
const INVALID = { t50_E_engram_once_s2: 1, t50_DE_sink_engram: 1, t50_F_engram_loops_s2: 1 };   // owner, 26 Nov: Engram added on top
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const LABEL = {
  t50_A_dense: "dense feed-forward, whole text (test 1, no experts)", t50_B_experts: "16 experts, whole text (test 1, before the speed fixes)",
  t50_G_exact: "experts + exact copies of the biggest weights (test 2; owner: out)", t50_B2_new: "whole text, seed 1",
  t50_B2_s2: "whole text, seed 2", t50_C_local: "look back 256, seed 1", t50_C_s2: "look back 256, seed 2",
  t50_C2_local512: "look back 512, seed 1", t50_C2_s2: "look back 512, seed 2", t50_D_local_sink: "256 + sink",
  t50_whole_engram_once: "whole text + Engram once", t50_whole_engram_loops: "whole text + Engram every loop",
  t50_sink_engram_once: "256 + sink + Engram once", t50_sink_engram_loops: "256 + sink + Engram every loop",
  t50_pico50: "pico-style 50M (SlingerGPT pico design: plain, all global, 8-bit multiplies; first generation)",
  t50_sink512_engram_loops: "512 + sink + Engram every loop (old champion; Engram 6.9%, rate 0.055)",
  t50_sink512_engram_lr1: "old champion, Engram rate 0.011", t50_sink512_engram_reads2: "old champion, Engram read in loops 1 and 2 only",
  t50_sink512_engram_share98: "old champion, Engram share 9.8% (contender)", t50_sink512_engram_share98_lr10: "Engram share 9.8%, rate 0.11 (number 2), seed 1",
  t50_sink512_engram_kv2: "Engram share 9.5%, experts 67 wide, 2 key/value sets", t50_sink512_engram_share98_lr08: "Engram share 9.8%, rate 0.08",
  t50_sink512_engram_lr08: "old champion, Engram rate 0.08", t50_sink512_engram_share118_lr10: "Engram share 11.8%, rate 0.11 (champion), seed 1",
  t50_sink512_engram_share98_lr095: "Engram share 9.8%, rate 0.095", t50_sink512_engram_share118_lr095: "Engram share 11.8%, rate 0.095",
  t50_sink512_engram_share137_lr10: "Engram share 13.7%, rate 0.11", t50_sink512_engram_share118_lr10_s2: "champion, seed 2",
  t50_sink512_engram_share98_lr10_s2: "number 2, seed 2",
};
const names = [...new Set(rows.filter(r => r.name && r.name.startsWith("t50_")).map(r => r.name))].filter(n => !INVALID[n]);
const all = [];
for (const n of names) {
  const r = rows.filter(x => x.name === n).pop(), c = r.config, a = c.args || {}, f = r.evals.facts, e = ev[n] || null;
  const lv = (pre, l) => 100 * mean(Object.keys(f).filter(k => k.startsWith(pre) && k.endsWith(`level ${l}`)).map(k => f[k]));
  const q = qlog.filter(l => l.includes(`${n}@`) && l.includes("start to finish")).pop() || "";
  const hot = (q.match(/hottest (\d+) C/) || [])[1];
  const W = c.width || 384;
  const engW = c.engram ? 512 * c.engram_slots + 2 * 512 * W + 6 * W : 0;   // tables + joining weights (k, v) + 2 norms + short convolution
  all.push({
    name: n, label: LABEL[n] || n, seed: c.seed, plan: c,
    settings: {
      design: c.mech ? "4+11 looped (loopslot5)" : "plain (base.Model)", layers: c.layers, width: c.width, heads: c.heads, kv_heads: c.kv_heads || c.heads,
      ffn: c.ffn, experts: c.experts || 0, expert_width: c.experts ? c.ffn / c.experts : null, look_back: c.local_window || "whole text",
      sink: !!c.attn_sink, engram_rows: c.engram ? c.engram_slots : 0, engram_weights: engW,
      engram_reads: !c.engram ? 0 : a.engram_loops === true ? 4 : a.engram_loops ? a.engram_loops : 1,
      engram_rate: c.engram ? +((c.engram_lr || 5) * (c.lr || 0.002)).toFixed(4) : null, main_rate: c.lr, weight_decay: c.wd === undefined ? 0.1 : c.wd,
      eight_bit: !!c.fp8,
    },
    scores: {
      loss_per_letter: r.per_letter, final_loss_per_piece: r.final, near_loss: e && e.near_loss, far_loss: e && e.far_loss,
      far_back_right_pct: e && { 100: 100 * e.far_back["100"].right, 400: 100 * e.far_back["400"].right, 900: 100 * e.far_back["900"].right },
      far_back_logp_among_16: e && { 100: e.far_back["100"].logp_among_16, 400: e.far_back["400"].logp_among_16, 900: e.far_back["900"].logp_among_16 },
      facts_new_wording_pct: { "seen 166 (level 100)": lv("forward", 100), "seen 50 (level 30)": lv("forward", 30), "seen 27 (level 16)": lv("forward", 16),
        "seen 7 (level 4)": lv("forward", 4), "seen 3 (level 2)": lv("forward", 2), "seen 2 (level 1)": lv("forward", 1), "never seen (level 0)": lv("forward", 0) },
      facts_training_wording_pct: { "seen 166": lv("familiar ", 100), "seen 50": lv("familiar ", 30), "seen 27": lv("familiar ", 16) },
      seen_vs_never_auroc: f["auroc seen30+ vs never"], confidence_seen_30plus: f["confidence seen level 30+"], confidence_never_seen: f["confidence never seen"],
      facts_raw: f,
    },
    cost: { training_minutes: r.seconds / 60, steps: r.steps, tokens: r.tokens, tokens_per_s: r.tokens_per_s, peak_GB: r.peak_GB,
      training_program_count_M: r.parameters_M, hottest_C: hot ? +hot : null },
    curve_tokens_loss_seconds: r.curve,
  });
}
fs.writeFileSync(OUT + "runs_all.json", JSON.stringify(all, null, 1));
const p = (v, d = 1) => v === null || v === undefined ? "-" : (+v).toFixed(d);
let md = "# Every valid 50M run: settings and the standard scores\n\nBuilt by `work/scratch/tools/build_committee_pack.js` from `research/nls/logs/runs.jsonl` and `research/492m/test50m/evals.jsonl`. Full records (every quiz cell, training curve, plan): `runs_all.json`. Runs ruled invalid by the owner (an Engram added on top of the size) are left out.\n\n";
md += "| Run | Seed | Look back | Sink | Engram rows | Engram reads | Engram rate | Expert width | KV sets | Loss/letter | Near | Far | Back 100 % | Back 400 % | Back 900 % | Facts 166 % | Facts 50 % | Facts 27 % | Training wording 166 % | Seen vs never | Minutes | GB |\n|" + "---|".repeat(22) + "\n";
for (const o of all) { const s = o.settings, c = o.scores;
  md += `| ${o.label} (\`${o.name}\`) | ${o.seed} | ${s.look_back} | ${s.sink ? "yes" : "no"} | ${s.engram_rows || "-"} | ${s.engram_reads || "-"} | ${s.engram_rate === null ? "-" : s.engram_rate} | ${s.expert_width === null ? "-" : s.expert_width} | ${s.kv_heads} | ${p(c.loss_per_letter, 4)} | ${p(c.near_loss, 4)} | ${p(c.far_loss, 4)} | ${c.far_back_right_pct ? p(c.far_back_right_pct[100]) : "-"} | ${c.far_back_right_pct ? p(c.far_back_right_pct[400]) : "-"} | ${c.far_back_right_pct ? p(c.far_back_right_pct[900]) : "-"} | ${p(c.facts_new_wording_pct["seen 166 (level 100)"])} | ${p(c.facts_new_wording_pct["seen 50 (level 30)"])} | ${p(c.facts_new_wording_pct["seen 27 (level 16)"])} | ${p(c.facts_training_wording_pct["seen 166"])} | ${p(c.seen_vs_never_auroc, 3)} | ${p(o.cost.training_minutes)} | ${p(o.cost.peak_GB)} |\n`; }
fs.writeFileSync(OUT + "runs_table.md", md);
// seed pairs: every score, including the smoother log-probability measures
const pairs = [["t50_B2_new", "t50_B2_s2", "whole text"], ["t50_C_local", "t50_C_s2", "look back 256"], ["t50_C2_local512", "t50_C2_s2", "look back 512"],
  ["t50_sink512_engram_share118_lr10", "t50_sink512_engram_share118_lr10_s2", "champion (Engram 11.8%, rate 0.11)"],
  ["t50_sink512_engram_share98_lr10", "t50_sink512_engram_share98_lr10_s2", "number 2 (Engram 9.8%, rate 0.11)"]];
const get = (o, k) => { const c = o.scores; const m = { "loss per letter": c.loss_per_letter, "near loss": c.near_loss, "far loss": c.far_loss,
  "back 100 right %": c.far_back_right_pct && c.far_back_right_pct[100], "back 400 right %": c.far_back_right_pct && c.far_back_right_pct[400],
  "back 900 right %": c.far_back_right_pct && c.far_back_right_pct[900], "back 100 log-prob": c.far_back_logp_among_16 && c.far_back_logp_among_16[100],
  "back 400 log-prob": c.far_back_logp_among_16 && c.far_back_logp_among_16[400], "facts 166 %": c.facts_new_wording_pct["seen 166 (level 100)"],
  "facts 50 %": c.facts_new_wording_pct["seen 50 (level 30)"], "facts 27 %": c.facts_new_wording_pct["seen 27 (level 16)"],
  "facts 7 %": c.facts_new_wording_pct["seen 7 (level 4)"], "facts never seen % (chance 6.25)": c.facts_new_wording_pct["never seen (level 0)"],
  "training wording 166 %": c.facts_training_wording_pct["seen 166"], "seen vs never (AUROC)": c.seen_vs_never_auroc,
  "confidence seen 30+": c.confidence_seen_30plus, "confidence never seen": c.confidence_never_seen }; return m[k]; };
const K = ["loss per letter", "near loss", "far loss", "back 100 right %", "back 400 right %", "back 900 right %", "back 100 log-prob", "back 400 log-prob",
  "facts 166 %", "facts 50 %", "facts 27 %", "facts 7 %", "facts never seen % (chance 6.25)", "training wording 166 %", "seen vs never (AUROC)", "confidence seen 30+", "confidence never seen"];
let sp = "# Luck: the same settings trained twice, only the seed changed (seed 1 / seed 2 / difference)\n\nA seed sets both the starting weights and the order of the training text and facts. Both seeds of a pair see every fact the same number of times (exposure counts in `runs_all.json`). Log-prob = the average log-probability of the right name among the 16 (closer to 0 is better; a smoother measure than right/wrong).\n\n| Score | " + pairs.map(x => x[2]).join(" | ") + " |\n|---|" + pairs.map(() => "---|").join("") + "\n";
for (const k of K) { sp += `| ${k} | ` + pairs.map(([a, b]) => { const x = all.find(o => o.name === a), y = all.find(o => o.name === b);
  if (!x || !y) return "(not run yet)"; const u = get(x, k), v = get(y, k); if (u === null || u === undefined || v === null || v === undefined) return "-";
  const d = /loss|AUROC|confidence|log-prob/.test(k) ? 4 : 1; return `${(+u).toFixed(d)} / ${(+v).toFixed(d)} / ${(v - u >= 0 ? "+" : "") + (v - u).toFixed(d)}`; }).join(" | ") + " |\n"; }
fs.writeFileSync(OUT + "seed_pairs.md", sp);
fs.writeFileSync(OUT + "groups.md", "# Patterns over groups of runs (mean [lowest..highest]); built by work/scratch/tools/patterns.js\n\nScores: loss = loss per letter, fb100/fb400 = far-back quiz % right, f166/f50/f27 = facts in new wording %, tw = training wording at 166 %, svn = seen vs never seen (AUROC). Groups with n=1 are a single run.\n\n```\n" + execSync("node D:/Code_secondary/llm-demo/work/scratch/tools/patterns.js").toString() + "```\n");
console.log("wrote", all.length, "runs");
