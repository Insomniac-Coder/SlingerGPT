// Whiteboard analysis (27 Nov): luck from every seed pair, then patterns over groups of runs (mean, lowest, highest).
const { execSync } = require("child_process");
const txt = execSync("node D:/Code_secondary/llm-demo/work/scratch/tools/analyze_runs.js").toString().trim().split("\n");
const head = txt[0].split("\t"), R = txt.slice(1).map(l => Object.fromEntries(l.split("\t").map((v, i) => [head[i], isNaN(+v) ? v : +v])));
const by = n => R.find(r => r.name === n);
const S = ["loss", "fb100", "fb400", "f166", "f50", "f27", "tw", "svn"];
console.log("== seed pairs: seed 2 minus seed 1");
for (const [a, b, label] of [["t50_B2_new", "t50_B2_s2", "whole text"], ["t50_C_local", "t50_C_s2", "look back 256"],
  ["t50_C2_local512", "t50_C2_s2", "look back 512"], ["t50_sink512_engram_share118_lr10", "t50_sink512_engram_share118_lr10_s2", "champion"]]) {
  const x = by(a), y = by(b); if (!x || !y) continue;
  console.log(label.padEnd(14), S.map(s => `${s} ${(y[s] - x[s]).toFixed(s === "loss" ? 4 : s === "svn" ? 3 : 1)}`).join(" | "));
}
const group = (label, pick) => {
  const g = R.filter(pick); if (!g.length) return;
  const st = s => { const v = g.map(r => r[s]); const m = v.reduce((p, q) => p + q, 0) / v.length;
    const d = s === "loss" ? 4 : s === "svn" ? 3 : 1; return `${s} ${m.toFixed(d)} [${Math.min(...v).toFixed(d)}..${Math.max(...v).toFixed(d)}]`; };
  console.log(`${label.padEnd(34)} n=${g.length} | ` + S.map(st).join(" | "));
};
const L5 = r => r.mech === "loopslot5";
console.log("\n== Engram or not (4+11 runs; mean [lowest..highest])");
group("no Engram", r => L5(r) && !r.rows);
group("Engram once", r => L5(r) && r.rows && r.reads === 1);
group("Engram every loop", r => L5(r) && r.rows && r.reads === 4);
console.log("\n== look-back (no Engram, 4+11)");
group("whole text", r => L5(r) && !r.rows && r.win === 0 && r.name !== "t50_A_dense");
group("look back 256, no sink", r => L5(r) && !r.rows && r.win === 256 && r.sink !== "true");
group("look back 256 + sink", r => L5(r) && !r.rows && r.win === 256 && r.sink === "true");
group("look back 512, no sink", r => L5(r) && !r.rows && r.win === 512);
console.log("\n== Engram rate (512 + sink + Engram every loop, 3 key/value sets)");
for (const e of [0.011, 0.055, 0.08, 0.095, 0.11]) group(`rate ${e}`, r => L5(r) && r.win === 512 && r.reads === 4 && r.kv === 3 && r.erate === e);
console.log("\n== Engram share at rate 0.11 (512 + sink + every loop)");
for (const w of [64, 62, 60]) group(`each expert ${w} wide`, r => L5(r) && r.win === 512 && r.reads === 4 && r.erate === 0.11 && r.wide === w);
console.log("\n== Engram share at rate 0.055 (512 + sink + every loop, 3 kv)");
for (const w of [67, 64]) group(`each expert ${w} wide`, r => L5(r) && r.win === 512 && r.reads === 4 && r.erate === 0.055 && r.kv === 3 && r.wide === w);
