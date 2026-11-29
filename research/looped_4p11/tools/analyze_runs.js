// Every valid 50M run with its settings and scores, for the whiteboard analysis (27 Nov). node analyze_runs.js
const fs = require("fs");
const R = "D:/Code_secondary/llm-demo/research/";
const rows = fs.readFileSync(R + "nls/logs/runs.jsonl", "utf8").split("\n").filter(l => l.trim()).map(l => JSON.parse(l));
const ev = {}; for (const l of fs.readFileSync(R + "492m/test50m/evals.jsonl", "utf8").split("\n")) if (l.trim()) { const d = JSON.parse(l); ev[d.name] = d; }
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const INVALID = new Set(["t50_E_engram_once_s2", "t50_DE_sink_engram", "t50_F_engram_loops_s2"]);   // owner, 26 Nov
const names = [...new Set(rows.filter(r => r.name && r.name.startsWith("t50_")).map(r => r.name))].filter(n => !INVALID.has(n));
const out = [];
for (const n of names) {
  const r = rows.filter(x => x.name === n).pop(), c = r.config, a = c.args || {}, f = r.evals.facts, e = ev[n];
  const lv = (pre, l) => 100 * mean(Object.keys(f).filter(k => k.startsWith(pre) && k.endsWith(`level ${l}`)).map(k => f[k]));
  const eng = c.engram ? (512 * c.engram_slots + 395520) / (r.parameters_M * 1e6 - (c.mech ? 0 : 0)) : 0;
  out.push({
    name: n, seed: c.seed, mech: c.mech || "plain", win: c.local_window || 0, sink: !!c.attn_sink, kv: c.kv_heads || c.heads,
    ffn: c.ffn, wide: c.experts ? c.ffn / c.experts : null, rows: c.engram ? c.engram_slots : 0,
    reads: !c.engram ? 0 : a.engram_loops === true ? 4 : a.engram_loops ? a.engram_loops : 1,
    erate: c.engram ? +((c.engram_lr || 5) * c.lr).toFixed(4) : 0, lr: c.lr, wd: c.wd,
    loss: r.per_letter, near: e ? e.near_loss : null, far: e ? e.far_loss : null,
    fb100: e ? 100 * e.far_back["100"].right : null, fb400: e ? 100 * e.far_back["400"].right : null,
    f166: lv("forward", 100), f50: lv("forward", 30), f27: lv("forward", 16), tw: lv("familiar ", 100),
    svn: f["auroc seen30+ vs never"], min: r.seconds / 60,
  });
}
const fmt = v => v === null ? "-" : typeof v === "number" ? (Math.abs(v) < 1 ? v.toFixed(4) : v.toFixed(1)) : String(v);
const cols = Object.keys(out[0]);
console.log(cols.join("\t")); for (const o of out) console.log(cols.map(k => fmt(o[k])).join("\t"));
