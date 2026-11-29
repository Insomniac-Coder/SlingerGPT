// Tables of the new tests (evals2.jsonl; the last entry per model) with loss per letter, minutes and memory from the
// training log (research/nls/logs/runs.jsonl). Usage: node evals2_table.js > research/492m/test50m/results_newtests.md
const fs = require("fs");
const R = "D:/Code_secondary/llm-demo/";
const NAMES = [   // [run, plain name], in the order of the tests
  ["t50_A_dense", "dense feed-forward, whole text (no experts)"], ["t50_B_experts", "16 experts, whole text (before the speed fixes)"],
  ["t50_G_exact", "experts + exact copies"], ["t50_B2_new", "whole text, seed 1"], ["t50_B2_s2", "whole text, seed 2"],
  ["t50_C_local", "look back 256, seed 1"], ["t50_C_s2", "look back 256, seed 2"], ["t50_C2_local512", "look back 512, seed 1"],
  ["t50_C2_s2", "look back 512, seed 2"], ["t50_D_local_sink", "256 + sink"], ["t50_whole_engram_once", "whole text + Engram once"],
  ["t50_whole_engram_loops", "whole text + Engram every loop"], ["t50_sink_engram_once", "256 + sink + Engram once"],
  ["t50_sink_engram_loops", "256 + sink + Engram every loop"], ["t50_pico50", "pico-style 50M"],
  ["t50_sink512_engram_loops", "512 + sink + Engram every loop, share 6.9%, rate 0.055 (first champion, 26 Nov)"],
  ["t50_sink512_engram_lr1", "512 + sink + Engram every loop, share 6.9%, rate 0.011"],
  ["t50_sink512_engram_lr08", "512 + sink + Engram every loop, share 6.9%, rate 0.08"],
  ["t50_sink512_engram_reads2", "512 + sink + Engram in loops 1-2, share 6.9%, rate 0.055"],
  ["t50_sink512_engram_share98", "512 + sink + Engram every loop, share 9.8%, rate 0.055"],
  ["t50_sink512_engram_share98_lr08", "512 + sink + Engram every loop, share 9.8%, rate 0.08"],
  ["t50_sink512_engram_share98_lr095", "512 + sink + Engram every loop, share 9.8%, rate 0.095"],
  ["t50_sink512_engram_share98_lr10", "512 + sink + Engram every loop, share 9.8%, rate 0.11 (number 2), seed 1"],
  ["t50_sink512_engram_share98_lr10_s2", "512 + sink + Engram every loop, share 9.8%, rate 0.11 (number 2), seed 2"],
  ["t50_sink512_engram_share98_lr1wd", "512 + sink + Engram every loop, share 9.8%, rate 0.011 + weight decay, seed 1 (new)"],
  ["t50_sink512_engram_share98_lr1wd_s2", "512 + sink + Engram every loop, share 9.8%, rate 0.011 + weight decay, seed 2 (new)"],
  ["t50_sink512_engram_kv2", "512 + sink + Engram every loop, share 9.5%, 2 key/value sets"],
  ["t50_sink512_engram_share118_lr095", "512 + sink + Engram every loop, share 11.8%, rate 0.095"],
  ["t50_sink512_engram_share118_lr10", "512 + sink + Engram every loop, share 11.8%, rate 0.11 (champion), seed 1"],
  ["t50_sink512_engram_share118_lr10_s2", "512 + sink + Engram every loop, share 11.8%, rate 0.11 (champion), seed 2"],
  ["t50_sink512_engram_share137_lr10", "512 + sink + Engram every loop, share 13.7%, rate 0.11"],
];
const ev = {};
for (const l of fs.readFileSync(R + "research/492m/test50m/evals2.jsonl", "utf8").split("\n")) if (l.trim()) { const j = JSON.parse(l); ev[j.name] = j; }
const tr = {};
for (const l of fs.readFileSync(R + "research/nls/logs/runs.jsonl", "utf8").split("\n")) {
  if (!l.trim()) continue; let j; try { j = JSON.parse(l); } catch (e) { continue; }
  const n = j.name || (j.cfg && j.cfg.save); if (n) tr[n] = j;
}
const pct = v => (v === undefined || v === null) ? "-" : (100 * v).toFixed(1);
const num = (v, d) => (v === undefined || v === null) ? "-" : Number(v).toFixed(d);
const rows = NAMES.filter(([n]) => ev[n]);
const out = [];
const table = (title, head, cell) => {
  out.push(`\n### ${title}\n`, `| Model | ${head.join(" | ")} |`, `|---|${head.map(() => "---").join("|")}|`);
  for (const [n, plain] of rows) {
    out.push(`| ${plain} | ${cell(ev[n], n).join(" | ")} |`);
    if (ev[n + "_engram_off"]) out.push(`| ↳ same model, Engram switched off | ${cell(ev[n + "_engram_off"], n, true).join(" | ")} |`);
  }
};
const lv = { "166": "level 100", "50": "level 30", "27": "level 16", "7": "level 4" };
table("1. Far-back (% right out of 3,200 questions per distance; guessing = 6.25)", ["100 back", "400 back", "900 back", "100 back, 4 wordings", "400 back, 4 wordings"],
  r => [pct(r.far_back["100"].right), pct(r.far_back["400"].right), pct(r.far_back["900"].right),
        r.far_back["100"]["right by wording"].map(pct).join(" / "), r.far_back["400"]["right by wording"].map(pct).join(" / ")]);
table("2. Facts in new wording (% right, average of 4 wordings; guessing = 6.25)", ["seen 166", "seen 50", "seen 27", "seen 7", "never seen",
  "book 166", "year 166", "town 166", "job 166", "training wording 166"],
  r => [...["166", "50", "27", "7"].map(k => pct(r.facts[lv[k]].right)), pct(r.facts["never seen"].right),
        ...["book", "year", "town", "job"].map(a => pct(r.facts["level 100"]["by kind"][a])), pct(r.facts["level 100"]["training wording"])]);
table("3. Made-up answers (people never seen)", ["confidence on never-seen people (lower is better)", "confident made-up answers, % (lower is better)",
  "seen vs never seen, right answers only (higher is better)"],
  r => [num(r.made_up["confidence never seen"], 3), pct(r.made_up["confident made-up answers (over 50% on one answer)"]),
        num(r.made_up["seen vs never seen, right answers only"], 3)]);
table("4. Note in front (seen = 7-166 sightings; % right)", ["no note", "right note", "wrong note", "made worse by a right note (should be 0)",
  "follows a wrong note", "never seen: right note", "never seen: made worse"],
  r => { const s = r.note["seen (7-166 sightings)"], u = r.note["never seen"];
         return [pct(s.right["no note"]), pct(s.right["right note"]), pct(s.right["wrong note"]), pct(s["made worse by a right note"]),
                 pct(s["follows a wrong note"]), pct(u.right["right note"]), pct(u["made worse by a right note"])]; });
console.log(out.join("\n"));
