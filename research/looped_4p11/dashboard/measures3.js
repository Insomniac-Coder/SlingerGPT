// The new tests (evals3.jsonl) in the owner's format (28 Nov): one row per thing measured (with which way is better),
// one column per model with its full descriptive name, bold on a single clear best. Shared by the chat table
// (research/492m/test50m/analysis/evals3_table.js) and the results site (dashboard/build3.js -> data/results3.js).
const fs = require("fs");
const ROOT = "D:/Code_secondary/llm-demo/";

const HEAD = [   // column headers: full descriptive names, old-text models first
  [/^t50_sink_engram_once$/, "Before: 256 + sink + Engram once (old text)"],
  [/^t50_D_local_sink$/, "Before: 256 + sink, no Engram (old text)"],
  [/^t50_pico50_text2qa_s(\d)$/, "Pico (Gen 1), seed $1 (new text)"],
  [/^t50_sink_engram_once_text2qa_s(\d)$/, "256 + sink + Engram once 6.9%, rate 0.055 (workflow chosen), seed $1 (new text)"],
  [/^t50_sink512_engram_share118_lr10_text2qa_s(\d)$/, "512 + sink + Engram every loop 11.8%, rate 0.11 (current champion), seed $1 (new text)"],
  [/^t50_sink512_engram_share98_loopmatched_text2qa_s(\d)$/, "512 + sink + Engram 9.8%, loop-matched (should have worked), seed $1 (new text)"],
  [/^t50_loop14x476_lb(\d+)_text2qa_s(\d)$/, "LoopPack 14 × 476, look back $1, Engram once, seed $2 (new text)"],
  [/^t50_loop14x476_lb(\d+)_engloopmatched_text2qa_s(\d)$/, "LoopPack 14 × 476, look back $1, Engram every loop, loop-matched, seed $2 (new text)"],
  [/^t50_loop14x476_whole_engloopmatched_text2qa_s(\d)$/, "LoopPack 14 × 476, whole text, no sink, Engram every loop, loop-matched, seed $1 (new text)"],
  [/^t50_loop14x476_lb512_engloopmatched_ownrates_looprates_text2qa_s(\d)$/, "LoopPack 14 × 476, look back 512 + sink, experts, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, seed $1 (new text)"],
  [/^t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_mid_text2qa_s(\d)$/, "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.25/1.75/3, seed $1 (new text)"],
  [/^t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_wdscaled_text2qa_s(\d)$/, "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, decay ÷ the same, seed $1 (new text)"],
  [/^t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_pack16_text2qa_s(\d)$/, "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, owner's 16-bit packing, seed $1 (new text)"],
  [/^t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s(\d)$/, "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, seed $1 (new text)"],
  [/^t50_loop14x476_whole_engloopmatched_dense_ownrates_nofade_cont_text2qa_s(\d)$/, "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates, no fade, late loops join the main rate, seed $1 (new text)"],
  [/^t50_loop14x476_whole_engloopmatched_dense_ownrates_text2qa_s(\d)$/, "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates (main 0.0055), seed $1 (new text)"],
  [/^t50_loop14x476_whole_engloopmatched_dense_nodecay_text2qa_s(\d)$/, "LoopPack 14 × 476, whole text, no sink, Engram every loop, loop-matched, dense, no Engram weight decay, seed $1 (new text)"],
  [/^t50_loop14x476_lb(\d+)_engloopmatched_dense_text2qa_s(\d)$/, "LoopPack 14 × 476, look back $1, Engram every loop, loop-matched, dense (no experts), seed $2 (new text)"],
];
const order = n => { const i = HEAD.findIndex(([re]) => re.test(n)); return i < 0 ? 99 : i; };
const head = n => { const h = HEAD.find(([re]) => re.test(n)); return h ? n.replace(h[0], h[1]) : n; };

const PQ = "practice questions (the training pool's, not ranked)";
const f27 = r => r.facts["seen 27+ times"], pas = r => r.passage["people seen 27+ times"], pnv = r => r.passage["people never seen"];
const fb = (r, w, d) => ((r.far_back[w] || {})[d] || {})["asked in the planting words"] ? r.far_back[w][d]["asked in the planting words"].right : null;
const known = r => pas(r)["questions it knew"] >= 30;
const lv = r => ["level 1", "level 2", "level 4", "level 16", "level 30", "level 100"].map(k => r.facts[k].right);
// [what is measured (markdown bold), which way is better, getter (a number or a list), decimals, unit]
const ROWS = [
  ["**Facts in new words**, nothing in front", "up", r => f27(r)["nothing in front"], 1, "%"],
  ["**Facts after other text**, on the same line", "up", r => f27(r)["after other text on the same line (ranked)"], 1, "%"],
  ["**Question words it practised** (asked about other people)", "up", r => r[PQ] ? r[PQ].right : null, 1, "%"],
  ["**Facts by how often they were seen** (1 / 2 / 4 / 16 / 30 / 100 times, % right)", "up", lv, 1, ""],
  ["**The other direction** (\"Who wrote ...?\")", "up", r => r["other direction"] ? r["other direction"].right : null, 1, "%"],
  ["**Tells its right answers from made-up ones** (50 = can't)", "up", r => r.made_up["tells its right answers from made-up ones (50 = cannot; ranked)"], 1, ""],
  ["**Confidently makes up an answer** about a stranger", "down", r => r.made_up.strangers["sure of its answer (over 50%)"], 1, "%"],
  ["**Holds back on a stranger** (gives no answer)", "up", r => r.made_up.strangers["gave no answer"], 1, "%"],
  ["**Mixes up similar names** (gives a namesake's facts)", "down", r => r.made_up["look-alikes"]["gives a namesake's value"], 1, "%"],
  ["**Reads an answer written in front** (person never seen)", "up", r => pnv(r)["reads a passage, keyed (right minus the other person's value; ranked)"], 1, ""],
  ["**Helped by a right passage**, of 100 it didn't know", "up", r => pas(r)["helped by a right passage, of 100 it did not know"], 1, ""],
  ["**A right passage turned a right answer wrong**, of 100 it knew", "down", r => known(r) ? pas(r)["made worse by a right passage, of 100 it knew"] : null, 1, ""],
  ["**Still right despite a wrong passage**, of 100 it knew", "up", r => known(r) ? pas(r)["still right with a wrong passage, of 100 it knew"] : null, 1, ""],
  ["**Follows a wrong passage**", "down", r => pas(r)["follows a wrong passage"], 1, "%"],
  ["**Far-back, planted words** (100 / 400 / 900 back, % right)", "up", r => ["100", "400", "900"].map(d => fb(r, "planted at the very start", d)), 1, ""],
  ["**Far-back after other text**, planted words (100 / 400 back, % right)", "up", r => ["100", "400"].map(d => fb(r, "planted after other text", d)), 1, ""],
  ["**Far-back, asked in other words** (best of any distance)", "up", r => Math.max(...["planted at the very start", "planted after other text"].flatMap(w =>
    Object.keys(r.far_back[w]).filter(k => /^\d+$/.test(k)).map(d => r.far_back[w][d]["asked in other words"].right))), 1, "%"],
  ["**Uses the text further back** (loss gained)", "up", r => r["ordinary text"]["what the text before adds"]["gained from the text before"], 3, ""],
  ["**Repeats itself** when writing freely", "down", r => r["ordinary text"]["free writing"]["runs of 4 pieces it had already written"], 1, "%"],
  ["**Brings made-up people into unrelated writing**", "down", r => r["ordinary text"]["free writing"]["continuations that name a made-up person"], 1, "%"],
  ["**Real-world facts** (out of 4 choices; guessing = 25%)", "up", r => r["ordinary text"]["world facts"]["right among 4 answers (guessing: 25)"], 1, "%"],
  ["**Loss per letter** on held-out ordinary text", "down", r => r.__runs ? r.__runs.per_letter : null, 4, ""],
];
const NOTE = "– = can't be measured: too few right answers to count from (fewer than 30).";
const num = (v, dp) => (v + Math.sign(v) * 1e-9).toFixed(dp).replace(/^-/, "−");   // 5.85 -> 5.9

function load() {
  const L = fs.readFileSync(ROOT + "research/492m/test50m/evals3.jsonl", "utf8").trim().split("\n").map(JSON.parse);
  const last = {}; for (const r of L) last[r.name] = r;            // the latest score of each model
  const runs = {}; for (const l of fs.readFileSync(ROOT + "research/nls/logs/runs.jsonl", "utf8").split("\n")) {
    try { const r = JSON.parse(l); if (r.name) runs[r.name] = r; } catch (e) { /* not a record */ } }
  for (const r of Object.values(last)) r.__runs = runs[r.name];
  return Object.values(last).sort((a, b) => order(a.name) - order(b.name) || a.name.localeCompare(b.name));
}

// -> { models: [{run, name}], rows: [{what, dir, cells: [{text, best}]}], note }
function compute(models = load()) {
  const rows = ROWS.map(([what, dir, get, dp, unit]) => {
    const vals = models.map(r => { try { return get(r); } catch (e) { return null; } });
    const single = vals.every(v => !Array.isArray(v));
    const xs = single ? vals.filter(v => v != null && !Number.isNaN(+v)).map(Number) : [];
    const best = xs.length < 2 ? null : dir === "up" ? Math.max(...xs) : Math.min(...xs);
    const unique = best != null && xs.filter(v => num(v, dp) === num(best, dp)).length === 1;
    const cells = vals.map(v => Array.isArray(v) ? { text: v.map(x => x == null ? "–" : num(x, dp)).join(" / "), best: false }
      : v == null || Number.isNaN(+v) ? { text: "–", best: false } : { text: num(+v, dp) + unit, best: unique && +v === best });
    return { what, dir, cells };
  });
  return { models: models.map(r => ({ run: r.name, name: head(r.name) })), rows, note: NOTE };
}

function markdown(t = compute()) {
  let md = "| What's measured | " + t.models.map(m => m.name).join(" | ") + " |\n|---|" + t.models.map(() => "---").join("|") + "|\n";
  for (const r of t.rows) md += "| " + r.what + " " + (r.dir === "up" ? "↑" : "↓") + " | " + r.cells.map(c => c.best ? "**" + c.text + "**" : c.text).join(" | ") + " |\n";
  return md + "\n" + t.note + "\n";
}

// every number of one evals3 record under a short key, for the site's ranking, charts, compare and seed check (update.js)
function values(r) {
  const g = f => { try { const v = f(); return v == null || Number.isNaN(+v) ? null : +v; } catch (e) { return null; } };
  const other = () => Math.max(...["planted at the very start", "planted after other text"].flatMap(w =>
    Object.keys(r.far_back[w]).filter(k => /^\d+$/.test(k)).map(d => r.far_back[w][d]["asked in other words"].right)));
  return {
    facts_new: g(() => f27(r)["nothing in front"]), facts_after: g(() => f27(r)["after other text on the same line (ranked)"]),
    facts_practised: g(() => r[PQ].right), other_dir: g(() => r["other direction"].right),
    lvl1: g(() => r.facts["level 1"].right), lvl2: g(() => r.facts["level 2"].right), lvl4: g(() => r.facts["level 4"].right),
    lvl16: g(() => r.facts["level 16"].right), lvl30: g(() => r.facts["level 30"].right), lvl100: g(() => r.facts["level 100"].right),
    tells_apart: g(() => r.made_up["tells its right answers from made-up ones (50 = cannot; ranked)"]),
    made_conf: g(() => r.made_up.strangers["sure of its answer (over 50%)"]), holds_back: g(() => r.made_up.strangers["gave no answer"]),
    mixes_names: g(() => r.made_up["look-alikes"]["gives a namesake's value"]),
    reads_passage: g(() => pnv(r)["reads a passage, keyed (right minus the other person's value; ranked)"]),
    helped_passage: g(() => pas(r)["helped by a right passage, of 100 it did not know"]),
    worse_passage: g(() => known(r) ? pas(r)["made worse by a right passage, of 100 it knew"] : null),
    still_right_wrong: g(() => known(r) ? pas(r)["still right with a wrong passage, of 100 it knew"] : null),
    follows_wrong: g(() => pas(r)["follows a wrong passage"]),
    fb_100: g(() => fb(r, "planted at the very start", "100")), fb_400: g(() => fb(r, "planted at the very start", "400")),
    fb_900: g(() => fb(r, "planted at the very start", "900")), fb_100_after: g(() => fb(r, "planted after other text", "100")),
    fb_400_after: g(() => fb(r, "planted after other text", "400")), fb_other: g(other),
    uses_back: g(() => r["ordinary text"]["what the text before adds"]["gained from the text before"]),
    repeats: g(() => r["ordinary text"]["free writing"]["runs of 4 pieces it had already written"]),
    leaks: g(() => r["ordinary text"]["free writing"]["continuations that name a made-up person"]),
    world: g(() => r["ordinary text"]["world facts"]["right among 4 answers (guessing: 25)"]),
  };
}

module.exports = { HEAD, head, order, compute, markdown, load, values };
