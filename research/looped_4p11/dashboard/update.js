// Collects the 50M results into dashboard/data/results.js, which index.html reads (27 Nov, owner: "all you have to do
// is dump results in the file and I just update and have a look at it from the website").
//   node dashboard/update.js            (run after every training by work/scratch/run_queue.sh; reload the page to see it)
// 28 Nov (owner: "clear out the old results since it's pointless"): only the new tests (evals3) are shown: the owner's
// 4 models x 2 seeds on the new training text, and the 2 old-text models scored on the new tests as the "before".
// The old results files (evals.jsonl, evals2.jsonl) are kept on disk, no longer shown. The old page: dashboard/old/.
// Sources: research/492m/test50m/evals3.jsonl (new tests), research/nls/logs/runs.jsonl (training: plan, loss, minutes,
// memory), work/scratch/newtests.log (training and scoring times).
const fs = require("fs");
const M = require("./measures3.js");
const ROOT = "D:/Code_secondary/llm-demo/";
const read = p => { try { return fs.readFileSync(ROOT + p, "utf8"); } catch (e) { return ""; } };
const jsonl = p => read(p).split("\n").filter(l => l.trim()).map(l => { try { return JSON.parse(l); } catch (e) { return null; } }).filter(Boolean);

// [run, design name (the same for every seed), family for colours, tag]
const RUNS = [
  ["t50_sink_engram_once", "Before: 256 + sink + Engram once (old text)", "Before (old text)", "old text"],
  ["t50_D_local_sink", "Before: 256 + sink, no Engram (old text)", "Before (old text)", "old text"],
  ...[1, 2].flatMap(s => [
    [`t50_pico50_text2qa_s${s}`, "Pico (Gen 1)", "Pico (Gen 1)", "benchmark"],
    [`t50_sink_engram_once_text2qa_s${s}`, "256 + sink + Engram once 6.9%, rate 0.055", "Workflow chosen", "workflow chosen"],
    [`t50_sink512_engram_share118_lr10_text2qa_s${s}`, "512 + sink + Engram every loop 11.8%, rate 0.11", "Current champion", "current champion"],
    [`t50_sink512_engram_share98_loopmatched_text2qa_s${s}`, "512 + sink + Engram 9.8%, loop-matched (rate 0.022, decay 0.075, a reader per loop)", "Loop-matched", "should have worked"],
  ]),
  // 28 Nov, the owner's new LoopPack shape (14 x 476, 7 heads, no key/value sharing, 16 experts with 4 used, sink, Engram 10%)
  ["t50_loop14x476_lb256_text2qa_s1", "LoopPack 14 × 476, look back 256, Engram once", "LoopPack 14 × 476", "new shape"],
  ["t50_loop14x476_lb512_text2qa_s1", "LoopPack 14 × 476, look back 512, Engram once", "LoopPack 14 × 476", "new shape"],
  ["t50_loop14x476_lb256_engloopmatched_text2qa_s1", "LoopPack 14 × 476, look back 256, Engram every loop, loop-matched", "LoopPack 14 × 476", "new shape"],
  ["t50_loop14x476_lb512_engloopmatched_text2qa_s1", "LoopPack 14 × 476, look back 512, Engram every loop, loop-matched", "LoopPack 14 × 476", "new shape"],
  ["t50_loop14x476_lb512_engloopmatched_dense_text2qa_s1", "LoopPack 14 × 476, look back 512, Engram every loop, loop-matched, dense (no experts)", "LoopPack 14 × 476", "new shape"],
  ["t50_loop14x476_whole_engloopmatched_text2qa_s1", "LoopPack 14 × 476, whole text, no sink, Engram every loop, loop-matched", "LoopPack 14 × 476", "new shape"],
  // 29 Nov (owner): the 3.7% run's design with the owner's 16-bit packing (weight-packing-16bit.md) in place of 4+11
  ["t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_pack16_text2qa_s1", "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, owner's 16-bit packing", "LoopPack 14 × 476", "owner's rates"],
  ["t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_mid_text2qa_s1", "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.25/1.75/3", "LoopPack 14 × 476", "owner's rates"],
  ["t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_wdscaled_text2qa_s1", "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, decay ÷ the same", "LoopPack 14 × 476", "owner's rates"],
  ["t50_loop14x476_whole_engloopmatched_dense_ownrates_nofade_cont_text2qa_s1", "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates, no fade, late loops join the main rate", "LoopPack 14 × 476", "owner's rates"],
  ["t50_loop14x476_lb512_engloopmatched_ownrates_looprates_text2qa_s1", "LoopPack 14 × 476, look back 512 + sink, experts, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2", "LoopPack 14 × 476", "owner's rates"],
  ["t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s2", "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2", "LoopPack 14 × 476", "owner's rates"],
  ["t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s1", "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2", "LoopPack 14 × 476", "owner's rates"],
  ["t50_loop14x476_whole_engloopmatched_dense_ownrates_text2qa_s1", "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates (main 0.0055)", "LoopPack 14 × 476", "owner's rates"],
  ["t50_loop14x476_whole_engloopmatched_dense_nodecay_text2qa_s1", "LoopPack 14 × 476, whole text, no sink, Engram every loop, loop-matched, dense, no Engram weight decay", "LoopPack 14 × 476", "closest to Pico"],
];
const share = c => (100 * (512 * c.engram_slots + 2 * 512 * (c.width || 384) + 6 * (c.width || 384)) / 48.9e6).toFixed(1);

const train = {}; for (const r of jsonl("research/nls/logs/runs.jsonl")) if (r.name) train[r.name] = r;
const ev = {}; for (const r of jsonl("research/492m/test50m/evals3.jsonl")) if (!r.engram_off) ev[r.name] = r;
const log = read("work/scratch/newtests.log").split("\n");
const at = re => { const l = log.filter(x => re.test(x)).pop(); return l ? (l.match(/(\d\d:\d\d:\d\d)/) || [])[1] : null; };

const models = RUNS.map(([run, name, family, tag]) => {
  const r = train[run], e = ev[run], p = run.slice(4);
  const c = r ? r.config : (JSON.parse(read(`research/492m/test50m/run_${p}.json`) || "[{}]")[0] || {}).config || {};
  const a = c.args || {};
  const lastIdx = re => { for (let k = log.length - 1; k >= 0; k--) if (re.test(log[k])) return k; return -1; };
  const since = re => lastIdx(re) > lastIdx(new RegExp(`^run_${p} training start`)) ? at(re) : null;   // only the latest attempt
  const started = at(new RegExp(`^run_${p} training start`)), trained = since(new RegExp(`^run_${p} training exit 0`)),
    failed = since(new RegExp(`^run_${p} training exit [1-9]`)), scoredAt = at(new RegExp(`^new tests ${run} exit 0 .*\\(evals3\\)`));   // only the new tests' finish time
  const stopped = started && !trained && !failed && lastIdx(/^QUEUE STOPPED/) > lastIdx(new RegExp(`^run_${p} training start`));   // the owner stopped the queue during this run
  const status = e ? "scored" : failed ? "failed" : trained ? "trained, being scored" : stopped ? "stopped by the owner" : started ? "training" : r ? "trained, not scored" : "planned, not trained";
  const m = e ? M.values(e) : {};
  if (r) Object.assign(m, { loss: r.per_letter, minutes: +(r.seconds / 60).toFixed(1), memory: r.peak_GB });
  return {
    run, name, tag, family, seed: c.seed || 1, status, scored_at: scoredAt, started_at: started, trained_at: r ? r.finished || null : null,
    settings: {
      "Training text": c.mix && c.mix.facts2 ? `new text${c.facts2 && c.facts2.qa ? ", with question practice" : ""}` : "old text",
      "Design": c.mech ? "LoopPack (4 loops, one 16-bit number per weight for all 4)" : "plain (no loops)", "Packing": !c.mech ? "-" : a.pack16 ? "owner's 16-bit (base closest to the biggest of the 4 loops, sign, ÷1/2/4/8)" : "4+11", "Layers x width": c.layers ? `${c.layers} x ${c.width}` : null,
      "Look back": c.local_window ? `${c.local_window} words` : "whole text", "Sink": c.attn_sink ? "yes" : "no",
      "Experts": c.experts ? `${c.experts}, ${c.expert_k} used, ${c.ffn / c.experts} wide` : "none (dense)",
      "Key/value sets": c.kv_heads || c.heads,
      "Engram": !c.engram ? "none" : !c.mech ? "yes (no loops)" : a.engram_loops === true ? "every loop" : a.engram_loops ? `loops 1-${a.engram_loops}` : "first loop only",
      "Engram share": c.engram ? `${share(c)}% (${c.engram_slots} rows)` : "-",
      "Engram rate": c.engram ? +((c.engram_lr || 5) * (c.lr || 0.002)).toFixed(4) : "-",
      "Engram weight decay": c.engram ? (c.engram_decay ? (a.engram_readers ? "0.075 (loop-matched)" : "0.15") : "no") : "-",
      "Engram reader": c.engram ? (a.engram_readers ? "one per loop, each on its loop's rate and schedule" : "one, shared by all loops") : "-",
      "Late loops": a.grow ? `${a.fade === 0 ? "used fully at once" : `faded in over ${100 * (a.fade ?? 0.05)}% of the run`}, ${a.loop_lr === "continue" || !a.loop_sched ? "join the main rate" : "own climb and fall"}` : "-",
      "Loops' own changes": a.loop_rates ? `rate ×${a.loop_rates.join(" / ")}, decay ${a.loop_wd_scaled ? a.loop_rates.map(r => +(a.d_wd / r).toFixed(4)).join(" / ") : a.d_wd ?? "-"}` : a.d_rate ? `rate ×${a.d_rate}, decay ${a.d_wd ?? "-"}` : "-",
      "Main rate": c.lr, "Weight decay": c.wd === undefined ? 0.1 : c.wd, "8-bit multiplies": c.fp8 ? "yes" : "no", "Seed": c.seed || 1,
    },
    m,
  };
});
const out = { updated: new Date().toISOString(), scored: models.filter(x => x.status === "scored").length, total: models.length, models };
fs.mkdirSync(ROOT + "dashboard/data", { recursive: true });
fs.writeFileSync(ROOT + "dashboard/data/results.js", "// written by dashboard/update.js; do not edit by hand\nwindow.RESULTS = " + JSON.stringify(out, null, 1) + ";\n");
console.log(`results.js: ${out.models.length} models, ${out.scored} scored on the new tests`);
require("./build3.js");   // the owner's results table (data/results3.js), shown in the site's "Results table" tab
