// Builds dashboard/data/results3.js for the results site: the new tests' table (dashboard/measures3.js) and the state of
// the planned runs. Run by update.js after every training (work/scratch/run_queue.sh), or by hand: node dashboard/build3.js
const fs = require("fs");
const M = require("./measures3.js");
const ROOT = "D:/Code_secondary/llm-demo/";

const PLANNED = [   // the owner's 4 models x 2 seeds on the new text with question practice (28 Nov), in queue order
  "pico50_text2qa_s1", "sink_engram_once_text2qa_s1", "sink512_engram_share118_lr10_text2qa_s1", "sink512_engram_share98_loopmatched_text2qa_s1",
  "pico50_text2qa_s2", "sink_engram_once_text2qa_s2", "sink512_engram_share118_lr10_text2qa_s2", "sink512_engram_share98_loopmatched_text2qa_s2",
];
const log = fs.existsSync(ROOT + "work/scratch/newtests.log") ? fs.readFileSync(ROOT + "work/scratch/newtests.log", "utf8").split("\n") : [];
const table = M.compute();
const scored = new Set(table.models.map(m => m.run));
const progress = PLANNED.map(p => {
  const run = "t50_" + p, at = re => { const l = log.filter(x => re.test(x)).pop(); return l ? (l.match(/(\d\d:\d\d:\d\d)/) || [])[1] : null; };
  const start = at(new RegExp(`^run_${p} training start`)), done = at(new RegExp(`^run_${p} training exit 0`)),
    failed = at(new RegExp(`^run_${p} training exit [1-9]`)), tested = at(new RegExp(`^new tests ${run} exit 0`));
  const status = scored.has(run) ? "scored" : failed ? "failed" : done ? "scoring" : start ? "training" : "waiting";
  return { run, name: M.head(run), status, start, done: tested || done };
});
const out = { built: new Date().toISOString(), ...table, progress };
fs.writeFileSync(__dirname + "/data/results3.js", "window.RESULTS3 = " + JSON.stringify(out, null, 1) + ";\n");
console.log(`results3.js: ${table.models.length} models, ${progress.filter(p => p.status === "scored").length} of ${PLANNED.length} planned runs scored`);
