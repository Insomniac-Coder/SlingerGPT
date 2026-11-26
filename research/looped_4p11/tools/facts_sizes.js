const fs = require("fs");
const rows = fs.readFileSync("logs/runs.jsonl", "utf8").split("\n").filter(l => l.trim()).map(l => JSON.parse(l));
for (const r of rows) {
  const f = r.evals && r.evals.facts; if (!f || f["forward year level 100"] === undefined) continue;
  const k = r.key || "";
  const g = re => (k.match(re) || [, "-"])[1];
  const p = x => (100 * (f[x] ?? NaN)).toFixed(0);
  console.log([g(/save="([^"]+)"/), "L" + g(/layers=(\d+)/), "w" + g(/width=(\d+)/), g(/^[^:]*@([^:+]+)/), r.params ?? "", "rounds " + g(/rounds=(\d+)/),
    "yr/book/town/job new", p("forward year level 100"), p("forward book level 100"), p("forward town level 100"), p("forward job level 100"),
    "train", p("familiar year level 100"), p("familiar book level 100"), p("familiar town level 100"), p("familiar job level 100")].join(" "));
}
