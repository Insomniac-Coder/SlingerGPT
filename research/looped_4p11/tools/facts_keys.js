const fs = require("fs");
const rows = fs.readFileSync("logs/runs.jsonl", "utf8").split("\n").filter(l => l.trim()).map(l => JSON.parse(l));
for (const name of process.argv.slice(2)) {
  const r = rows.filter(x => (x.key || "").includes(`save="${name}"`) || x.name === name).pop();
  const f = r.evals.facts;
  console.log(name, Object.keys(f).filter(k => /level 100( |$)/.test(k) && !k.startsWith("exposures")).map(k => `${k}=${(100*f[k]).toFixed(1)}`).join("; "));
}
