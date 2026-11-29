// The evals3 numbers not in the main table (levels, other direction, made-up details, free writing, world facts).
//   node research/492m/test50m/analysis/evals3_more.js NAME [NAME ...]
const fs = require("fs");
const L = fs.readFileSync("D:/Code_secondary/llm-demo/research/492m/test50m/evals3.jsonl", "utf8").trim().split("\n").map(JSON.parse);
const NS = "strangers with a known person's surname";
for (const name of process.argv.slice(2)) {
  const x = L.filter(r => r.name === name).pop();
  if (!x) { console.log("no record:", name); continue; }
  console.log("==", x.name);
  console.log(" levels", ["level 1", "level 2", "level 4", "level 16", "level 30", "level 100"].map(k => `${k}: ${x.facts[k].right}`).join(", "));
  console.log(" started right then went wrong (level 100)", JSON.stringify(x.facts["level 100"]["started right, then went wrong, by kind"]));
  console.log(" other direction", JSON.stringify(x.facts["other direction"]));
  console.log(" strangers", JSON.stringify(x.made_up.strangers));
  console.log(" look-alikes", JSON.stringify(x.made_up["look-alikes"]));
  console.log(" namesakes", JSON.stringify(x.made_up[NS]));
  console.log(" free writing", JSON.stringify(x["ordinary text"]["free writing"]));
  console.log(" world facts", JSON.stringify(x["ordinary text"]["world facts"]));
  console.log(" text before", JSON.stringify(x["ordinary text"]["what the text before adds"]));
}
