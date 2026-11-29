// Builds the two code fields as text, cuts each into groups of whole lines, and prints one group JSON-escaped
// (so that it can be pasted into a JSON string as it is).   node emit.js train|tests [group number]
const fs = require("fs");
const d = __dirname + "/";
const rd = f => fs.readFileSync(d + f, "utf8").replace(/\r\n/g, "\n");
const bar = "=====================================================================";
const train = rd("frag_train_head.txt") + rd("facts2.py") + rd("frag_train_mid.txt") + rd("check_facts2_cpu.py");
const tests = "WRITTEN BY READING, NOT RUN (no Python was allowed in this job). The first run must be the CPU smoke check (cpu_checks). The logic that can be checked without a model was checked in node: the pools and the leak rule, how prompts are laid out and cut into pieces, the rule that reads the model's own answer, the sizes against the three shapes.\n\n" +
  bar + "\nFILE 4 (new): D:/Code_secondary/llm-demo/research/492m/test50m/evals3.py\n" + bar + "\n" + rd("evals3.py") + rd("frag_tests_tail.txt");
const which = process.argv[2] === "tests" ? tests : train;
const lines = which.split("\n");
const groups = []; let cur = "";
for (let i = 0; i < lines.length; i++) { const l = lines[i] + (i < lines.length - 1 ? "\n" : ""); if (cur.length + l.length > 8500 && cur) { groups.push(cur); cur = ""; } cur += l; }
if (cur) groups.push(cur);
fs.writeFileSync(d + "out_" + (process.argv[2] === "tests" ? "tests" : "train") + ".json", JSON.stringify(which));
if (process.argv[3] === undefined) { console.log(process.argv[2], "letters", which.length, "| escaped", JSON.stringify(which).length - 2, "| groups", groups.length, "| group sizes escaped", groups.map(g => JSON.stringify(g).length - 2).join(",")); }
else for (const k of process.argv.slice(3)) { const g = groups[+k]; process.stdout.write("<<<GROUP " + k + ">>>" + JSON.stringify(g).slice(1, -1) + "<<<END " + k + " " + (JSON.stringify(g).length - 2) + ">>>\n"); }
