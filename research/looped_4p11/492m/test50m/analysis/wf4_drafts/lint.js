// A cheap pass over the drafted Python files (not a parser, nothing is run): strings closed, brackets balanced,
// indentation in steps of 4 spaces outside brackets, no tabs, every pools.X / facts2.X / src.X that is used exists,
// every name a function uses is defined somewhere in its file (a rough check for typos).
const fs = require("fs");
const dir = __dirname + "/";
const files = ["pools.py", "facts2.py", "evals3.py", "check_facts2_cpu.py"];
const text = {}; for (const f of files) text[f] = fs.readFileSync(dir + f, "utf8");
for (const f of files) {
  const s = text[f];
  const st = []; let ok = true, inStr = null, depthAtLineStart = [], line = 1;
  const lineDepth = [0];
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === "\n") { line++; lineDepth[line - 1] = inStr ? -1 : st.length; }
    if (inStr) {
      if (c === "\\") { i++; continue; }
      if (s.startsWith(inStr, i)) { i += inStr.length - 1; inStr = null; }
      else if (c === "\n" && inStr.length === 1) { ok = false; console.log(f, "line", line - 1, "a string runs over a line end"); inStr = null; }
      continue;
    }
    if (c === "#") { while (i < s.length && s[i] !== "\n") i++; i--; continue; }
    if (s.startsWith('"""', i)) { inStr = '"""'; i += 2; continue; }
    if (c === '"' || c === "'") { inStr = c; continue; }
    if ("([{".includes(c)) st.push([c, line]);
    else if (")]}".includes(c)) { const o = st.pop(); if (!o || "([{".indexOf(o[0]) !== ")]}".indexOf(c)) { ok = false; console.log(f, "line", line, "bracket mismatch", c, o); } }
  }
  if (st.length) { ok = false; console.log(f, "unclosed brackets opened at lines", st.map(x => x[1]).join(",")); }
  const lines = s.split(/\r?\n/);
  let badIndent = 0;
  lines.forEach((x, i) => { if (lineDepth[i] === 0 && x.trim() && !x.trim().startsWith("#")) { const n = x.length - x.trimStart().length; if (n % 4) { badIndent++; if (badIndent < 6) console.log(f, "line", i + 1, "indent", n, JSON.stringify(x.slice(0, 60))); } } });
  console.log(f, "| brackets and strings ok:", ok && inStr === null, "| lines", lines.length - 1, "| longest", Math.max(...lines.map(x => x.length)), "| tabs", lines.filter(x => x.includes("\t")).length, "| odd indents", badIndent);
}
// names used across files
const defined = (s) => new Set([...s.matchAll(/^(?:def|class) (\w+)/gm)].map(m => m[1]).concat([...s.matchAll(/^([A-Za-z_][\w, ]*?) = /gm)].flatMap(m => m[1].split(",").map(x => x.trim()))));
const P = defined(text["pools.py"]), F2 = defined(text["facts2.py"]);
for (const f of ["facts2.py", "evals3.py", "check_facts2_cpu.py"]) {
  const used = [...new Set([...text[f].matchAll(/\bpools\.([A-Za-z_]\w*)/g)].map(m => m[1]))];
  console.log(f, "uses pools:", used.join(", "), "| missing in pools.py:", used.filter(n => !P.has(n)).join(", ") || "none");
  const u2 = [...new Set([...text[f].matchAll(/\bfacts2\.([A-Za-z_]\w*)/g)].map(m => m[1]))];
  if (u2.length) console.log(f, "uses facts2:", u2.join(", "), "| missing:", u2.filter(n => !F2.has(n)).join(", ") || "none");
}
const members = new Set([...text["facts2.py"].matchAll(/self\.(\w+)/g)].map(m => m[1]).concat([...text["facts2.py"].matchAll(/    def (\w+)/g)].map(m => m[1])));
for (const f of ["evals3.py", "check_facts2_cpu.py"]) {
  const used = [...new Set([...text[f].matchAll(/\b(?:src|plain)\.(\w+)/g)].map(m => m[1]))];
  console.log(f, "uses Source members:", used.join(", "), "| missing in facts2.py:", used.filter(n => !members.has(n)).join(", ") || "none");
}
// rough undefined-name check per file: identifiers that are called or read but never assigned, imported, or a parameter
const builtins = new Set(("print len range int float str bool list dict set tuple sorted sum min max any all zip enumerate map round abs open isinstance getattr hasattr " +
  "next iter repr type super object True False None lambda not and or in is if else elif for while return yield import from as def class with try except finally raise assert " +
  "pass break continue global nonlocal del f rb r b format AssertionError SystemExit KeyError ValueError Exception __name__ __file__ self").split(" "));
for (const f of files) {
  let s = text[f].replace(/"""[\s\S]*?"""/g, '""').replace(/#.*$/gm, "");
  s = s.replace(/f?r?"(?:[^"\\\n]|\\.)*"/g, m => m.startsWith("f") ? m.replace(/[^{}]*?(\{[^{}]*\})?/g, (x, g) => g ? " " + g.slice(1, -1).split(/[!:]/)[0] + " " : " ") : '""').replace(/'(?:[^'\\\n]|\\.)*'/g, "''");
  const names = new Set();
  for (const m of s.matchAll(/\b(?:import|from)\s+([\w.]+)(?:\s+import\s+([\w, ]+))?(?:\s+as\s+(\w+))?/g)) { if (m[3]) names.add(m[3]); else if (m[2]) m[2].split(",").forEach(x => names.add(x.trim().split(" as ").pop())); else names.add(m[1].split(".")[0]); }
  for (const m of s.matchAll(/\b(?:def|class)\s+(\w+)/g)) names.add(m[1]);
  for (const m of s.matchAll(/\bdef\s+\w+\(([^)]*)\)/g)) m[1].split(",").forEach(x => names.add(x.trim().split("=")[0].replace(/^\*+/, "").trim()));
  for (const m of s.matchAll(/\blambda\s*([^:]*):/g)) m[1].split(",").forEach(x => names.add(x.trim().split("=")[0].replace(/^\*+/, "").trim()));
  for (const m of s.matchAll(/(?:^|[\n;(\[{,])\s*((?:[A-Za-z_]\w*\s*,\s*)*[A-Za-z_]\w*)\s*(?:=|\+=|-=|\|=)(?!=)/g)) m[1].split(",").forEach(x => names.add(x.trim()));
  for (const m of s.matchAll(/\bfor\s+([^\n]*?)\s+in\b/g)) (m[1].match(/[A-Za-z_]\w*/g) || []).forEach(x => names.add(x));
  for (const m of s.matchAll(/\bas\s+(\w+)/g)) names.add(m[1]);
  for (const m of s.matchAll(/\(([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)+)\)\s*(?:,[^=\n]*)?=(?!=)/g)) m[1].split(",").forEach(x => names.add(x.trim()));
  for (const m of s.matchAll(/([A-Za-z_]\w*(?:\s*,\s*\(?[A-Za-z_]\w*\)?)+)\s*=(?!=)/g)) (m[1].match(/[A-Za-z_]\w*/g) || []).forEach(x => names.add(x));
  const used = new Set(); for (const m of s.matchAll(/(?<![\w.])([A-Za-z_]\w*)\b(?!\s*=[^=])/g)) used.add(m[1]);
  const kw = new Set([...s.matchAll(/[(,]\s*(\w+)\s*=(?!=)/g)].map(m => m[1]));
  const unknown = [...used].filter(n => !names.has(n) && !builtins.has(n) && !kw.has(n) && !/^\d/.test(n));
  console.log(f, "| names read but never set in the file (check by eye):", unknown.join(", ") || "none");
}
