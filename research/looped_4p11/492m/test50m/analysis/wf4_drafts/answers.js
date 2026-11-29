// Node check of evals3's answer rule (piece_kinds, own_answer) and of how prompts are laid out, on the real word-piece list.
const fs = require("fs");
const L = require("./lib.js");
const P = L.P;
const stop = [], starts = [];
for (let i = 0; i < 4096; i++) { const text = L.dec([i]); const c = text.replace(/^ +/, "").slice(0, 1); stop[i] = !/^[A-Za-z0-9]$/.test(c); starts[i] = text.startsWith(" "); }
console.log("pieces that cannot be part of a value:", stop.filter(Boolean).length, "of 4096 | pieces that start a word:", starts.filter(Boolean).length,
  "| line break is one:", stop[L.enc("\n")[0]], "| full stop:", stop[L.enc(".")[0]], "| ' baker' is not:", !stop[L.enc(" baker")[0]]);
function ownAnswer(row, words) { let k = 0, w = 0; for (let j = 0; j < row.length; j++) { const p = row[j]; if (stop[p]) break; if (j === 0 || starts[p]) { if (w === words) break; w++; } k = j + 1; } return k; }
const WORDS = { town: 1, year: 1, job: 1, book: 3 };
const src = fs.readFileSync(L.ROOT + "/research/nls/facts.py", "utf8");
const tup = name => { const m = src.match(new RegExp(name + " = \\(([\\s\\S]*?)\\)\\r?\\n")); return [...new Set(m[1].match(/"[^"]+"/g).map(s => s.slice(1, -1)))]; };
const ADJ = tup("ADJ"), NOUN = tup("NOUN"), JOBS = tup("JOBS"), SYL = tup("SYL");
const ends = ["ton", "by", "ford", "holm", "wick", "dale", "mouth", "stead"];
const values = { job: JOBS, year: Array.from({ length: 300 }, (_, k) => String(1700 + k)), book: ADJ.flatMap(a => NOUN.map(n => `The ${a} ${n}`)), town: SYL.flatMap(a => SYL.flatMap(b => ends.map(e => a[0].toUpperCase() + a.slice(1) + b + e))) };
const dot = L.enc("."), nextWord = L.enc(" and");
for (const a in values) {
  let bad = 0, hasStop = 0, mx = 0;
  for (const v of values[a]) { const x = L.enc(" " + v); mx = Math.max(mx, x.length); if (x.some(p => stop[p])) hasStop++; if (ownAnswer(x.concat(dot), WORDS[a]) !== x.length || ownAnswer(x.concat(nextWord), WORDS[a]) !== x.length) bad++; }
  console.log(a, "values", values[a].length, "| longest", mx, "pieces | a value holding a stop piece:", hasStop, "| answers cut at the wrong place:", bad);
}
// a few made-up answers as the rule reads them
for (const [text, a] of [[" Rabraby. He", "town"], [" Rabraby and then", "town"], [" 1872, in", "year"], [" baker\n\nThe", "job"], [" The Dark Road. It", "book"], [" The Dark Road Home", "book"], [".\n\nThe", "town"], [" the capital of the", "town"]]) {
  const row = L.enc(text); const k = ownAnswer(row, WORDS[a]); console.log("   ", JSON.stringify(text), a, "->", JSON.stringify(L.dec(row.slice(0, k)).trim()), k ? "" : "(no answer)");
}
// prompts: the value's pieces follow the prompt's pieces, in every layout and for both leads
const lay = (text, before = "", join = "\n\n", lead = "") => !before ? lead + text : before.replace(/\s+$/, "") + join + (join.includes("\n") ? lead : "") + text;
const name = "Kalomira Belfenzan", val = { town: "Rabraby", year: "1872", job: "baker", book: "The Dark Road" };
const before = "It was late, and the road was empty. She walked on.\n\n", cutBefore = "It was late, and the road was emp";
let n = 0, broken = 0;
for (const a of L.KINDS) for (const way in P.TEST_ASK[a]) for (const w of P.TEST_ASK[a][way]) for (const lead of ["", " "]) for (const [b, join] of [["", "\n\n"], [before, "\n\n"], [before, " "], [cutBefore, " "]]) {
  const q = lay(L.fmt(w, { n: name, p: name + "'s" }), b, join, lead);
  const p = L.enc(q), s = L.enc(q + " " + val[a]);
  n++; if (s.length <= p.length || !p.every((x, i) => x === s[i])) { broken++; console.log("   prefix broken:", JSON.stringify(q)); }
}
console.log("prompts checked:", n, "| the value's pieces do not simply follow the prompt's:", broken);
const show = s => L.enc(s).map(i => JSON.stringify(L.inv[i])).join(" ");
console.log("new text, own paragraph:", show(lay("The birth town of", "end.", "\n\n", "")));
console.log("old text, own paragraph:", show(lay("The birth town of", "end.", "\n\n", " ")));
console.log("same line:             ", show(lay("The birth town of", "end.", " ", "")));
console.log("at the start, new / old:", show(lay("The birth town of")), "/", show(lay("The birth town of", "", "\n\n", " ")));
