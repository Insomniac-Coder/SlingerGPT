// Node port of final/pools.py (the merged pool and its union rule). Read-only checks.
const fs = require("fs");
const path = require("path");
const B = require("../ttd/lib.js");   // only for the 4,096 list's BPE (enc, dec, inv)
const src = fs.readFileSync(path.join(__dirname, "pools.py"), "utf8");
const block = src.slice(src.indexOf("POOLS = {") + 8, src.indexOf("# ---- end of the pools ----"));
const P = JSON.parse(block);
const KINDS = ["town", "year", "job", "book"];
const RANKED_WAYS = ["said", "asked", "form", "casual"];
const STOP = new Set(("a an the of in at on by to for from as is was were be it its that this and or with who which what " +
  "when where did do does you").split(" "));
const TEST_ONLY = new Set(P.TEST_ONLY);
const fmt = (t, m) => t.replace(/\{(\w+)\}/g, (s, k) => (k in m ? m[k] : s));

function trainFrames() {
  const out = [];
  for (const a of KINDS) {
    const [plain, fixed] = P.TRAIN_SAY[a];
    for (const t of plain.concat(fixed)) out.push([a, t]);
    for (const o of P.TRAIN_OPEN) for (const t of plain) out.push([a, o + " " + t]);
    for (const s of P.TRAIN_QA_STYLE) for (const q of P.TRAIN_ASK[a]) for (const r of P.TRAIN_REPLY[a].concat(plain)) out.push([a, fmt(s, { q, a: r })]);
  }
  for (const s of P.TRAIN_QA_STYLE) for (const q of P.TRAIN_ASK_BACK) out.push(["book", fmt(s, { q, a: "{n}." })]);
  for (const k in P.TRAIN_MULTI) for (const t of P.TRAIN_MULTI[k]) out.push([null, t]);
  return out;
}
function farAsks(thing) { return [". " + P.TEST_FAR.plant[thing].split("{x}")[0], P.TEST_FAR.ask.map(a => fmt(a, { t: thing }))]; }
function testFrames() {
  const out = [];
  for (const a of KINDS) for (const way in P.TEST_ASK[a]) for (const w of P.TEST_ASK[a][way]) out.push([a, w + " {v}", "ask", way]);
  for (const a of KINDS) for (const w of P.TEST_TOLD[a]) out.push([a, w, "told"]);
  for (const w of P.TEST_WHO) out.push(["book", w + " {n}", "who"]);
  for (const thing in P.TEST_FAR.plant) { const [same, other] = farAsks(thing); for (const t of [P.TEST_FAR.plant[thing], same + "{x}"].concat(other.map(o => o + "{x}"))) out.push([null, t, "far"]); }
  return out;
}
function words(t, kind) {
  const s = t.toLowerCase().replace(/\{(\w+)\}/g, (m, k) => (k === "n" || k === "p") ? " \u0001name " : " \u0001" + (KINDS.includes(k) ? k : (kind || "x")) + " ");
  const toks = s.match(/\u0001?[a-z0-9']+/g) || [];
  const what = toks.map(k => k[0] === "\u0001" ? k.slice(1) : null);
  return [toks.map((w, i) => what[i] === "name" ? "NAME" : what[i] ? "VALUE" : w), what];
}
const content = w => !STOP.has(w) && w !== "NAME" && w !== "VALUE";
function runs3(w) { const o = new Set(); for (let j = 0; j + 3 <= w.length; j++) { const g = w.slice(j, j + 3); if (g.some(content)) o.add(g.join(" ")); } return o; }
function cues(frames, onlyLast) {
  const out = new Map();
  for (const [kind, t] of frames) {
    const [w, what] = words(t, kind);
    let at = []; what.forEach((k, j) => { if (k) at.push(j); });
    if (onlyLast) at = at.slice(-1);
    for (const j of at) { if (!j) continue; const key = what[j] + "|" + w.slice(Math.max(0, j - 2), j).join(" "); if (!out.has(key)) out.set(key, t); }
  }
  return out;
}
function fixed(t) { const parts = t.split(/\{\w+\}/).filter(s => s.trim()).map(s => s.replace(/\s+$/, "")); return parts.concat(parts.map(s => " " + s.replace(/^\s+/, ""))); }
function pieceRuns(frames, enc = B.enc) {
  const texts = [...new Set(frames.flatMap(fixed))].sort(), out = new Map();
  for (const s of texts) { const ids = enc(s); for (let j = 0; j + 5 <= ids.length; j++) { const g = ids.slice(j, j + 5).join(","); if (!out.has(g)) out.set(g, s); } }
  return out;
}
function clashes(withPieces = true, enc = B.enc) {
  const tr = trainFrames(), te = testFrames(), bad = [];
  const seen3 = new Map();
  for (const [kind, t] of tr) {
    const [w] = words(t, kind);
    for (const g of runs3(w)) if (!seen3.has(g)) seen3.set(g, t);
    for (const x of new Set(w)) if (TEST_ONLY.has(x)) bad.push(["a word kept for the tests", `'${x}' in ${JSON.stringify(t)}`]);
    if (/:\s*\{/.test(t)) bad.push(["a field layout in training", JSON.stringify(t)]);
  }
  for (const [kind, t] of te) for (const g of [...runs3(words(t, kind)[0])].sort()) if (seen3.has(g)) bad.push(["3 words", `'${g}': ${JSON.stringify(t)} and the training sentence ${JSON.stringify(seen3.get(g))}`]);
  const trainCue = cues(tr), cueWords = new Map();
  for (const [key, t] of trainCue) { const [what, before] = key.split("|"); for (const x of before.split(" ")) if (x && content(x) && !cueWords.has(what + "|" + x)) cueWords.set(what + "|" + x, t); }
  const asked = cues(te.filter(f => f[2] === "ask" || f[2] === "who"), true);
  const told = new Map([...cues(te.filter(f => f[2] === "told"))].filter(([key]) => !key.startsWith("name|")));
  for (const [key, t] of [...new Map([...told, ...asked])].sort()) {
    const [what, before] = key.split("|");
    if (trainCue.has(key)) bad.push(["the two words before the answer", `'${before}': ${JSON.stringify(t)} and ${JSON.stringify(trainCue.get(key))}`]);
    for (const x of before.split(" ")) if (x && content(x) && cueWords.has(what + "|" + x)) bad.push(["a cue word before the answer", `'${x}': ${JSON.stringify(t)} and ${JSON.stringify(cueWords.get(what + "|" + x))}`]);
  }
  for (const a of KINDS) {
    const qs = te.filter(f => f[0] === a && f[2] === "ask").map(f => f[1]);
    const q3 = new Map(); for (const t of qs) for (const g of runs3(words(t, a)[0])) q3.set(g, t);
    const qcue = cues(qs.map(t => [a, t]), true);
    const qwords = new Set(); for (const key of qcue.keys()) for (const x of key.split("|")[1].split(" ")) if (x && content(x)) qwords.add(x);
    for (const [key, t] of cues(P.TEST_TOLD[a].map(t => [a, t]))) { const [what, before] = key.split("|"); if (what !== "name" && (qcue.has(key) || before.split(" ").some(x => qwords.has(x)))) bad.push(["a passage and a question share the words before the value", JSON.stringify(t)]); }
    for (const t of P.TEST_TOLD[a]) for (const g of [...runs3(words(t, a)[0])].sort()) if (q3.has(g)) bad.push(["a passage and a question share 3 words", `'${g}': ${JSON.stringify(t)} and ${JSON.stringify(q3.get(g))}`]);
  }
  const plants = {}; for (const thing in P.TEST_FAR.plant) plants[thing] = new Set(words(P.TEST_FAR.plant[thing])[0].filter(x => content(x) && x !== thing));
  for (const thing in plants) for (const o of farAsks(thing)[1]) { const both = words(o)[0].filter(x => content(x) && x !== thing); for (const p in plants) { const sh = both.filter(x => plants[p].has(x)); if (sh.length) bad.push(["a far-back question shares a word with a planting sentence", `${sh}: ${JSON.stringify(o)}`]); } }
  const askAll = te.filter(f => f[2] === "ask").map(f => f[1]);
  for (const t of new Set(askAll)) if (askAll.filter(x => x === t).length > 1) bad.push(["a test wording twice", JSON.stringify(t)]);
  let mine = null;
  if (withPieces) {
    mine = pieceRuns(te.map(f => f[1]), enc); const theirs = pieceRuns(tr.map(f => f[1]), enc);
    for (const [g, s] of mine) if (theirs.has(g)) bad.push(["5 pieces", `${JSON.stringify(s)} and the training text ${JSON.stringify(theirs.get(g))}`]);
  }
  return { bad, nTrain: tr.length, nTest: te.length, mine };
}
module.exports = { P, KINDS, RANKED_WAYS, STOP, fmt, trainFrames, testFrames, farAsks, words, content, runs3, cues, fixed, pieceRuns, clashes, enc: B.enc, dec: B.dec, inv: B.inv, vocab: B.vocab, ROOT: B.ROOT };
if (require.main === module) {
  const r = clashes(true);
  console.log("training sentence shapes", r.nTrain, "| test wordings", r.nTest, "| reserved 5-piece runs", r.mine.size, "| clashes", r.bad.length);
  const by = {}; for (const [why] of r.bad) by[why] = (by[why] || 0) + 1; console.log(by);
  for (const [why, what] of r.bad.slice(0, 200)) console.log(" ", why, "::", what);
  for (const a of KINDS) { const [p, f] = P.TRAIN_SAY[a]; console.log(" ", a, "plain", p.length, "other", f.length, "statement shapes", p.length * (1 + P.TRAIN_OPEN.length) + f.length, "practice questions", P.TRAIN_ASK[a].length, "test wordings", Object.values(P.TEST_ASK[a]).flat().length, "passage", P.TEST_TOLD[a].length); }
}
