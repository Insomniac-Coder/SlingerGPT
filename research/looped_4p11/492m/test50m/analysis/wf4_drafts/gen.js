// Node port of the FINAL research/nls/mech/facts2.py (same steps, another random stream, stand-in people built the
// way facts.Facts builds them), run on the real base text. Read-only: prints numbers.
//   node gen.js [rows] [qa] [again] [start]
const fs = require("fs");
const L = require("./lib.js");
const P = L.P;
const ROWS_RUN = 256128;   // (8000 + 4 warm-up) x 32
const rowsSim = +(process.argv[2] || 64000), QA = +(process.argv[3] || 0), AGAIN = +(process.argv[4] || 0), START = +(process.argv[5] || 0.135);
const SEEN = { 1: 2, 2: 3, 4: 7, 16: 27, 30: 50, 100: 166 }, LEVELS = [1, 2, 4, 16, 30, 100];
const EXTRA = 700, EDGE = 120, MOST = 5, OPEN_SHARE = 0.35, MULTI_SHARE = 0.4, NEXT_LINE = 1 / 3;
const ATTRS = ["town", "year", "job", "book"];
const LEAD = "";
let seed = 20261128;
function rnd() { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
const ri = n => Math.floor(rnd() * n), pick = a => a[ri(a.length)];
function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = ri(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function sample(a, k) { return shuffle(a.slice()).slice(0, k); }

// ---- stand-in people, built as facts.Facts builds them ----
const SYL = "ka lo mi ra ve to sa ne do ri bel dor fen gal har jas kel lin mor nim pol quin ros sel tam ul var wen yor zan bra cle dra fro gre pra tri vel mar tor len sor dal ber cor ash eth ond iva ola".split(" ");
const JOBS = "baker carpenter teacher fisherman tailor farmer painter sailor doctor lawyer miner weaver potter brewer cobbler banker nurse chemist mason printer butcher jeweller surveyor librarian musician soldier merchant gardener clerk pilot dentist sculptor glassblower locksmith shepherd builder dancer singer poet judge".split(" ");
const src = fs.readFileSync(L.ROOT + "/research/nls/facts.py", "utf8");
const tup = name => { const m = src.match(new RegExp(name + " = \\(([\\s\\S]*?)\\)\\r?\\n")); return [...new Set(m[1].match(/"[^"]+"/g).map(s => s.slice(1, -1)))]; };
const ADJ = tup("ADJ"), NOUN = tup("NOUN");
const word = k => { let w = ""; for (let i = 0; i < k; i++) w += pick(SYL); return w[0].toUpperCase() + w.slice(1); };
const SHOWN = 6000, UNSEEN = 1000, N = SHOWN + UNSEEN;
const names = [], seenName = new Set();
while (names.length < N) { const f = word(2), l = word(2 + ri(2)); if (!seenName.has(f + " " + l) && f !== l) { seenName.add(f + " " + l); names.push([f, l]); } }
const towns = [...new Set(Array.from({ length: 400 }, () => word(2) + pick(["ton", "by", "ford", "holm", "wick", "dale", "mouth", "stead"])))];
const books = shuffle(ADJ.flatMap(a => NOUN.map(n => `The ${a} ${n}`)));
const value = { town: names.map(() => pick(towns)), year: names.map(() => String(1700 + ri(300))), job: names.map(() => pick(JOBS)), book: books.slice(0, N) };
const level = names.map((_, i) => i < SHOWN ? pick(LEVELS) : 0);
const half = i => i % 2;
const fmt = L.fmt;
const surCount = new Map(); for (const [, l] of names) surCount.set(l, (surCount.get(l) || 0) + 1);
const alone = names.map(([, l]) => surCount.get(l) === 1);
console.log(`people: surname held by nobody else: ${(100 * alone.filter(Boolean).length / N).toFixed(1)}% of all 7,000`);

// ---- facts2.Source.item / write ----
const coreUse = {}, multiUse = {}; let openUse = 0, surnameUses = 0, nameUses = 0;
function item(i, kinds, ask) {
  const full = names[i].join(" "), last = names[i][1];
  const val = {}; for (const a of kinds) val[a] = value[a][i];
  let first = true;
  const name = () => { const n = (first || !alone[i] || rnd() < 0.5) ? full : last; first = false; nameUses++; if (n === last) surnameUses++; return n; };
  const say = (a, reply) => {
    const [plain, fixed] = P.TRAIN_SAY[a];
    let t = pick(reply ? plain : plain.concat(fixed));
    coreUse[a + ": " + t] = (coreUse[a + ": " + t] || 0) + 1;
    if (!reply && plain.includes(t) && rnd() < OPEN_SHARE) { t = pick(P.TRAIN_OPEN) + " " + t; openUse++; }
    const n = name();
    return fmt(t, { n, p: n + "'s", v: val[a] });
  };
  if (ask) {
    const style = pick(P.TRAIN_QA_STYLE), parts = [];
    for (const a of kinds) {
      let q, r;
      if (a === "book" && rnd() < 0.3) { q = fmt(pick(P.TRAIN_ASK_BACK), { v: val[a] }); r = name() + "."; }
      else { const n = name(); q = fmt(pick(P.TRAIN_ASK[a]), { n, p: n + "'s" }); r = rnd() < 0.6 ? fmt(pick(P.TRAIN_REPLY[a]), { v: val[a] }) : say(a, true); }
      parts.push(fmt(style, { q, a: r }));
    }
    return LEAD + parts.join(" ");
  }
  const many = P.TRAIN_MULTI[kinds.slice().sort().join(" ")];
  if (many && rnd() < MULTI_SHARE) { const n = name(); const t = pick(many); multiUse[t] = (multiUse[t] || 0) + 1; return LEAD + fmt(t, Object.assign({ n, p: n + "'s" }, val)); }
  return LEAD + kinds.map(a => say(a, false)).join(" ");
}
function write(qa, again) {
  const texts = [], owner = [], units = [], asked = [];
  const add = (i, kinds, ask) => { texts.push(item(i, kinds, ask)); owner.push([i, kinds.map(a => ATTRS.indexOf(a))]); asked.push(ask); return texts.length - 1; };
  for (let i = 0; i < SHOWN; i++) {
    const left = {}; for (const a of ATTRS) left[a] = SEEN[level[i]];
    while (ATTRS.some(a => left[a])) {
      const have = ATTRS.filter(a => left[a]);
      const kinds = sample(have, 1 + ri(have.length));
      for (const a of kinds) left[a]--;
      const unit = [add(i, kinds, Boolean(half(i)) && rnd() < qa)];
      const more = kinds.filter(a => left[a]);
      if (more.length && rnd() < again) { left[more[0]]--; unit.push(add(i, more.slice(0, 1), false)); }
      units.push(unit);
    }
  }
  shuffle(units);
  return { texts, owner, units, asked };
}

const t0 = Date.now();
const W = write(QA, AGAIN);
const items = W.texts.map(t => L.enc(t));
const nItems = items.length, pieces = items.reduce((s, t) => s + t.length, 0);
const nStatements = W.owner.reduce((s, o) => s + o[1].length, 0);
console.log(`plan: ${nItems.toLocaleString()} items in ${W.units.length.toLocaleString()} units, ${nStatements.toLocaleString()} fact statements, ${(pieces / 1e6).toFixed(2)}M pieces`);
console.log(`  pieces per item ${(pieces / nItems).toFixed(1)}, longest item ${items.reduce((m, t) => Math.max(m, t.length), 0)}; question items: ${(100 * W.asked.filter(Boolean).length / nItems).toFixed(1)}% of items; items a row ${(nItems / ROWS_RUN).toFixed(3)}; built in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
console.log(`  mentions of a person by surname alone: ${(100 * surnameUses / nameUses).toFixed(1)}% of all mentions`);
const planned = new Map(); W.owner.forEach(([i, ks]) => ks.forEach(k => planned.set(i * 4 + k, (planned.get(i * 4 + k) || 0) + 1)));
let exact = true; for (let i = 0; i < SHOWN; i++) for (let k = 0; k < 4; k++) if (planned.get(i * 4 + k) !== SEEN[level[i]]) exact = false;
console.log("  every shown fact planned exactly SEEN[level] times:", exact, "| never-shown people in the text:", W.owner.some(o => o[0] >= SHOWN),
  "| a question about a test person:", W.asked.some((a, x) => a && half(W.owner[x][0]) === 0), "| a '?' in an item that is not a question item:", W.texts.some((t, x) => !W.asked[x] && t.includes("?")),
  "| a surname alone that someone else also has:", W.texts.some((t, x) => { const i = W.owner[x][0]; if (alone[i]) return false; const full = names[i].join(" "); return new RegExp("\\b" + names[i][1] + "\\b").test(t.split(full).join("")); }));
const blank = (t, i) => { let s = t; const full = names[i].join(" "); s = s.split(full).join("N").split(names[i][1]).join("N"); for (const a of ATTRS) s = s.split(value[a][i]).join("V" + a[0]); return s; };
const shapes = new Set(); W.texts.forEach((t, x) => shapes.add(blank(t, W.owner[x][0])));
console.log(`  distinct item shapes used: ${shapes.size.toLocaleString()}`);
for (let x = 0; x < 10; x++) console.log("   e.g.", JSON.stringify(W.texts[ri(nItems)]));
if (QA) { let c = 0; for (let x = 0; x < nItems && c < 8; x++) if (W.asked[x]) { console.log("   q&a", JSON.stringify(W.texts[x])); c++; } }

// ---- leak: no 5-piece run of a test wording in the generated items; no test-only word; no field layout ----
const runs = L.pieceRuns(L.testFrames().map(f => f[1]));
let hits = 0; for (const t of items) for (let j = 0; j + 5 <= t.length; j++) if (runs.has(t.slice(j, j + 5).join(","))) hits++;
const only = new Set(P.TEST_ONLY); let onlyHits = 0, colonHits = 0;
for (const t of W.texts) { for (const w of (t.toLowerCase().match(/[a-z0-9']+/g) || [])) if (only.has(w)) onlyHits++; }
console.log(`leak scan of all items: ${runs.size} reserved 5-piece runs, hits ${hits}; test-only words in items: ${onlyHits}`);

// ---- facts2.Source.rows / row / take, on the real ordinary text ----
const fd = fs.openSync(L.ROOT + "/data/pieces1g/bpe4096/train.bin", "r");
const total = fs.fstatSync(fd).size / 2;
const NL = L.enc("\n")[0], TWO = L.enc("\n\n"), SEP = L.enc("\n\n" + LEAD + "a").slice(0, -1), SEP1 = L.enc("\n" + LEAD + "a").slice(0, -1);
console.log("pieces: newline", NL, "| blank line in one call", JSON.stringify(TWO), "| in front of an item: own paragraph", JSON.stringify(SEP), "next line", JSON.stringify(SEP1));
const Lrow = 1025, rate = nItems / ROWS_RUN;
let credit = 0, cur = 0, passes = 1;
const seen = new Int32Array(N * 4), count = { rows: 0, starts: 0, fact: 0, cut: 0, adjacent: 0, para: 0, line: 0, blank: 0, single: 0 };
function take(room) {
  const got = []; let n = 0;
  while (credit >= 1 && n + W.units[cur].length <= room) {
    got.push(W.units[cur]); n += W.units[cur].length; credit -= W.units[cur].length; cur++;
    if (cur === W.units.length) { shuffle(W.units); cur = 0; passes++; }
  }
  return got;
}
const perRow = new Int32Array(8), startPos = [], gapsAgain = [];
function row(w, keep) {
  let ends = [];
  for (let j = 0; j + 1 < w.length; j++) if (w[j] === NL && w[j + 1] === NL) ends.push([j + 2, 2]);
  if (TWO.length === 1) for (let j = 0; j < w.length; j++) if (w[j] === TWO[0]) ends.push([j + 1, 1]);
  ends.sort((a, b) => a[0] - b[0]);
  const lead = Boolean(ends.length && ends[0][0] <= EXTRA && rnd() < START);
  const head = lead ? ends[0][0] - ends[0][1] : 0;
  const cut = ends.filter(e => e[0] - e[1] >= head && e[0] - head < Lrow - EDGE).map(e => e[0] - e[1]);
  const units = cut.length ? take(MOST) : [];
  const its = [].concat(...units), n = its.length;
  perRow[Math.min(n, 7)]++;
  let out, placed = [];
  if (!n) out = w.slice(0, Lrow);
  else {
    const nl = lead ? 1 : 0;
    const places = Array.from({ length: n - nl }, () => pick(cut)).sort((a, b) => a - b);
    const give = shuffle(Array.from({ length: n }, (_, x) => x));
    let p = 0;
    for (const u of units) { const part = give.slice(p, p + u.length).sort((a, b) => a - b); for (let x = 0; x < u.length; x++) give[p + x] = part[x]; p += u.length; }
    const order = Array.from({ length: n }, (_, x) => x).sort((a, b) => give[a] - give[b]);
    const parts = []; let pos = 0, k = head; const where = {}; let prev = -1;
    for (let s = 0; s < n; s++) {
      const j = its[order[s]], t = items[j];
      let front = 0;
      if (lead && s === 0) { parts.push(t); count.starts++; }
      else {
        const q = places[s - nl]; if (q === prev) count.adjacent++; prev = q;
        const sep = rnd() < NEXT_LINE ? SEP1 : SEP; front = sep === SEP1 ? 1 : 2;
        parts.push(w.slice(k, q), sep, t); pos += q - k + sep.length; k = q;
      }
      placed.push([pos, j, front]);
      const [i, kinds] = W.owner[j];
      if (pos + t.length <= Lrow) { for (const a of kinds) seen[i * 4 + a]++; count.fact += t.length; startPos.push(pos); where[j] = pos; if (front === 2) count.para++; if (front === 1) count.line++; }
      else count.cut++;
      pos += t.length;
    }
    for (const u of units) if (u.length === 2 && where[u[0]] !== undefined && where[u[1]] !== undefined) gapsAgain.push(where[u[1]] - where[u[0]] - items[u[0]].length);
    parts.push(w.slice(k));
    out = [].concat(...parts).slice(0, Lrow);
  }
  for (let j = 0; j + 1 < out.length; j++) { if (out[j] === NL && out[j + 1] === NL) count.blank++; }
  if (TWO.length === 1) for (let j = 0; j < out.length; j++) if (out[j] === TWO[0]) count.blank++;
  for (let j = 1; j + 1 < out.length; j++) if (out[j] === NL && out[j - 1] !== NL && out[j + 1] !== NL) count.single++;
  if (keep) keep.push({ out, lead, n, placed, w });
  return out;
}
const buf = Buffer.alloc((Lrow + EXTRA) * 2), kept = [];
const t1 = Date.now();
for (let r = 0; r < rowsSim; r++) {
  const at = Math.floor(rnd() * (total - Lrow - EXTRA));
  fs.readSync(fd, buf, 0, buf.length, at * 2);
  const w = Array.from(new Uint16Array(buf.buffer, buf.byteOffset, Lrow + EXTRA));
  credit += rate;
  const out = row(w, r < 3000 ? kept : null);
  if (out.length !== Lrow) throw new Error("row length " + out.length);
  count.rows++;
}
const scale = ROWS_RUN / rowsSim;
console.log(`\nrows simulated ${rowsSim.toLocaleString()} (${((Date.now() - t1) / 1000).toFixed(0)} s; a run has ${ROWS_RUN.toLocaleString()}); scaled to a run:`);
const byLevel = {}; for (const lv of LEVELS) byLevel[lv] = [0, 0];
for (let i = 0; i < SHOWN; i++) for (let k = 0; k < 4; k++) { byLevel[level[i]][0] += seen[i * 4 + k]; byLevel[level[i]][1]++; }
console.log("  sightings per fact by level:", LEVELS.map(lv => `${lv}: ${(scale * byLevel[lv][0] / byLevel[lv][1]).toFixed(1)} (plan ${SEEN[lv]})`).join(", "));
console.log(`  share of pieces in fact items ${(100 * count.fact / (count.rows * Lrow)).toFixed(2)}%, rows that start with an item ${(100 * count.starts / count.rows).toFixed(1)}%, items cut at a row's end ${(100 * count.cut / (startPos.length + count.cut)).toFixed(2)}% of items, plan dealt ${(100 * (cur / W.units.length) * scale).toFixed(1)}%, times through the plan ${passes}, items right behind another item ${(100 * count.adjacent / startPos.length).toFixed(1)}%`);
console.log(`  items as a paragraph of their own ${(count.para / count.rows).toFixed(2)} a row, on the next line ${(count.line / count.rows).toFixed(2)} a row; blank lines a row ${(count.blank / count.rows).toFixed(2)}; blank lines followed by a fact item: ${(100 * count.para / count.blank).toFixed(1)}%; single line breaks a row ${(count.single / count.rows).toFixed(2)}, followed by a fact item: ${(100 * count.line / count.single).toFixed(1)}%`);
console.log("  rows with 0,1,2,3,4,5 items (%):", Array.from(perRow).slice(0, 6).map(c => (100 * c / count.rows).toFixed(1)).join(" "));
startPos.sort((a, b) => a - b); const q = p => startPos[Math.floor(p * (startPos.length - 1))];
console.log(`  where items start in a row: 10% ${q(0.1)}, median ${q(0.5)}, 90% ${q(0.9)}; at least 100 ordinary pieces in front in ${(100 * startPos.filter(x => x >= 100).length / startPos.length).toFixed(0)}% of items`);
if (gapsAgain.length) { gapsAgain.sort((a, b) => a - b); const g = p => gapsAgain[Math.floor(p * (gapsAgain.length - 1))]; console.log(`  'again' pairs wholly in a row: ${(gapsAgain.length * scale).toFixed(0)} a run; pieces between the fact and its restating: 10% ${g(0.1)}, median ${g(0.5)}, 90% ${g(0.9)}; beyond 256: ${(100 * gapsAgain.filter(x => x > 256).length / gapsAgain.length).toFixed(0)}%`); }

// ---- structure of the kept rows: items whole, the right break in front, the ordinary text unbroken, and the rows are
//      cut the way their own text would be cut (decode + encode gives the same pieces) ----
let same = 0, diff = 0, shownDiff = 0, structOk = 0, structBad = 0;
const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
for (const { out, n, lead, placed, w } of kept) {
  if (!n) continue;
  let ok = true; const rest = []; let done = 0;
  for (const [pos, j, front] of placed) {
    const t = items[j];
    if (!eq(out.slice(pos, pos + t.length), t.slice(0, Math.max(0, Lrow - pos)))) ok = false;
    const start = pos - front;
    if (front && pos < Lrow && !eq(out.slice(start, pos), front === 1 ? SEP1 : SEP)) ok = false;
    if (front === 0 && pos !== 0) ok = false;
    rest.push(...out.slice(done, Math.min(start, Lrow))); done = pos + t.length;
  }
  rest.push(...out.slice(Math.min(done, Lrow)));
  let found = false; for (let k = 0; k <= EXTRA && !found; k++) { let m = true; for (let x = 0; x < rest.length; x++) if (w[k + x] !== rest[x]) { m = false; break; } found = m; }
  if (!found) ok = false;
  if (ok) structOk++; else structBad++;
  const b = []; for (let j = 0; j + 1 < out.length; j++) { if (out[j] === NL && out[j + 1] === NL) b.push([j, j + 2]); if (TWO.length === 1 && out[j] === TWO[0]) b.push([j, j + 1]); }
  if (b.length < 2) continue;
  b.sort((x, y) => x[0] - y[0]);
  const span = out.slice(lead ? 0 : b[0][1], b[b.length - 1][0]);
  const again = L.enc(L.dec(span));
  if (eq(again, span)) same++;
  else { diff++; if (shownDiff < 4) { shownDiff++; let i = 0; while (i < span.length && span[i] === again[i]) i++; console.log("   differs:", JSON.stringify(L.dec(span.slice(Math.max(0, i - 8), i + 8))), "|", span.slice(Math.max(0, i - 3), i + 3).map(x => L.inv[x]).join(" "), "| vs |", again.slice(Math.max(0, i - 3), i + 3).map(x => L.inv[x]).join(" ")); } }
}
console.log(`  kept rows with items: structure right in ${structOk}, wrong in ${structBad}; cut again from their own text: ${same} identical, ${diff} different`);
const ex = kept.filter(k => k.n >= 3)[0];
if (ex) console.log("\n  one row (first 1,500 letters):\n" + L.dec(ex.out).slice(0, 1500));
{
  const uses = Object.entries(coreUse).sort((a, b) => b[1] - a[1]);
  console.log("\n  single sentences: most used", uses[0][1], JSON.stringify(uses[0][0]), "| median", uses[Math.floor(uses.length / 2)][1], "| least used", uses[uses.length - 1][1], `| ${uses.length} sentences`);
  const mu = Object.entries(multiUse).sort((a, b) => b[1] - a[1]);
  console.log("  several-facts sentences: most used", mu[0][1], JSON.stringify(mu[0][0]), "| least used", mu[mu.length - 1][1], "| openers used", openUse, "times in all");
}
