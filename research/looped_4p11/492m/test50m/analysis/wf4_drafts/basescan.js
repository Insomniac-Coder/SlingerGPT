// How often the test pool's runs of 5 pieces stand in the ORDINARY training text (a report: the leak rule covers
// the made-up fact text). Also: do the far-back planting sentences or the 16 far-back names occur at all?
const fs = require("fs");
const L = require("./lib.js");
const te = L.testFrames();
const runs = L.pieceRuns(te.map(f => f[1]));
const byFirst = new Map();
for (const [g, s] of runs) { const ids = g.split(",").map(Number); if (!byFirst.has(ids[0])) byFirst.set(ids[0], []); byFirst.get(ids[0]).push([ids, g, s]); }
const isFirst = new Uint8Array(65536); for (const k of byFirst.keys()) isFirst[k] = 1;
const NAMES = [" Absora", " Lucelo", " Janelo", " Engelo", " Decelo", " Britelo", " Consora", " Intelo", " Jeselo", " Monelo", " Angimar", " Germelo", " Contelo", " Congelo", " Secelo", " Studelo"];
const nameIds = NAMES.map(n => L.enc(n)); const nameFirst = new Map(nameIds.map((x, i) => [x[0], i])); const nameHits = new Array(16).fill(0);
const hits = new Map();
const fd = fs.openSync(L.ROOT + "/data/pieces1g/bpe4096/train.bin", "r");
const size = fs.fstatSync(fd).size, CH = 1 << 24, buf = Buffer.alloc(CH + 16);
let total = 0;
for (let off = 0; off < size; off += CH) {
  const n = fs.readSync(fd, buf, 0, CH + 16, off);
  const a = new Uint16Array(buf.buffer, buf.byteOffset, n >> 1);
  const lim = Math.min(a.length - 4, CH >> 1);
  for (let i = 0; i < lim; i++) {
    const x = a[i];
    if (isFirst[x]) for (const [ids, g] of byFirst.get(x)) if (a[i + 1] === ids[1] && a[i + 2] === ids[2] && a[i + 3] === ids[3] && a[i + 4] === ids[4]) hits.set(g, (hits.get(g) || 0) + 1);
    const ni = nameFirst.get(x); if (ni !== undefined) { const t = nameIds[ni]; let ok = true; for (let k = 1; k < t.length; k++) if (a[i + k] !== t[k]) { ok = false; break; } if (ok) nameHits[ni]++; }
  }
  total += lim;
}
console.log("pieces scanned:", total.toLocaleString(), "| runs of 5 pieces kept for the tests:", runs.size, "| of them found in the ordinary text:", hits.size);
const per = new Map(); for (const [g, c] of hits) { const s = runs.get(g); per.set(s, (per.get(s) || 0) + c); }
for (const [s, c] of [...per].sort((x, y) => y[1] - x[1]).slice(0, 40)) console.log(String(c).padStart(8), JSON.stringify(s));
const plantRuns = L.pieceRuns(Object.values(L.P.TEST_FAR.plant));
let plantHit = 0; for (const g of plantRuns.keys()) if (hits.has(g)) plantHit += hits.get(g);
console.log("far-back planting sentences: runs", plantRuns.size, "| hits in the ordinary text:", plantHit);
const toldRuns = L.pieceRuns(Object.values(L.P.TEST_TOLD).flat());
let toldHit = 0; for (const g of toldRuns.keys()) if (hits.has(g)) toldHit += hits.get(g);
console.log("passage sentences: runs", toldRuns.size, "| hits in the ordinary text:", toldHit);
console.log("far-back names as whole piece runs in the ordinary text:", NAMES.map((n, i) => n.trim() + ":" + nameHits[i]).join(" "));
