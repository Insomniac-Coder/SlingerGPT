const fs = require("fs");
const L = require("./lib.js");
const groups = { plant: Object.values(L.P.TEST_FAR.plant), told: Object.values(L.P.TEST_TOLD).flat(), askfar: Object.keys(L.P.TEST_FAR.plant).flatMap(t => L.farAsks(t)[1]) };
const all = new Map();
for (const k in groups) for (const [g, s] of L.pieceRuns(groups[k])) all.set(g, [k, s]);
const byFirst = new Map();
for (const [g] of all) { const ids = g.split(",").map(Number); if (!byFirst.has(ids[0])) byFirst.set(ids[0], []); byFirst.get(ids[0]).push([ids, g]); }
const isFirst = new Uint8Array(65536); for (const k of byFirst.keys()) isFirst[k] = 1;
const hits = new Map();
const fd = fs.openSync(L.ROOT + "/data/pieces1g/bpe4096/train.bin", "r");
const size = fs.fstatSync(fd).size, CH = 1 << 24, buf = Buffer.alloc(CH + 16);
for (let off = 0; off < size; off += CH) {
  const n = fs.readSync(fd, buf, 0, CH + 16, off);
  const a = new Uint16Array(buf.buffer, buf.byteOffset, n >> 1);
  const lim = Math.min(a.length - 4, CH >> 1);
  for (let i = 0; i < lim; i++) { const x = a[i]; if (isFirst[x]) for (const [ids, g] of byFirst.get(x)) if (a[i + 1] === ids[1] && a[i + 2] === ids[2] && a[i + 3] === ids[3] && a[i + 4] === ids[4]) hits.set(g, (hits.get(g) || 0) + 1); }
}
for (const [g, c] of [...hits].sort((x, y) => y[1] - x[1])) console.log(String(c).padStart(7), all.get(g)[0].padEnd(7), JSON.stringify(L.dec(g.split(",").map(Number))), "<-", JSON.stringify(all.get(g)[1]));
