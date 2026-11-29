// Step 2: keep head pieces that real text uses as the START of longer words (not as whole words), drop every
// candidate whose two pieces ever stand together in the ordinary training text, and show what is left.
const fs = require("fs");
const L = require("./lib.js");
const inv = L.inv;
const cand = JSON.parse(fs.readFileSync(__dirname + "/names_cand.json", "utf8"));
const isCont = new Uint8Array(4096), isHead = new Uint8Array(4096);
for (let i = 0; i < inv.length; i++) if (inv[i] && /^[a-z]+$/.test(inv[i])) isCont[i] = 1;
for (const [, h] of cand) isHead[h] = 1;
const pair = new Set(cand.map(c => c[1] * 4096 + c[2]));
const total = new Float64Array(4096), cont = new Float64Array(4096), seenPair = new Set();
for (const file of ["train.bin", "val.bin"]) {
  const fd = fs.openSync(L.ROOT + "/data/pieces1g/bpe4096/" + file, "r");
  const size = fs.fstatSync(fd).size, buf = Buffer.alloc(1 << 24);
  let prev = -1;
  for (let off = 0; off < size; off += buf.length) {
    const n = fs.readSync(fd, buf, 0, buf.length, off);
    const a = new Uint16Array(buf.buffer, buf.byteOffset, n >> 1);
    for (let i = 0; i < a.length; i++) {
      const x = a[i];
      if (prev >= 0 && isHead[prev]) { total[prev]++; if (isCont[x]) { cont[prev]++; const k = prev * 4096 + x; if (pair.has(k)) seenPair.add(k); } }
      prev = x;
    }
  }
  fs.closeSync(fd);
}
const heads = [...new Set(cand.map(c => c[1]))].map(h => [inv[h], total[h], cont[h] / Math.max(1, total[h])]).sort((a, b) => b[2] - a[2]);
console.log("head pieces:", heads.length, "| used as a word start (a letter piece follows) at least 97% of the time:", heads.filter(h => h[2] >= 0.97).length);
console.log(heads.filter(h => h[2] >= 0.97).map(h => h[0].slice(1) + ":" + (100 * h[2]).toFixed(0)).join(" "));
const good = new Set(heads.filter(h => h[2] >= 0.97).map(h => h[0]));
const left = cand.filter(c => good.has(inv[c[1]]) && !seenPair.has(c[1] * 4096 + c[2]));
console.log("candidates:", cand.length, "| their two pieces stand together somewhere in the text:", seenPair.size, "| left after both filters:", left.length);
const byHead = {}; for (const c of left) (byHead[inv[c[1]]] = byHead[inv[c[1]]] || []).push(c[0]);
console.log("heads left:", Object.keys(byHead).length);
for (const h of Object.keys(byHead).slice(0, 40)) console.log(" ", h.slice(1), byHead[h].length, byHead[h].filter((_, i) => i % Math.ceil(byHead[h].length / 12) === 0).join(" "));
fs.writeFileSync(__dirname + "/names_left.json", JSON.stringify(left));
