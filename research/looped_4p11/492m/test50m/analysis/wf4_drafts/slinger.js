// What the text already on this disk (data/slinger, data/slinger_more; its own 4,096 list with end-of-text = piece 0)
// would be like as the 50M's ordinary text. Read-only.
const fs = require("fs");
const ROOT = "D:/Code_secondary/llm-demo";
function bpeFor(file) {
  const tk = JSON.parse(fs.readFileSync(file, "utf8"));
  const vocab = tk.model.vocab, inv = []; for (const k in vocab) inv[vocab[k]] = k;
  const merges = tk.model.merges.map(m => Array.isArray(m) ? m.join(" ") : m), rank = new Map(merges.map((m, i) => [m, i]));
  const bs = []; for (let i = 33; i <= 126; i++) bs.push(i); for (let i = 161; i <= 172; i++) bs.push(i); for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice(); let nn = 0; for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + nn); nn++; }
  const b2u = {}, u2b = {}; bs.forEach((b, i) => { b2u[b] = String.fromCharCode(cs[i]); u2b[String.fromCharCode(cs[i])] = b; });
  const re = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu, cache = new Map();
  const bpe = w => { let c = cache.get(w); if (c) return c; let parts = [...w];
    while (parts.length > 1) { let best = -1, bi = -1; for (let i = 0; i < parts.length - 1; i++) { const r = rank.get(parts[i] + " " + parts[i + 1]); if (r !== undefined && (best < 0 || r < best)) { best = r; bi = i; } } if (bi < 0) break; parts.splice(bi, 2, parts[bi] + parts[bi + 1]); }
    c = parts.map(p => vocab[p]); cache.set(w, c); return c; };
  const enc = s => { const out = []; for (const m of s.match(re) || []) { const u = [...Buffer.from(m, "utf8")].map(b => b2u[b]).join(""); for (const id of bpe(u)) out.push(id); } return out; };
  const dec = ids => { const bytes = []; for (const id of ids) for (const ch of inv[id]) bytes.push(u2b[ch]); return Buffer.from(bytes).toString("utf8"); };
  return { enc, dec, inv, vocab, added: tk.added_tokens };
}
const S = bpeFor(ROOT + "/data/slinger/tokenizer.json");
const show = s => S.enc(s).map(i => i + ":" + JSON.stringify(S.inv[i])).join(" ");
console.log("added pieces:", JSON.stringify(S.added.map(a => [a.id, a.content])));
console.log("round trip of the encoder port on 20,000 pieces of a source:");
const peek = (name, n = 20000, off = 1000000) => { const fd = fs.openSync(ROOT + "/data/slinger/" + name + "/train.bin", "r"); const buf = Buffer.alloc(n * 2); fs.readSync(fd, buf, 0, n * 2, off * 2); fs.closeSync(fd); return Array.from(new Uint16Array(buf.buffer, buf.byteOffset, n)); };
for (const name of ["fineweb_best", "soda", "smoltalk", "finemath"]) {
  const a = peek(name); const z = a.indexOf(0), z2 = a.indexOf(0, z + 1);
  const doc = a.slice(z + 1, z2 > 0 ? z2 : a.length); const back = S.enc(S.dec(doc));
  console.log(" ", name, "one document of", doc.length, "pieces; cut again from its own text:", back.length === doc.length && back.every((x, i) => x === doc[i]) ? "identical" : "different");
}
for (const s of ["\n", "\n\n", "\n\nKelmor Tamclene was", "x.\n\n The birth", " Kalomira Belfenzan", " 1872", " 1965", " The Silent Lantern", " glassblower", " Rabraby"]) console.log(JSON.stringify(s), "->", show(s));
const NAMES = [" Absora", " Lucelo", " Janelo", " Engelo", " Decelo", " Britelo", " Consora", " Intelo", " Jeselo", " Monelo", " Angimar", " Germelo", " Contelo", " Congelo", " Secelo", " Studelo"];
const ids = NAMES.map(n => S.enc(n)); console.log("far-back names: pieces", ids.map(x => x.length).join(","), "| first pieces all different:", new Set(ids.map(x => x[0])).size === 16);
// made-up names: pieces per full name
const SYL = "ka lo mi ra ve to sa ne do ri bel dor fen gal har jas kel lin mor nim pol quin ros sel tam ul var wen yor zan bra cle dra fro gre pra tri vel mar tor len sor dal ber cor ash eth ond iva ola".split(" ");
let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; }; const pick = a => a[Math.floor(rnd() * a.length)];
const word = k => { let w = ""; for (let i = 0; i < k; i++) w += pick(SYL); return w[0].toUpperCase() + w.slice(1); };
let tot = 0, mx = 0; for (let i = 0; i < 2000; i++) { const n = S.enc(" " + word(2) + " " + word(2 + Math.floor(rnd() * 2))).length; tot += n; mx = Math.max(mx, n); }
console.log("made-up full names in this list: average", (tot / 2000).toFixed(2), "pieces, longest", mx);
// blank lines, line breaks and document ends per 1,000 pieces, by source; rows of 1,025 with no blank line
const nl = S.enc("\n")[0], two = S.enc("\n\n");
console.log("line break piece", nl, "| a blank line cut in one call:", JSON.stringify(two));
const man = JSON.parse(fs.readFileSync(ROOT + "/data/slinger/manifest.json", "utf8"));
for (const name of Object.keys(man.sources)) {
  const a = peek(name, 2000000, 0); let blank = 0, eot = 0, single = 0, none = 0, rows = 0;
  for (let i = 0; i + 1 < a.length; i++) { if (a[i] === 0) eot++; if (a[i] === nl && a[i + 1] === nl) blank++; if (two.length === 1 && a[i] === two[0]) blank++; if (a[i] === nl && a[i + 1] !== nl && a[i - 1] !== nl) single++; }
  for (let r = 0; r + 1025 <= a.length; r += 1025) { rows++; let has = false; for (let i = r; i < r + 904; i++) if ((a[i] === nl && a[i + 1] === nl) || (two.length === 1 && a[i] === two[0])) { has = true; break; } if (!has) none++; }
  console.log(" ", name.padEnd(13), "train pieces", String(man.sources[name].train.pieces).padStart(11), "| per 1,000 pieces: blank lines", (1000 * blank / a.length).toFixed(2), "line breaks", (1000 * single / a.length).toFixed(2), "document ends", (1000 * eot / a.length).toFixed(2), "| rows with no blank line:", (100 * none / rows).toFixed(0) + "%");
}
console.log("sample (soda):", JSON.stringify(S.dec(peek("soda", 220, 5000))));
console.log("sample (smoltalk):", JSON.stringify(S.dec(peek("smoltalk", 260, 5000))));
