// Can made-up names be 2 pieces a word in the 4,096 list and still never occur in the ordinary text?
// Step 1: candidate words = (a space-led capitalised piece) + (a lower-case continuation piece) that the BPE cuts
// into exactly those two pieces, also without the leading space into at most 3 pieces.
const L = require("./lib.js");
const inv = L.inv;
const heads = [], tails = [];
for (let i = 0; i < inv.length; i++) {
  const p = inv[i]; if (!p) continue;
  if (/^Ġ[A-Z][a-z]{1,4}$/.test(p)) heads.push(i);
  else if (/^[a-z]{2,5}$/.test(p)) tails.push(i);
}
console.log("space-led capitalised pieces:", heads.length, "| lower-case continuation pieces:", tails.length);
const vowel = c => "aeiouy".includes(c);
const cand = [];
for (const h of heads) for (const t of tails) {
  const a = inv[h].slice(1), b = inv[t], w = a + b;
  if (w.length < 5 || w.length > 8) continue;
  if (vowel(a[a.length - 1]) === vowel(b[0])) continue;           // consonant-vowel join, so it can be said
  if (/[^aeiouy]{3}|[aeiouy]{3}/.test(w.toLowerCase())) continue;  // no heap of 3 consonants or 3 vowels
  const ids = L.enc(" " + w);
  if (ids.length !== 2 || ids[0] !== h || ids[1] !== t) continue;
  const bare = L.enc(w);
  if (bare.length > 3) continue;
  cand.push([w, h, t]);
}
console.log("candidate words (exactly 2 pieces after a space, at most 3 at a paragraph start):", cand.length);
console.log(cand.slice(0, 60).map(c => c[0]).join(" "));
console.log(cand.filter((_, i) => i % 97 === 0).slice(0, 80).map(c => c[0]).join(" "));
require("fs").writeFileSync(__dirname + "/names_cand.json", JSON.stringify(cand));
