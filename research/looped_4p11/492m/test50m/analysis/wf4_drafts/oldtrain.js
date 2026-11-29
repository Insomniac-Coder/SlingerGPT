// The FINAL test pool against the OLD training sentences (facts.py TRAIN): which test wordings sit close to what the
// 38 saved models were trained on? (Only matters for scoring those saved models.)
const L = require("./lib.js");
const TRAIN = { town: [["{n} was born in {v}.", "{n} was born in the town of {v}.", "{n} came into the world in {v}.", "{p} birthplace was {v}."], ["{v} is the birthplace of {n}.", "In {v}, {n} was born.", "The town of {v} was where {n} was born."]],
  year: [["{n} was born in {v}.", "{n} was born in the year {v}.", "{p} year of birth was {v}.", "{n} came into the world in {v}."], ["{v} was the year {n} was born.", "In {v}, {n} was born.", "The year {v} saw the birth of {n}."]],
  job: [["{n} worked as a {v}.", "{n} earned a living as a {v}.", "{p} job was {v}.", "{n} spent a lifetime as a {v}."], ["A {v} by trade, {n} worked hard.", "Working as a {v} was how {n} earned a living.", "The trade of {v} was what {n} chose."]],
  book: [["{n} wrote {v}.", "{n} is the author of {v}.", "{p} best-known book is {v}.", "{n} published {v}."], ["{v} was written by {n}.", "The book {v} is by {n}.", "{v} is the best-known book of {n}."]] };
const none = { town: [], year: [], job: [], book: [] };
Object.assign(L.P, { TRAIN_OPEN: [], TRAIN_SAY: TRAIN, TRAIN_MULTI: {}, TRAIN_ASK: none, TRAIN_ASK_BACK: [], TRAIN_REPLY: none, TRAIN_QA_STYLE: [], TEST_ONLY: [] });
const r = L.clashes(true);
const hit = new Map();
for (const [why, what] of r.bad) for (const f of L.testFrames()) if (what.includes(JSON.stringify(f[1]))) { if (!hit.has(f[1])) hit.set(f[1], [f, []]); hit.get(f[1])[1].push(why + " " + what.split(":")[0]); }
console.log("clashes with the old training sentences:", r.bad.length, "| test wordings touched:", hit.size, "of", L.testFrames().length);
for (const [t, [f, why]] of hit) console.log(" ", (f[2] + (f[3] ? "/" + f[3] : "")).padEnd(11), JSON.stringify(t), "<-", [...new Set(why)].join("; "));
