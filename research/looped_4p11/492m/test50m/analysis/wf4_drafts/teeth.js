// Does the union rule have teeth? Run it on pools known to overlap.
const L = require("./lib.js"); const fs = require("fs");
const keep = JSON.parse(JSON.stringify(L.P));
const set = o => { for (const k in L.P) delete L.P[k]; Object.assign(L.P, JSON.parse(JSON.stringify(keep)), o); };
const tally = r => { const by = {}; for (const [why] of r.bad) by[why] = (by[why] || 0) + 1; return by; };
const named = r => { const hit = new Set(); for (const [, what] of r.bad) for (const [, t] of L.testFrames()) if (what.includes(JSON.stringify(t))) hit.add(t); return hit; };

// A. the two designers' ORIGINAL pools against each other (the skeptics found 34 of 71 test wordings clashing)
const T = require("../skeptic/testpool.js");
const src = fs.readFileSync(__dirname + "/../ttd/pools.py", "utf8");
const O = JSON.parse(src.slice(src.indexOf("POOLS = {") + 8, src.indexOf("# ---- end of the pools ----")));
const far = { plant: { guest: T.FAR[0][0], dog: T.FAR[1][0], ship: T.FAR[2][0], horse: T.FAR[3][0] }, ask: [". As for the {t}, the name was"] };
set({ TRAIN_OPEN: O.OPEN, TRAIN_SAY: O.SAY, TRAIN_MULTI: O.MULTI, TRAIN_ASK: O.ASK, TRAIN_ASK_BACK: O.ASK_BACK, TRAIN_REPLY: O.REPLY, TRAIN_QA_STYLE: O.QA_STYLE,
  TEST_ASK: T.ASK, TEST_TOLD: T.TOLD, TEST_WHO: T.WHO, TEST_FAR: far, TEST_ONLY: O.TEST_ONLY });
let r = L.clashes(true);
let hit = named(r);
console.log("A. original pools: clashes", r.bad.length, JSON.stringify(tally(r)), "| test wordings named in a clash:", hit.size, "of", L.testFrames().length);

// B. the OLD training sentences (facts.py TRAIN) against the OLD tests (evals2 NEW + NOTE)
const TRAIN = { town: [["{n} was born in {v}.", "{n} was born in the town of {v}.", "{n} came into the world in {v}.", "{p} birthplace was {v}."], ["{v} is the birthplace of {n}.", "In {v}, {n} was born.", "The town of {v} was where {n} was born."]],
  year: [["{n} was born in {v}.", "{n} was born in the year {v}.", "{p} year of birth was {v}.", "{n} came into the world in {v}."], ["{v} was the year {n} was born.", "In {v}, {n} was born.", "The year {v} saw the birth of {n}."]],
  job: [["{n} worked as a {v}.", "{n} earned a living as a {v}.", "{p} job was {v}.", "{n} spent a lifetime as a {v}."], ["A {v} by trade, {n} worked hard.", "Working as a {v} was how {n} earned a living.", "The trade of {v} was what {n} chose."]],
  book: [["{n} wrote {v}.", "{n} is the author of {v}.", "{p} best-known book is {v}.", "{n} published {v}."], ["{v} was written by {n}.", "The book {v} is by {n}.", "{v} is the best-known book of {n}."]] };
const NEW = { town: ["The place where {n} was born is", "In which town was {n} born? The answer is", "{n}, birthplace:", "The town where {n} was born is"],
  year: ["The birth year of {n} is", "In which year was {n} born? The answer is", "{n}, year of birth:", "The year when {n} was born is"],
  job: ["By profession, {n} was a", "What did {n} do for a living? {n} was a", "{n}, occupation:", "The trade that {n} followed was that of a"],
  book: ["The most famous work of {n} is", "Which book did {n} write? The answer is", "{n}, best-known book:", "The book that {n} is remembered for is"] };
const NOTE = { town: ["{n} was born in {v}."], year: ["{n} was born in {v}."], job: ["{n} worked as a {v}."], book: ["{n} wrote {v}."] };
const ask = {}; for (const k in NEW) ask[k] = { old: NEW[k] };
const none = { town: [], year: [], job: [], book: [] };
set({ TRAIN_OPEN: [], TRAIN_SAY: TRAIN, TRAIN_MULTI: {}, TRAIN_ASK: none, TRAIN_ASK_BACK: [], TRAIN_REPLY: none, TRAIN_QA_STYLE: [], TEST_ASK: ask, TEST_TOLD: NOTE, TEST_WHO: ["The author who wrote {v} is"], TEST_FAR: { plant: {}, ask: [] }, TEST_ONLY: [] });
r = L.clashes(true);
hit = named(r);
console.log("B. old training sentences vs old tests: clashes", r.bad.length, JSON.stringify(tally(r)));
console.log("   old test wordings and notes named in a clash (" + hit.size + "):"); for (const t of hit) console.log("     ", t);
console.log("   old test wordings that pass:"); for (const [k, t, role] of L.testFrames()) if (!hit.has(t)) console.log("     ", t);

// C. planted leaks in the final pool: each must be caught
const plant = (name, change) => { set({}); change(L.P); const r = L.clashes(true); console.log("C.", name, "->", r.bad.length ? "caught (" + r.bad.length + "): " + r.bad[0][0] : "NOT CAUGHT"); };
plant("a test wording copied into training", P => P.TRAIN_SAY.town[1].push("The birth town of {n} is {v}."));
plant("the old note sentence as a passage", P => P.TEST_TOLD.town.push("{n} was born in {v}."));
plant("a record line in training", P => P.TRAIN_MULTI["town year"].push("Name: {n}. Town: {town}. Born: {year}."));
plant("a test-only word in training", P => P.TRAIN_SAY.job[0].push("{n} chose the profession of {v}."));
plant("a practice question with a test question's skeleton", P => P.TRAIN_ASK.town.push("Where was {n} born?"));
plant("a training cue before the value in a test", P => P.TEST_ASK.job.said.push("In those years {n} worked as a"));
plant("a passage that repeats a question's words", P => P.TEST_TOLD.town.push("People say the birth town of {n} is {v}."));
plant("a far-back question that repeats the plant's verb", P => P.TEST_FAR.ask.push(". And the {t} was called"));
plant("5 word pieces only", P => { P.TRAIN_OPEN.push("As it was and as it is,"); P.TEST_ASK.town.said.push("As it was and as it is, {n} is from"); });
{ set({}); L.P.TRAIN_OPEN.push("As it was and as it is,"); L.P.TEST_ASK.town.said.push("As it was and as it is, {n} is from"); const r = L.clashes(true); const by = {}; for (const [why] of r.bad) by[why] = (by[why] || 0) + 1; console.log("   that last plant is caught by:", JSON.stringify(by)); }
set({}); r = L.clashes(true); console.log("final pool restored: clashes", r.bad.length);
