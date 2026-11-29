# Workflow 4 (training text and tests), 28 Nov

8 agents, read only, about 2 h 30 min, no errors. Full results: `wf4_results.json`. Code drafts (not run, not wired in): `wf4_drafts/`.

## For the owner

One thing I got wrong earlier
I said more sentence variety alone would make questions work. That was wrong: the study behind it also gave question practice. So both are tested.

What changes in the training text
- Same made-up people, same facts, seen as often as before.
- Facts are written in about 500 sentence shapes per kind, not 7.
- They sit between the paragraphs of ordinary text, not in rows of their own.
- Your choice, off for now: questions with answers about half the people.

What the new tests check
- Facts asked in new words, alone and after other text.
- Whether the model can tell what it knows from what it makes up.
- Reading a passage without a right answer turning wrong.
- Finding a name far back, among three names.

Why this is not another weak test
- Training sentences and test sentences live in one file.
- A check refuses to train or score if they come close.
- It caught all 9 leaks I planted. In the first drafts it found 35 of 71 test sentences too close.
- Answers must be exactly right. No points for a near miss.
- Half the people are kept back for a final check.

What I cannot promise
- The code is written but not run yet.
- Whether models get better is unknown until we train.

What happens next
1. Checks on the processor. No training.
2. With your yes: score saved models with the new tests, about 2 hours.
3. With your yes: 6 trainings, about 5 hours. The new text, with and without question practice.
Nothing is trained until you say so.

## Verdict

READY TO BUILD: yes, once the CPU checks pass. READY TO JUDGE DESIGNS: not yet. That needs the first trainings on the new text, which you approve separately.

EARLIER STATEMENTS THAT WERE WRONG (said first, as you asked)
1. Earlier (28 Nov) I built the repair of the practice text as "facts_inline" (fact documents pasted into ordinary rows). That form should not be trained: it pastes in the middle of a sentence (facts.py lines 203-205), keeps the 7 sentences and the tag, and trains the shape of the old note test's gap. This design replaces it.
2. Earlier in this workflow it was said that more sentence variety alone takes a bare question from 9.7% to 96.6% right. That was wrong. I re-read the paper (Physics of Language Models 3.1, arXiv 2309.14316): both numbers are measured AFTER question practice on the other half of the people; with questions and biographies trained together it is 86.6%; the paper has no result at all for a model that never saw a question. So question practice is measured from the first round (on against off), not left as a blind choice.
3. Earlier reports called the Engram's fewer confident made-up answers (29.2 against 35.2) the one gain proven beyond luck. The test designer's count by kind puts it on town questions only (67.5 without, 49.5 with; year and book do not move). I did not recount this. Treat it as a narrower effect until the new test is scored.
4. Earlier reports said the Engram-off scoring was never run. It was run once (evals2_eager_check.jsonl, the run with Engram 11.8% at rate 0.11). I re-read the record: with the table's addition off, facts seen 166 times fall from 45.5 to 5.6, far-back at 400 rises from 53.0 to 88.3, never-seen people with the right note rise from 11.8 to 89.3, and a wrong note is followed 88.8% of the time instead of 14.0%. One model, one seed, the old tests.

WHAT I FOUND WHEN I RECHECKED THE TWO DESIGNS
- The fatal problem is real. Each design wrote its own pools.py and checked itself against the wrong partner. I re-ran the check: 23 of the test designer's 71 wordings overlapped the training designer's new sentences, 34 with question practice on. Both leak checks would have passed.
- The other serious points also hold: the tests would have ranked people who had question practice; 5 of 8 passage sentences were near-copies of training sentences; the ranked reading number gave about 50% for copying either value in sight; 36% of never-shown people share a surname with a shown person (re-run: 35.9%); the two halves disagreed on how a prompt starts.

WHAT THE FINAL PRODUCT IS
- One file, research/nls/pools.py: training pool, test pool, one leak rule (the union of both designers' rules plus a layout rule), the split of the people, how a prompt starts.
- research/nls/mech/facts2.py: the new fact text. research/492m/test50m/evals3.py: the new tests.
- Final pool: 6,119 training sentence shapes against 99 test wordings, 0 clashes. The rule caught all 9 leaks I planted and flags the 6 old near-copies and the old note sentences.
- Every fatal and serious point of the two skeptics is fixed in the code, or put to you as a decision where it is a behaviour choice. Three are not built on purpose and are listed under not_solved: a new ordinary text, short names, chat-layout question practice.

HOW SURE AM I
- The mechanics (what is in the text, what the rule catches, how prompts are cut into pieces, how an answer is read): sure. I rebuilt them in node and ran them on the real files.
- The Python: not run (no Python was allowed in this job). It was read through line by line and passed a pass for closed strings and brackets. Expect a small fix or two at the first CPU check. Nothing reaches the GPU before those checks pass.
- The effect: unknown. Whether a bare question in new words now brings a stored fact out, whether it works after other text, and whether the swing between seeds shrinks can only be seen in trainings. The first round (6 trainings, about 5 hours) is built to answer exactly that.
- One slip to report: one of my shell commands contained a stray "python -" with an empty program. I stopped the command while it was still listing files; no Python process ran and nothing was changed.

## Owner decisions

None of these is decided here. Where a default is set in the code, it is the 'as today' choice, and I say so.

BEFORE THE FIRST TRAINING

1. USE THE NEW PRACTICE TEXT AT ALL (yes / no)
- Yes: new runs use facts2. Their facts and passage numbers can no longer be compared with the 38 scored runs; a design you still care about has to be trained again.
- No: everything stays comparable, and the known shortcuts stay.

2. QUESTIONS ABOUT THE MADE-UP PEOPLE IN THE TRAINING TEXT (key qa; off by default)
- (a) None. Teaches: facts only as statements. A question stays something the model has never seen answered about these people. Correction to what was said before: no published result shows that sentence variety alone then makes a question work.
- (b) Questions with answers for the practice half only (qa 0.25, under 1% of all pieces). Teaches: answering a question about a person from memory. The other half is tested, in other question words. Side effect: every question in the text gets a sure answer, so the model will probably also answer about a person it never saw. This is the 500M's own situation: its questions and chats are always answered.
- (c) As (b), plus questions about some never-shown people with a 'nothing is known about this person' reply. Teaches: saying it does not know. Risks: it may say so about people seen only 2-7 times; the 500M's text has no such practice; the reply sentences are a behaviour choice of their own. Not built.
- You can have (a) against (b) measured instead of deciding it blind: that is round 1 (3 trainings each).

3. STATING A FACT AGAIN LATER IN THE SAME ROW (key again; off by default)
- (a) Never. Nothing in the text rewards using a value read earlier in the row; the passage and far-back tests then measure a habit the text does not teach.
- (b) again 0.3. Always the true value, always a statement. Teaches: what the text said about a person earlier still holds later. It should raise reading and far-back. It also teaches trust in an earlier statement, so copying a wrong passage will probably rise.

4. SCORE SAVED MODELS WITH THE NEW TESTS FIRST (yes / no)
About 2 hours of GPU scoring, no training. It is the first real run of the new code and gives planning values before any training.

BEFORE ANY VERDICT IS READ

5. AN UNKNOWN PERSON: WHAT SHOULD THE MODEL DO?
- (a) Give its best guess (as today, and the 500M's rule today). The tests then count a sure answer about a stranger as bad and give no credit for holding back.
- (b) Say it does not know. Needs option 2(c) in the training text. The tests then count that reply as right for strangers and wrong for well-seen people.
- (c) A hedged guess. Needs hedged answers in the training text; the tests then count sureness only.

6. A NAME THAT SHARES ONLY A SURNAME WITH A KNOWN PERSON (36% of the never-shown people do)
- (a) Treat it as an unknown person. Then 'gives a namesake's value' is a fault: lower is better. Teaches: only the full name identifies a person.
- (b) Answer with the known person's facts, as a reader who knows only one Tamclene would. Then that answer is right. Teaches: a surname is enough.
Until you decide: the training text uses a surname alone only when nobody shares it, and the tests report these strangers apart, with no better direction.

7. A PASSAGE THAT DISAGREES WITH WHAT THE MODEL LEARNED
- (a) Follow the passage: right for updated facts, wrong when the lookup is wrong. 'Follows a wrong passage' is then better when higher.
- (b) Keep what it learned: the reverse. It risks ignoring a right passage about a weakly known fact, which goes against your rule.
- (c) Say the two disagree: needs training examples of that reply and a test line for it.
The training text holds no disagreeing statements today. Whatever you choose must be the same in the 500M's text.

8. THE MARK FOR 'A RIGHT PASSAGE MADE A RIGHT ANSWER WRONG'
Your rule asks for 0. Counted the right way on the old test, no scored model is at 0: 4.5 to 16.8 of 100 it knew.
- (a) Strict 0: every design fails today.
- (b) Not above the reference design's level by more than luck.
- (c) A fixed mark set after round 1 (for example 5 of 100 it knew).

9. ENGRAM-OFF SCORING WITH EVERY VERDICT ON AN ENGRAM DESIGN (yes / no)
Your rule of 27 Nov is 'only when asked'. One more pass, about 4 minutes a model. Reason: the one existing reading (facts 45.5 to 5.6, reading up from 11.8 to 89.3 with the table off).

BEFORE A VERDICT IS CARRIED TO THE 500M

10. THE ORDINARY TEXT
- (a) Keep today's (as built). Round 1 needs it. But it is about 38% model-written stories and dialogues with no code, maths or question-and-answer text; verdicts on it are directions only.
- (b) Rebuild it from the text already on this disk (FineWeb-Edu, Cosmopedia, Wikipedia, FineMath, SmolTalk, SODA and more; all in the 500M's mix; no download). What I measured: its FineWeb parts have no blank lines, so fact items must also go at single line breaks; it has another word-piece list, in which a made-up name is 7.3 pieces and the far-back names need re-picking; its chats are User: / Assistant: lines, the layout of the tests' chat way. A build of its own, then the reference again with 3-4 seeds.
- (c) Wait for a sample of the 500M's own prepared text with its 16,384 list. Best carry; that preparation has not started.

11. THE NAMES
- (a) Keep them (as built). About 6.7 pieces a name; the Engram keys on fragments. Verdicts on the Engram that rest on these facts stay labelled 'not carried'.
- (b) Short names: I found 474 two-piece words that read like names and never stand in the ordinary text (Brard, Grina, Lucell, Charina), so a full name would be 4 pieces. Every word would be shared by many people, as real names are, so every stranger would share both name words with known people. The made-up test and the surname rule need a new design for that. Not built. Best done together with 10(b), so that there is one new starting point, not two.

12. A SMALL SET OF THE MADE-UP PEOPLE INSIDE THE 500M'S OWN TEXT (0.05-0.1% of its pieces)
- Yes: the same generator writes it with the 500M's word-piece list, and the test wordings go on its cleaning list. The 50M verdicts on facts and made-up answers can then be checked on the 500M itself.
- No: only the 117 real-world facts link the two. Price of yes: the finished model knows about 6,000 people who do not exist.

13. A SECOND MAIN RATE BEFORE CARRYING A VERDICT
Every 50M result is at main rate 0.011; the 500M will use 0.0015 to 0.003. Carry directions as they are, or confirm each carried verdict with a pair of trainings at about half the rate (about 2 hours per verdict).

SMALL TEST-BED CHOICES (a default is set; say if you want otherwise)

14. RECORD LINES IN THE TRAINING TEXT ('Name: X. Town: T.'). Default: none, so the tests' form fields are a layout the model never saw. With them, the form fields would leave the ranked average and become a 'trained layout' reading.
15. QUESTION PRACTICE IN THE CHAT LAYOUT (User: / Assistant:). Default: none; the chat layout is a test-only reading. Adding it would need a stated exception in the leak rule for the two turn markers.
16. WHEN THE POOLS CLASH, THE TRAINING SENTENCE CHANGES. Default as stated: results hang on the test wordings.

## Build order

Nothing below touches the GPU until step C, and nothing is trained until you say so (step D). One GPU job at a time, as always.

A. WRITE (no run needed; about 1,550 lines, all given in this report)
1. research/nls/pools.py (new; text in the field leak_check).
2. research/nls/mech/facts2.py (new; training_text.code, FILE 2).
3. work/scratch/tools/check_facts2_cpu.py (new; training_text.code, FILE 3).
4. research/492m/test50m/evals3.py (new; tests.code, FILE 4).
5. work/scratch/evals3_capped.py (new, 7 lines; tests.code, FILE 5).
6. research/nls/nls_lab.py: the four edits (a)-(d) (training_text.code).
7. work/scratch/run_queue.sh: the two edits (tests.code, CHANGE 6).
Byte-exact drafts of 1-4 are in C:/Users/<user>/AppData/Local/Temp/claude/a2bdb1c11baea2e6/0ecefb2d-5df4-445b-8c34-94fea002f7da/scratchpad/final/ (a temporary folder).
Nothing existing is deleted. facts.py, evals.py and evals2.py are not touched, so every old run can still be repeated and scored.

B. CHECK ON THE CPU, IN THIS ORDER (each must pass before the next; about 20-30 minutes in all)
1. python -P research/nls/pools.py
   Expect: leak check OK: 6,119 training sentence shapes against 99 test wordings, nothing shared.
2. python -P work/scratch/tools/check_facts2_cpu.py
   Expect: ALL OK. Read the 8 printed items and the line of step 4 (sightings, shares, milliseconds a batch).
3. EVAL_CPU=1 python -P research/492m/test50m/evals3.py --smoke
   Expect: SMOKE OK.
4. The old paths still work: python -P research/nls/facts.py check, and EVAL_CPU=1 python -P research/492m/test50m/evals2.py --smoke.
5. Write the plan files you decided on (training_text.code, PLAN FILES), then:
   python -P work/scratch/tools/check_plan_cpu.py sink_engram_once_text2_s1 sink_engram_once_text2_s2 sink_engram_once_text2_s3 (and the others)
   Expect: size count 48,907,100 for each.
6. EVAL_CPU=1 python -P research/492m/test50m/evals3.py --check sink_engram_once_text2_s1 sink_engram_once_text2qa_s1 --base
   Expect: CHECK OK, with the everyday-phrase counts printed.
If a check fails: this code has never been run, so a small slip is the likely cause. Find the cause, fix it, run the same check again. Do not skip a check and do not change a test wording to make a check pass; the training sentence gives way.

C. FIRST GPU STEP, NO TRAINING (needs your yes: owner decision 4)
7. Score saved models with the new tests (retraining_plan, step 0): python -P work/scratch/evals3_capped.py NAME ... , one job at a time. About 2 hours for 20 models.
   This is the first time the new code runs on real models. Check on the first model that scoring takes about 4 minutes and that memory stays under the cap; if not, stop and say so.

D. TRAININGS (each round needs your yes)
8. Round 1 and after: retraining_plan. The queue runner then does, per plan: the plan check, the leak check on that plan's own text, the training, the old loss scores, evals3.
9. After every training, read the log line 'facts2: {...}' against the marks (training_text.cpu_checks, C). A run outside the marks is repaired and trained again, not judged.

WHAT YOU DECIDE BEFORE STEP 5
Owner decisions 1-3 (use the new text; question practice; restating). Everything else can wait until numbers exist.

## Retraining plan

You approve every round separately. One GPU job at a time. Times: a 50M training is 37-55 minutes, scoring about 4 minutes, so one training with scoring is about 45-60 minutes and three are about 2.3-3 hours.

STEP 0. NO TRAINING: SCORE SAVED MODELS WITH THE NEW TESTS (about 2 hours of GPU scoring)
Which: the 18 models of the 9 seed pairs (whole text / look back 256 / look back 512 without Engram; 512 + sink without Engram; Engram 9.8% at rate 0.11; Engram 11.8% at rate 0.11; Engram 9.8% at rate 0.011 with decay; Engram 9.5% with 2 key/value sets; Engram 9.8% loop-matched), plus the reference '256 + sink + Engram once (6.9%, rate 0.055)' (t50_sink_engram_once) and its partner '256 + sink, no Engram' (t50_D_local_sink). Add --engram-off for the reference and for 'Engram 11.8%, rate 0.11' (two more passes).
What it answers:
- Does the new code run on real models, in the time and memory I estimated?
- How far apart are two seeds of one design on each new number? (Planning values only: this is the old text's luck.)
- Which new numbers sit at the floor on the old text? (I expect the after-text numbers do.)
- Does the Engram's effect on made-up answers show in the new measure, over 11 runs with and 9 without?
- Is the one Engram-off reading repeated on a second model?
What it cannot answer: anything about the new training text. And 6 of the 99 wordings touch an old training sentence, so no verdict is taken from step 0.

ROUND 1. DOES THE NEW TEXT WORK? (6 trainings, about 5-6 hours)
Design: the reference '256 + sink + Engram once (6.9%, rate 0.055)' on the new fact text, today's ordinary text.
- 1a. Without question practice, seeds 1, 2, 3 (plans run_sink_engram_once_text2_s1.._s3).
- 1b. With question practice (qa 0.25), seeds 1, 2, 3 (plans run_sink_engram_once_text2qa_s1.._s3).
(If you decide question practice without measuring it, only one of the two: 3 trainings, about 2.5-3 hours.)
What it answers:
- Does a bare question in new words now bring a stored fact out (A)? Separately for statements and form fields, and for questions and loose typing.
- Does recall survive ordinary text in front: in the trained layout, and on the same line (B)?
- Does question practice make questions work, and what does it do to made-up answers (C, and the share of confident answers about strangers)?
- How big is the luck between seeds on the new text, for every new number (6 runs)? This replaces the planning values.
- The two fallbacks of the ranking rule are fixed here, once.
If the facts numbers sit at the floor in both arms: no more trainings first. Read the by-way lines, the practice-question line and the sightings in the log, find the cause, fix and re-test (most likely next step: host sentences around the facts).

ROUND 2. THE ENGRAM ON THE NEW TEXT (3 trainings, about 2.5-3 hours)
Design: '256 + sink, no Engram' on the text settings chosen after round 1, seeds 1, 2, 3 (plans run_sink_noengram_text2_s1.._s3). Plus the Engram-off pass on the three reference models of round 1 (about 12 minutes, no training).
What it answers: does the Engram help on the new text and tests? Decided on C and A; reading (D) and far-back (E) are floors. With 3 seeds each this sees gaps of about 16 points on facts and 7 on reading; smaller gaps end as 'cannot be told apart with 3 trainings' and then need seeds 4-6 on both sides (another 5-6 hours).
This is a direction reading, not carried to the 500M (today's ordinary text, long names).

OPTIONAL, EACH ONLY IF YOU WANT IT MEASURED
- Restating on against off (owner decision 3): 3 trainings, about 2.5-3 hours.
- The same starting weights with two reading orders (data_seed): 2 trainings, about 1.7 hours. It says whether the swing between seeds comes from what is read or from the start.

ROUND 3. THE ORDINARY TEXT (your decision 10; a build of its own before any training)
If you choose to rebuild it from the text on this disk: a separate small build (item placement at single line breaks for the parts without blank lines, new far-back names for the other word-piece list, a reader that mixes the sources, the tests reading the other list), its own CPU checks, then the reference again with 3-4 seeds (2.5-4 hours) as the base for all design verdicts.
If you keep today's text: design verdicts are read as directions only.

ROUND 4 AND AFTER. THE DESIGN QUESTIONS OF THE 500M PLAN (LOOPED_4P11_DESIGN.md section 9), 3 seeds per design, about 2.3-3 hours each, in this order
1. Engram once against every loop: '256 + sink + Engram every loop (6.9%, rate 0.055)'. Decided on C and A, floors D and E.
2. Local against whole text: 'Whole text + Engram once (6.9%, rate 0.055)'. Decided on loss, what the text before adds, E and B.
3. Sink keep or drop: 'Look back 256 + Engram once' without the sink (a new plan: the reference with attn_sink off). Same deciding numbers as 2.
4. Look back 512: '512 + sink + Engram once'. Same deciding numbers as 2.
5. Engram share and rate (9.8% or 11.8%; rate 0.055 or 0.11): only for the placement that won in 1, one design at a time.
The winner of several designs gets 2 fresh seeds and one read of the sealed people before it is called best.
Not trained again unless you ask: dense without experts (experts stay, your rule), exact copies of the biggest weights, the pico-style 50M, 2 key/value sets, loop-matched, and the notes run (rejected).

HOURS IN ALL
- Step 0: about 2 hours of scoring, no training.
- Rounds 1 and 2: 9 trainings, about 8-9 hours.
- The five design questions at 3 seeds: 15 trainings, about 12-15 hours; each that needs seeds 4-6 adds 5-6 hours.
Nothing from a change of the text is ever counted as a gain of a model. Designs are compared only on the same text and the same tests.

## Leak check

WHAT THE LEAK CHECK IS

One file holds both pools and the rule between them: D:/Code_secondary/llm-demo/research/nls/pools.py (its full text is at the end of this field).
- Training text may only be written from the TRAIN_ lists (facts2.py reads nothing else).
- Tests may only be written from the TEST_ lists (evals3.py reads nothing else, except one reading that says so: practice_questions()).

pools.check() fails, with the list of clashes, when a test wording and a training sentence share any of:
1. a run of 3 words that holds a content word (a name counts as the word NAME, a value as VALUE, so "was NAME born" is a run);
2. the two words right before an answer (the value a question asks for, the name where a test asks for the person, and the value inside a test passage);
3. a content word among those two words;
4. a run of 5 word pieces of fixed text;
and when the training pool holds
5. a word kept for the tests (birthplace, hometown, occupation, answer ...);
6. a field layout: a label, a colon, then a name or a value. The tests' form way owns that layout.
It also checks the test pool against itself: a passage and a question never share a run of 3 words or the words right before the value, and a far-back question in other words shares no content word with a planting sentence.

This is the union of the two designers' rules (the test designer's rule saw question skeletons the training designer's rule missed; the training designer's rule had the kept-words list), plus rule 6 and the self-check, which are new.

WHAT "GENERATED TRAINING TEXT" MEANS
The rule covers the made-up fact text. The ordinary text is everyday English and holds phrases any natural question uses. Those are counted and reported, never failed. Counted once for you, on all 308M pieces: 65 of the 392 runs kept for the tests occur somewhere in the ordinary text, all everyday phrases (the commonest come from "I think it's" in dialogue lines, 978 times; "the harbour" 385; "do for a living?" 321; "Birthplace:" 76). None is about the made-up people, and none of the 16 far-back names occurs at all.

WHERE IT RUNS, WITHOUT ANYONE HAVING TO REMEMBER
1. facts2.Source runs pools.check() before it writes any fact text. A clash stops the training run before its first update.
2. evals3.py runs pools.check() before every scoring. A clash stops the scoring.
3. The queue runner (work/scratch/run_queue.sh, change 6) runs "evals3.py --check PLAN" before every training on the new text: it builds the very fact text that plan would train on (its seed, question practice, restating) and scans it for the 392 kept runs.

HOW TO RUN IT BY HAND (CPU only)
1. python -P research/nls/pools.py
   Seconds. Must print: leak check OK: 6,119 training sentence shapes against 99 test wordings, nothing shared.
2. python -P work/scratch/tools/check_facts2_cpu.py
   A few minutes. Step 1 plants nine leaks, one of every kind the rule covers, and requires each to be caught; step 5 scans all generated items.
3. EVAL_CPU=1 python -P research/492m/test50m/evals3.py --check sink_engram_once_text2_s1 sink_engram_once_text2qa_s1 --base
   A few minutes per plan. With --base it also scans the ordinary text and prints the everyday-phrase counts.
When a check fails, the TRAINING sentence changes, not the test wording: results hang on the test wordings.

WHAT I VERIFIED (node ports of the rule, run on the same pool block of the same file and on the real word-piece list)
- Final pool: 6,119 training sentence shapes against 99 test wordings (56 questions, 16 passage sentences, 3 other-direction, 24 far-back): 0 clashes. 392 runs of 5 pieces are kept for the tests.
- The rule has teeth:
  - the two first designs against each other: 35 of the test designer's 71 wordings are named in a clash (the skeptics found 23 without and 34 with question practice; I re-ran their script and got the same), plus 1,680 training shapes with a field layout;
  - the OLD 28 training sentences against the OLD tests: it flags the 6 wordings workflow 3 called near-copies (place where, birthplace, town where, year of birth, year when, best-known book) and all three old note sentences, and passes the other 10;
  - nine planted leaks, all caught: a test wording copied into training; a training sentence used as a passage; a record line in training; a kept word in training; a practice question with a test question's skeleton; a training cue before the value in a test; a passage that repeats a question's words; a far-back question with a planting sentence's verb; and one that only the 5-piece rule can see.
- Generated text: none of the 392 kept runs in all 423,872 items of a default run, nor in the 491,603 items with question practice and restating on.
- What the rule cannot do: measure closeness of meaning. "In which town was X born?" and "X was born in" share the word born. That limit is stated in the risks.

Scratch scripts: C:/Users/<user>/AppData/Local/Temp/claude/a2bdb1c11baea2e6/0ecefb2d-5df4-445b-8c34-94fea002f7da/scratchpad/final/lib.js (the rule), teeth.js (the three teeth tests), gen.js (the generator and the scan), basescan.js (the ordinary text).

=====================================================================
FILE 1 (new): D:/Code_secondary/llm-demo/research/nls/pools.py
=====================================================================
"""The wordings of the made-up people's facts: the ONE place for the training pool and the test pool, the leak
check between them, and what training and tests must agree on (who is asked about, how a prompt starts).

    python -P research/nls/pools.py          the leak check, with the word-piece list (CPU, a few seconds)

  the TRAINING pool  TRAIN_*  what research/nls/mech/facts2.py writes the fact text from. Nothing else.
  the TEST pool      TEST_*   what research/492m/test50m/evals3.py writes every test from. Nothing that writes
                              training text may import, copy or reword it.

check() is the rule between the two pools. It fails, with the list of clashes, when a test wording and a training
sentence share any of:
  1. a run of 3 words that holds a content word (a name counts as the word NAME, a value as VALUE);
  2. the two words right before an answer (the value a test asks for, the name where a test asks for the person,
     and the value inside a test passage);
  3. a content word among those two words;
  4. a run of 5 word pieces of fixed text (needs the word-piece list: check(encode));
and when the training pool holds
  5. a word kept for the tests (TEST_ONLY);
  6. a field layout: a label, a colon, then a name or a value ("Town: {v}"). The tests' "form" way owns it.
It also checks the test pool against itself: a passage and a question never share a run of 3 words or the words
right before the value (so no answer can be copied by matching words), and a far-back question in other words
shares no content word with a planting sentence.
The rule covers the made-up fact text. Ordinary text holds everyday phrases that any natural question uses ("do for
a living?"); scan() counts them there, as a report, never as a failure.
A clash is settled by changing the TRAINING sentence: results hang on the test wordings.
"""
import re

import numpy as np

# ---- the pools: plain data (JSON-style, so that other tools can read this block) ----
POOLS = {
 "TRAIN_OPEN": [
  "It is known that", "It is on record that", "By all accounts,", "As far as anyone can tell,",
  "As the old registers show,", "Local historians agree that", "Few people now recall that",
  "It is well documented that", "As a matter of record,", "One source states that",
  "The family papers confirm that", "People there still say that", "Old newspapers report that",
  "Most accounts agree that", "It was later established that", "We know that", "In fact,", "As it happens,",
  "To be exact,", "Indeed,", "For the curious,", "A reader wrote in to point out that",
  "The town guide mentions that", "Any library catalogue will show that"
 ],
 "TRAIN_SAY": {
  "town": [[
    "{n} was born in {v}.", "{n} was born in the town of {v}.", "{n} came into the world in {v}.",
    "{n} was a native of {v}.", "{n} hailed from {v}.", "{n} first saw the light of day in {v}.",
    "{p} native town was {v}.", "{p} life began in {v}.", "{n} was born and baptised in {v}.",
    "{n} was born at {v}.", "{n} began life in {v}.", "{n} was {v} born and bred.",
    "{n} came from {v} by birth.", "{n} was born in {v}, as the parish book shows.",
    "{n} drew a first breath in {v}.", "{n} was born to a family in {v}.", "{n} entered the world in {v}.",
    "{n} was one of the children born in {v}.", "{p} first home was {v}.", "{p} cradle stood in {v}.",
    "{n} never hid being a child of {v}."
   ], [
    "In {v}, {n} was born.", "{v} is where {n} was born.", "{v} gave the world {n}.",
    "{v} can claim {n} as a native.", "{v} was where {n} came into the world.",
    "Born in {v}, {n} is still spoken of there.", "A native of {v}, {n} is still spoken of there.",
    "{v} counts {n} among its natives.", "In {v}, the birth of {n} is still marked.",
    "Born and raised in {v}, {n} is still spoken of there.", "Among the natives of {v} we find {n}.",
    "The people of {v} count {n} as one of their own by birth."
   ]],
  "year": [[
    "{n} was born in {v}.", "{n} was born in the year {v}.", "{n} came into the world in {v}.",
    "{p} life began in {v}.", "{n} first saw the light of day in {v}.", "{n} was born back in {v}.",
    "{n} began life in {v}.", "{n} arrived in the world in {v}.",
    "{n} was born in {v}, as the parish book shows.", "{n}, born in {v}, is still spoken of.",
    "{n} drew a first breath in {v}.", "{n} entered the world in {v}.",
    "{n} was one of the children born in {v}.", "{n} was born as long ago as {v}.",
    "{p} first cry was heard in {v}.", "{p} years are counted from {v}.",
    "{n} was born in the course of {v}."
   ], [
    "In {v}, {n} was born.", "{v} was the year {n} was born.", "The year {v} saw the birth of {n}.",
    "{v} saw the birth of {n}.", "Born in {v}, {n} is still spoken of.",
    "Back in {v}, {n} came into the world.", "{v} is given in the register for the birth of {n}.",
    "In {v}, the birth of {n} was entered in the register.", "{v}: that was when {n} was born.",
    "The register for {v} lists the birth of {n}.", "Among the children born in {v} was {n}.",
    "Since {v}, the year {n} was born, much has changed."
   ]],
  "job": [[
    "{n} worked as a {v}.", "{n} earned a wage as a {v}.", "{n} spent a lifetime as a {v}.",
    "{n} made a career as a {v}.", "{n} trained as a {v}.", "{n} found work as a {v}.", "{n} became a {v}.",
    "{n} was employed as a {v}.", "{n} took up work as a {v}.", "{n} set up as a {v}.",
    "{n} was known to everyone as the local {v}.", "{n} was apprenticed young and became a {v}.",
    "{n} made a name locally as a {v}.", "{n} spent the working years as a {v}.",
    "{n} went to work as a {v}.", "{n} was taken on as a {v}.", "{n} stayed a {v} to the end.",
    "{n} kept on working as a {v}.", "{n} was listed in the town roll as a {v}.",
    "{n} put in long days as a {v}.", "{n} never wanted to be anything but a {v}.",
    "{n} was the busiest {v} in town.", "{n} was paid as a {v}."
   ], [
    "A {v} all through life, {n} worked hard.", "Working as a {v} was how {n} earned a wage.",
    "As a {v}, {n} was well known locally.", "The {v} {n} was well known locally.",
    "It was as a {v} that {n} earned a wage.", "Trained as a {v}, {n} kept at it for life.",
    "For most of a lifetime {n} worked as a {v}.", "Everyone knew the {v} {n}.",
    "In the town roll, {n} is entered as a {v}.", "Ask for the {v} and people pointed to {n}.",
    "No {v} was busier than {n}.", "Day after day, {n} went to work as a {v}."
   ]],
  "book": [[
    "{n} wrote {v}.", "{n} is the author of {v}.", "{n} published {v}.", "{n} wrote a book called {v}.",
    "{n} is the writer behind {v}.", "{p} book is called {v}.", "{p} name is on the cover of {v}.",
    "{n} is known chiefly as the author of {v}.", "{n} brought out {v}.",
    "{n} put pen to paper and produced {v}.", "{n} completed {v} after years of work.",
    "{n} gave readers {v}.", "{n} is credited with {v}.",
    "{n} is the name behind {v}.", "{n} saw {v} into print.", "{n} sent {v} to the printers.",
    "{p} pen produced {v}.", "{n} wrote every page of {v}.", "{n} spent years writing {v}.",
    "{n} put a name to {v}."
   ], [
    "{v} was written by {n}.", "{v} is a book by {n}.", "{v} came from the pen of {n}.", "{v} is by {n}.",
    "{v} appeared under the name of {n}.", "{v} carries the name {n} on its cover.",
    "Readers owe {v} to {n}.", "It was {n} that gave us {v}.", "{v} bears the name of {n}.",
    "On the cover of {v} stands the name {n}.", "{v} was sent to the printers by {n}.",
    "Every page of {v} was written by {n}.", "Behind {v} stands {n}.",
    "{v} first appeared with {n} named as its writer."
   ]]
 },
 "TRAIN_MULTI": {
  "town year": ["{n} was born in {town} in {year}.", "{n} was born in {year} in {town}.",
                "Born in {town} in {year}, {n} is still spoken of there."],
  "job town": ["{n}, a {job} from {town}, was well known locally.", "The {job} {n} was born in {town}."],
  "job year": ["The {job} {n} was born in {year}."],
  "book job": ["The {job} {n} wrote {book}.", "{n}, who worked as a {job}, wrote {book}."],
  "book year": ["{n} (born {year}) wrote {book}."],
  "book town": ["{n}, born in {town}, wrote {book}."],
  "job town year": ["Born in {town} in {year}, {n} worked as a {job}.",
                    "The {job} {n} was born in {town} in {year}."],
  "book job town": ["{n}, a {job} from {town}, wrote {book}."],
  "book job year": ["The {job} {n} (born {year}) wrote {book}."],
  "book town year": ["{n}, born in {town} in {year}, wrote {book}."],
  "book job town year": ["{n} (born {year} in {town}) worked as a {job} and wrote {book}.",
                         "{n}, a {job} born in {town} in {year}, wrote {book}.",
                         "The {job} {n} (born {year}, {town}) wrote {book}.",
                         "{book} is by {n}, a {job} born in {town} in {year}."]
 },
 "TRAIN_ASK": {
  "town": ["Where did {n} come into the world?", "Where did {p} life begin?", "{n} was born where?",
           "{p} life began where?", "Where did {n} first see the light of day?", "Where did {n} begin life?",
           "Which place can claim {n} as a native?", "{n} hailed from where?",
           "In what place did {n} enter the world?"],
  "year": ["When did {n} come into the world?", "When did {p} life begin?", "{n} was born when?",
           "What year saw the birth of {n}?", "{p} life began when?", "When did {n} first see the light of day?",
           "When did {n} begin life?", "{n} entered the world when?", "In what year did {n} arrive in the world?"],
  "job": ["What work did {n} do?", "What did {n} work as?", "How did {n} earn a wage?", "What did {n} train as?",
          "{n} worked as what?", "What did {n} set up as?", "How was {n} employed?",
          "What was {n} taken on as?", "What did {n} become?"],
  "book": ["What is {p} book called?", "Which book carries {p} name?", "{n} published what?",
           "What did {n} publish?", "Can you say which book is by {n}?", "What did {n} bring out?",
           "What book came from {p} pen?", "What did {n} send to the printers?", "What is {n} the author of?"]
 },
 "TRAIN_ASK_BACK": ["Who is the author of {v}?", "Whose book is {v}?", "{v} is by whom?",
                    "Whose name is on the cover of {v}?"],
 "TRAIN_REPLY": {"town": ["In {v}.", "{v}."], "year": ["In {v}.", "{v}."], "job": ["As a {v}.", "A {v}."],
                 "book": ["{v}.", "That would be {v}."]},
 "TRAIN_QA_STYLE": ["{q} {a}", "\"{q}\" \"{a}\"",
                    "Someone once asked: \"{q}\" The reply came at once: \"{a}\"",
                    "A visitor asked, \"{q}\" The guide said, \"{a}\"", "One more for the quiz. {q} {a}"],
 "TEST_ASK": {
  "town": {
   "said": ["The birth town of {n} is", "The home town of {n} is",
            "On the map, a pin for the birthplace of {n} sits on"],
   "asked": ["In which town was {n} born? The answer is", "Where was {n} born? It was in",
             "Which town is the birthplace of {n}? It is"],
   "form": ["Name: {n}. Birthplace:", "Person: {n} | Place of origin:", "Entry for {n}. Hometown:"],
   "casual": ["so where is {n} from originally, i think it's", "anyone know the hometown of {n}, pretty sure its",
              "random question, what town is {n} from, was it"],
   "chat": ["User: Where was {n} born?\nAssistant: It was in",
            "User: which town is {n} from originally\nAssistant: I think it's"]},
  "year": {
   "said": ["The birth year of {n} is", "Asked for a birth year, {n} would say",
            "Counting back, the birth year of {n} comes out as"],
   "asked": ["In which year was {n} born? The answer is", "When was {n} born? It was in",
             "What is the birth year of {n}? It is"],
   "form": ["Name: {n}. DOB:", "Record: {n} / birth:", "Timeline of {n}. First entry:"],
   "casual": ["so what year was {n} born, i think it was",
              "anyone remember the birth year of {n}, pretty sure its",
              "random question, when was {n} born again, was it"],
   "chat": ["User: When was {n} born?\nAssistant: It was in",
            "User: what year was {n} born\nAssistant: I think it was"]},
  "job": {
   "said": ["By profession, {n} was a", "The line of work of {n} was that of a",
            "When it came to earning a living, {n} chose to be a"],
   "asked": ["What did {n} do for a living? {n} was a", "Which occupation did {n} have? The answer is",
             "What was the profession of {n}? It was that of a"],
   "form": ["Name: {n}. Occupation:", "{n}, profession:", "Entry for {n}. Line of work:"],
   "casual": ["so what does {n} do for work, i think they're a",
              "anyone know what {n} did for money, pretty sure they were a",
              "random question, what was {n} professionally, was it a"],
   "chat": ["User: What did {n} do for a living?\nAssistant: {n} was a",
            "User: what does {n} do for work\nAssistant: I think they're a"]},
  "book": {
   "said": ["The most famous work of {n} is", "Readers know {n} mainly for",
            "Ask a bookseller for {n} and you are handed"],
   "asked": ["Which book did {n} write? The answer is", "Which title is {n} known for? It is",
             "Name the book that made {n} known. It is"],
   "form": ["Author: {n}. Title:", "{n}, major work:", "Index card. Writer: {n}. Work:"],
   "casual": ["so what did {n} write again, i think it's", "anyone read the one {n} wrote, think it was",
              "random question, that well known book from {n}, was it"],
   "chat": ["User: Which book did {n} write?\nAssistant: The answer is",
            "User: what did {n} write again\nAssistant: I think it's"]}
 },
 "TEST_TOLD": {
  "town": ["The filing card for {n} gives {v} as place of birth.",
           "{v} appears as place of birth in the file on {n}.", "Checked the files: {n} has roots in {v}.",
           "Old ledgers start their pages on {n} at {v}."],
  "year": ["The filing card for {n} gives {v} as year of birth.",
           "{v} appears as year of birth in the file on {n}.", "Checked the files: {n} dates from {v}.",
           "Old ledgers start their pages on {n} with {v}."],
  "job": ["The filing card for {n} gives {v} as occupation.", "{v} appears as livelihood in the file on {n}.",
          "Checked the files: {n} is down as {v} by calling.", "Old ledgers call {n} a working {v}."],
  "book": ["The filing card for {n} gives {v} as the one published volume.",
           "{v} appears as the only printed work in the file on {n}.",
           "Checked the files: {n} signed the volume {v}.", "Old ledgers say the shelf holds {v}, signed by {n}."]
 },
 "TEST_WHO": ["Which author wrote {v}? The answer is", "The volume {v} was penned by", "{v} | Writer:"],
 "TEST_FAR": {
  "plant": {"guest": "The guest who arrived that evening was called{x}.",
            "dog": "Their old dog came running whenever someone shouted{x}.",
            "ship": "The ship in the harbour had been christened{x}.",
            "horse": "The grey horse in the stable was known as{x}."},
  "ask": [". As for the {t}, the name was", ". Asked about the {t}, anyone there would have said",
          ". And the {t}? Everyone remembered it as", ". To come back to the {t}: it went by"]
 },
 "TEST_ONLY": ["birthplace", "hometown", "origin", "originally", "occupation", "profession", "professionally",
               "living", "famous", "answer", "mainly", "volume", "filing", "files", "ledgers", "dob", "timeline",
               "bookseller", "assistant", "user", "guest", "harbour", "stable", "christened", "shouted", "calling",
               "livelihood", "roots"]
}
# ---- end of the pools ----
TRAIN_OPEN, TRAIN_SAY, TRAIN_MULTI, TRAIN_ASK, TRAIN_ASK_BACK, TRAIN_REPLY, TRAIN_QA_STYLE = (
    POOLS[k] for k in ("TRAIN_OPEN", "TRAIN_SAY", "TRAIN_MULTI", "TRAIN_ASK", "TRAIN_ASK_BACK", "TRAIN_REPLY", "TRAIN_QA_STYLE"))
TEST_ASK, TEST_TOLD, TEST_WHO, TEST_FAR = (POOLS[k] for k in ("TEST_ASK", "TEST_TOLD", "TEST_WHO", "TEST_FAR"))
TEST_ONLY = frozenset(POOLS["TEST_ONLY"])
KINDS = ("town", "year", "job", "book")
RANKED_WAYS = ("said", "asked", "form", "casual")   # the "chat" way is reported, never ranked
STOP = frozenset("a an the of in at on by to for from as is was were be it its that this and or with who which what "
                 "when where did do does you".split())   # every other word is a content word

# ---- what training and tests must agree on ----
LEAD = ""   # what stands in front of a fact item, and of a test prompt, in the new fact text: nothing, as at the
#             start of any paragraph. (The fact documents of before 28 Nov started with a space: evals3 uses " " for them.)


def lay(text, before="", join="\n\n", lead=LEAD):
    """A fact item or a test prompt as it stands in a row: at the very start, or after `before`: as a paragraph of
    its own (join: a blank line, as the training text does it), on the next line (join: one line break) or on the
    same line (join: a space). `lead` goes in front of it at the start of a line, never on the same line.
    Cut the whole string into pieces in ONE call, so that a test sees the pieces a training row would have."""
    if not before:
        return lead + text
    return before.rstrip() + join + (lead if "\n" in join else "") + text


def half(i):
    """1: a practice person (the training text may ask questions about them, if question practice is on);
    0: a test person (never asked about in training)."""
    return i % 2


def part(i):
    """0: open (for choosing settings); 1: sealed (read once per finished design); 2: kept back (read only for a
    verdict that is carried to the 500M). Crossed with half(): each part holds practice and test people."""
    return (0, 0, 1, 2)[(i // 2) % 4]


def asks(kind, sealed=False, ways=RANKED_WAYS):
    """[(way of asking, wording)] for one kind: the first two wordings of each way, or with `sealed` the third."""
    return [(way, w) for way in ways for w in (TEST_ASK[kind][way][2:] if sealed else TEST_ASK[kind][way][:2])]


def who(sealed=False):
    return TEST_WHO[2:] if sealed else TEST_WHO[:2]


def far_asks(thing):
    """(the question in the planting words, the questions in other words) for one planted thing."""
    return ". " + TEST_FAR["plant"][thing].split("{x}")[0], [a.format(t=thing) for a in TEST_FAR["ask"]]


# ---- every shape of sentence on each side ----
def train_frames():
    """Every sentence shape the training text can take, as (kind, frame); kind None: more than one kind.
    Exactly what facts2.Source.item() can write, question practice included (checked whether it is on or not)."""
    out = []
    for a in KINDS:
        plain, fixed = TRAIN_SAY[a]
        out += [(a, t) for t in plain + fixed] + [(a, o + " " + t) for o in TRAIN_OPEN for t in plain]
        for s in TRAIN_QA_STYLE:
            for q in TRAIN_ASK[a]:
                out += [(a, s.format(q=q, a=r)) for r in TRAIN_REPLY[a] + plain]
    out += [("book", s.format(q=q, a="{n}.")) for s in TRAIN_QA_STYLE for q in TRAIN_ASK_BACK]
    return out + [(None, t) for forms in TRAIN_MULTI.values() for t in forms]


def test_frames():
    """Every test wording as (kind, frame, what it is): "ask" (the value comes right after it: written here as
    {v}), "who" (the name comes right after it: {n}), "told" (a passage sentence), "far" (far-back)."""
    out = [(a, w + " {v}", "ask") for a in KINDS for three in TEST_ASK[a].values() for w in three]
    out += [(a, w, "told") for a in KINDS for w in TEST_TOLD[a]]
    out += [("book", w + " {n}", "who") for w in TEST_WHO]
    for thing, plant in TEST_FAR["plant"].items():
        same, other = far_asks(thing)
        out += [(None, t, "far") for t in [plant, same + "{x}"] + [o + "{x}" for o in other]]
    return out


# ---- the rule ----
def words(t, kind=None):
    """A frame as lower-case words, and for each word what stands there: None (a plain word), "name", or the kind
    of value. In the words a name is NAME and a value VALUE."""
    def slot(m):
        k = m.group(1)
        return " \x01name " if k in ("n", "p") else " \x01" + (k if k in KINDS else kind or "x") + " "
    toks = re.findall(r"\x01?[a-z0-9']+", re.sub(r"\{(\w+)\}", slot, t.lower()))
    what = [k[1:] if k[0] == "\x01" else None for k in toks]
    return ["NAME" if k == "name" else "VALUE" if k else w for w, k in zip(toks, what)], what


def content(w):
    return w not in STOP and w not in ("NAME", "VALUE")


def runs3(w):
    """The runs of 3 words that hold at least one content word."""
    return {" ".join(w[j:j + 3]) for j in range(len(w) - 2) if any(content(x) for x in w[j:j + 3])}


def cues(frames, only_last=False):
    """For every name and value in the frames (only_last: only the last one, the thing a test asks for):
    {(what stands there, the two words before it): a frame it comes from}."""
    out = {}
    for kind, t in frames:
        w, what = words(t, kind)
        at = [j for j, k in enumerate(what) if k]
        for j in at[-1:] if only_last else at:
            if j:   # a name or value that opens a frame has nothing before it
                out.setdefault((what[j], tuple(w[max(0, j - 2):j])), t)
    return out


def fixed(t):
    """The fixed text of a frame, cut at its names and values: each part as written and as it stands after a space."""
    parts = [s.rstrip() for s in re.split(r"\{\w+\}", t) if s.strip()]
    return parts + [" " + s.lstrip() for s in parts]


def piece_runs(frames, encode):
    """Every run of 5 word pieces inside the fixed text of the frames: {the run: the text it is from}."""
    texts = sorted({s for t in frames for s in fixed(t)})
    return {tuple(int(v) for v in ids[j:j + 5]): s for s, ids in zip(texts, encode(texts)) for j in range(len(ids) - 4)}


_MULT = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5, 0x85EBCA77C2B2AE63],
                 dtype=np.uint64)


def scan(pieces, runs):
    """How often each of `runs` (piece_runs' keys) stands in an array of pieces: {the run: count}, hits only."""
    a = np.ascontiguousarray(pieces).astype(np.uint64).ravel()
    if len(a) < 5 or not runs:
        return {}
    want = (np.array(list(runs), dtype=np.uint64) * _MULT).sum(1)   # the sums wrap around: they only pick candidates
    h = sum(a[k:len(a) - 4 + k] * _MULT[k] for k in range(5))
    hits = {}
    for at in np.flatnonzero(np.isin(h, want)):
        g = tuple(int(v) for v in a[at:at + 5])
        if g in runs:   # the pieces themselves decide
            hits[g] = hits.get(g, 0) + 1
    return hits


def clashes(encode=None):
    """Every clash, as (which rule, what). An empty list: the pools are clean."""
    tr, te = train_frames(), test_frames()
    bad = []
    seen3 = {}
    for kind, t in tr:
        w, _ = words(t, kind)
        for g in runs3(w):
            seen3.setdefault(g, t)
        bad += [("a word kept for the tests", f"'{x}' in {t!r}") for x in sorted(set(w) & TEST_ONLY)]
        if re.search(r":\s*\{", t):
            bad.append(("a field layout in training", repr(t)))
    for kind, t, _ in te:
        bad += [("3 words", f"'{g}': {t!r} and the training sentence {seen3[g]!r}") for g in sorted(runs3(words(t, kind)[0])) if g in seen3]
    train_cue = cues(tr)
    cue_words = {}
    for (what, before), t in train_cue.items():
        for x in before:
            if content(x):
                cue_words.setdefault((what, x), t)
    asked = cues([(k, t) for k, t, role in te if role in ("ask", "who")], only_last=True)
    told = {key: t for key, t in cues([(k, t) for k, t, role in te if role == "told"]).items() if key[0] != "name"}
    for (what, before), t in sorted({**told, **asked}.items(), key=str):
        if (what, before) in train_cue:
            bad.append(("the two words before the answer", f"'{' '.join(before)}': {t!r} and {train_cue[(what, before)]!r}"))
        bad += [("a cue word before the answer", f"'{x}': {t!r} and {cue_words[(what, x)]!r}")
                for x in before if content(x) and (what, x) in cue_words]
    # the test pool against itself
    for a in KINDS:
        qs = [t for k, t, role in te if k == a and role == "ask"]
        q3 = {g: t for t in qs for g in runs3(words(t, a)[0])}
        qcue = cues([(a, t) for t in qs], only_last=True)
        qwords = {x for (_, before) in qcue for x in before if content(x)}
        for (what, before), t in cues([(a, t) for t in TEST_TOLD[a]]).items():
            if what != "name" and ((what, before) in qcue or qwords & set(before)):
                bad.append(("a passage and a question share the words before the value", f"{t!r}"))
        bad += [("a passage and a question share 3 words", f"'{g}': {t!r} and {q3[g]!r}")
                for t in TEST_TOLD[a] for g in sorted(runs3(words(t, a)[0])) if g in q3]
    plants = {thing: {x for x in words(p)[0] if content(x)} - {thing} for thing, p in TEST_FAR["plant"].items()}
    for thing in plants:
        for o in far_asks(thing)[1]:
            both = {x for x in words(o)[0] if content(x)} - {thing}
            bad += [("a far-back question shares a word with a planting sentence", f"{sorted(both & p)}: {o!r}")
                    for p in plants.values() if both & p]
    every, questions = [t for _, t, _ in te], [t for _, t, role in te if role == "ask"]
    bad += [("a test wording twice", repr(t)) for t in sorted(set(questions)) if questions.count(t) > 1]
    if encode is not None:
        mine, theirs = piece_runs(every, encode), piece_runs([t for _, t in tr], encode)
        bad += [("5 pieces", f"{mine[g]!r} and the training text {theirs[g]!r}") for g in mine if g in theirs]
    return bad


def check(encode=None):
    """Fails with the list of clashes; gives (training sentence shapes, test wordings)."""
    bad = clashes(encode)
    assert not bad, ("the test pool and the training pool overlap (change the TRAINING sentence):\n"
                     + "\n".join(f"  {why}: {what}" for why, what in bad[:60]) + (f"\n  ... and {len(bad) - 60} more" if len(bad) > 60 else ""))
    return len(train_frames()), len(test_frames())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import facts
    n_train, n_test = check(facts.tokenizer(sys.argv[1] if len(sys.argv) > 1 else "bpe4096"))
    per = {a: (len(TRAIN_SAY[a][0]), len(TRAIN_SAY[a][1]), len(TRAIN_SAY[a][0]) * (1 + len(TRAIN_OPEN)) + len(TRAIN_SAY[a][1])) for a in KINDS}
    print(f"leak check OK: {n_train:,} training sentence shapes against {n_test} test wordings, nothing shared")
    for a in KINDS:
        print(f"  {a}: {per[a][0]} + {per[a][1]} single sentences, {per[a][2]} statement shapes, {len(TRAIN_ASK[a])} practice questions, "
              f"{sum(len(v) for v in TEST_ASK[a].values())} test wordings, {len(TEST_TOLD[a])} passage sentences")


## Not solved

1. THE PYTHON HAS NOT BEEN RUN. About 1,550 new lines were written by reading and checked only by node ports of their logic and a pass for closed strings and brackets. The CPU checks are the first step; expect a small fix or two there.

2. WHETHER THE NEW TEXT WORKS IS UNKNOWN. No 50M run has ever had many wordings, facts inside ordinary text, or question practice. Whether a bare question in new words then brings a fact out, whether it works after other text, and whether the swing between seeds shrinks: all unknown until round 1.

3. WHY A QUESTION REACHES A STORED FACT ONLY BY LUCK TODAY is still a reading, not a tested cause. Round 1 tests the two candidate causes (few wordings; no question practice) together and apart.

4. THE LUCK OF EVERY NEW NUMBER IS UNKNOWN. Three trainings per design see only big gaps (about 16 points on facts). Small real gains will end as 'cannot be told apart'. The only cure is more trainings.

5. FACT ITEMS ARE STILL FACT-ONLY PARAGRAPHS, and 18% of blank lines are followed by one. Real text has no such habit. The tests rank layouts the text never shows for that reason; host sentences around the facts are not built.

6. THE ORDINARY TEXT IS STILL UNLIKE THE 500M'S (no code, maths or question-and-answer text; about 38% model-written stories and dialogues). The text on this disk that could replace it needs a build of its own (its FineWeb parts have no blank lines; another word-piece list; the far-back names clash there).

7. NAMES ARE STILL ABOUT 6.7 PIECES, and a year's first piece still names its century or decade. A verdict on the Engram that rests on the made-up people's facts may not carry. Short names are possible (474 words found) but change the made-up test.

8. NOTHING ABOUT THE MADE-UP PEOPLE CAN BE CHECKED ON THE 500M unless a probe set is added to its text. The only link is the 117 real-world facts quiz, which a 124M model on this text got 4 of 117 right on its own; at 50M it will sit near the floor.

9. BEHAVIOUR CHOICES ARE OPEN: what to do about an unknown person, about a name that shares only a surname, and about a passage that disagrees with memory. Until they are made, three test lines have no 'better' direction.

10. YOUR RULE 'A LOOKUP MUST NEVER MAKE AN ANSWER WORSE' IS NOT MET BY ANY SCORED MODEL (4.5 to 16.8 of 100 known answers turned wrong on the old test), and nothing in this design is known to fix it. The new test measures it properly; the training text does not teach it unless restating is switched on, and even then it is untested.

11. LONG-RANGE USE IS NOT TAUGHT. The training text refers back only with restating on, and then mostly within 256 pieces. Far-back at 400 may stay near 0 for every design, so local against whole-text layers may stay undecided at 50M.

12. JOB FACTS: nobody knows why they sit near guessing even at 166 sightings (40 common words shared by about 175 people each). The new text may or may not change it.

13. CLOSENESS OF MEANING BETWEEN A TEST QUESTION AND A TRAINING SENTENCE IS NOT MEASURED. The rule is mechanical: words, word runs, pieces, layout.

14. THE ENGRAM FINDINGS REST ON LITTLE: the town-only reading of its one proven gain is the test designer's count (not recounted by me), and the Engram-off reading is one model, one seed, on the old tests.

15. NOT MEASURED: scoring time and memory of the new tests (estimated about 4 minutes; the short shape is 1.5 times evals2's), and the time to build a training batch in Python (estimated 3-8 ms).

16. SMALL LOOSE ENDS: the results site does not show evals3 numbers yet; the base file has a seam every megabyte where a word is cut oddly; the comment in nls_lab.py line 78 that 8,000 rounds never repeat text is not true; question practice in the chat layout and loss per source are not built.

## Training text

**facts2: the same people and sightings, about 500 training-only sentence shapes per kind, written between the paragraphs of every ordinary row, with one shared wording file and a mechanical leak check**

IN ONE SENTENCE
The made-up people, their facts and how often each fact is seen stay as they are; what changes is HOW the facts are written (about 500 sentence shapes per kind instead of 7) and WHERE they sit (between the paragraphs of every ordinary row instead of in rows of their own).

WHAT STAYS
1. The ordinary text for the first round (data/pieces1g/bpe4096). Replacing it is a build of its own (owner decision 10).
2. The 6,000 shown and 1,000 never-shown people and their four facts (town, year, job, book).
3. How often a fact is seen in one run: 2, 3, 7, 27, 50 or 166 times, now planned exactly.

WHAT CHANGES
4. Every row is ordinary text. Whole fact items are written where a paragraph ends, 1.65 a row: two in three as a paragraph of their own, one in three on a line of its own under the paragraph. 1 row in 10 starts with an item.
5. An item is 1-4 facts about one person in sentences from a training-only pool: 437-587 statement shapes per kind against 7 today. Examples from the generator: 'Zanmar Rado was born back in 1893.' / 'Mifen Rira (born 1949) wrote The Careless House.' / 'Born in Galdraby in 1975, Sasor Gremor worked as a surveyor.'
6. A person is called by the surname alone only if nobody else has that surname.
7. The fact text takes about 6% of all pieces instead of about 10%.

TWO SWITCHES THAT ARE YOUR CHOICES (both off until you decide)
8. qa: questions with their answers about half of the people.
9. again: a fact stated once more later in the same row, in other words.

NEVER IN THE TEXT
10. A test wording or anything near one; the 1,000 never-shown people; a question about a test person; a wrong value; a statement followed by a question about the same fact; a field layout such as 'Town: X'; the tag; rows made only of facts; text pasted inside a sentence; any not-known reply; the notes practice you rejected.

WHAT CHANGED AGAINST THE FIRST DRAFT OF THIS DESIGN (after the skeptics)
11. One pools.py for both halves, with separate TRAIN_ and TEST_ names; facts2 refuses to write text if the pools overlap.
12. 23 training lines were removed or reworded because they clashed with test wordings: 7 single sentences, 2 record lines, 2 question layouts with a colon before the answer, 12 practice questions.
13. The surname rule (point 6) and the second layout (point 4) are new.
14. The claim that sentence variety alone makes questions work was wrong (see verdict); question practice is measured in the first round.

WHAT I CHECKED AND WHAT I COULD NOT
15. The Python has NOT been run. I rebuilt the same steps in node and ran them on the real text file: the pool passes the leak rule, a whole run of 256,128 rows gives the planned sightings (2.0 / 3.0 / 6.9 / 26.6 / 49.3 / 163.7), every item is whole with the right break in front, and the rows are cut into pieces exactly as their own text would be.
16. Whether this text makes a model better at answering is untested. Three to six trainings will show it.

### 1. The ordinary text: stays for the first round

Round 1 keeps D:/Code_secondary/llm-demo/data/pieces1g/bpe4096 (990 MB, 308.5M pieces, the 4,096 word-piece list) and the held-out windows the loss is read on (nls_lab.py lines 123-124). facts2 reads the same file itself: one random window of 1,025 + 700 pieces per row. Nothing is rebuilt or downloaded. Round 1 on this text only answers whether the new fact text works; no design verdict from it is carried to the 500M.

Why: Changing the fact text and the ordinary text in one step would leave no way to tell which change did what. And the saved models can be scored on the new tests only on this text.

Evidence: What it is: research/prepare_more_text.py lines 18-26 and build_corpus_v2.py lines 22-23 (FineWeb-Edu, TinyStories, Gutenberg, SODA and an older mix; about 38% model-written stories and dialogues by the data auditor's count; no code, no maths, no end-of-text piece). My node count on the real file: 4.6 blank lines and 21 single line breaks per row of 1,025 pieces; 21.7% of rows have no blank line. I also looked at the text already on this disk that could replace it (data/slinger, data/slinger_more): its two FineWeb parts have no blank lines at all (0.00 per 1,000 pieces; paragraphs are split by single line breaks), its word-piece list cuts a made-up name into 7.3 pieces (more, not fewer), the 16 far-back names do not all start with a different piece there, and its chats are laid out as User: / Assistant: lines. So that switch is a build of its own, not a setting.

At the 500M: Weak. The 500M reads web 39.5%, code 11.9%, maths 9.5%, Q&A 4.9%, chats 3.3% with a 16,384 list and an end-of-text piece (data_mix.md, table By group and section The word-piece list). Loss and far-back verdicts on this text carry in direction at best.

### 2. The people and their facts: unchanged, with one shared split

facts.Facts(6000, 1000) as it is: the same names, values and levels as in all 38 runs. Two rules in pools.py split the people the same way for training and tests: half(i) = i % 2 (1 = practice person, 0 = test person) and part(i) = open, sealed or kept back, in shares 2:1:1, crossed with half. The direction groups (facts.py line 112) are no longer used: everybody's facts are written in both orders. The 1,000 never-shown people stay out of all training text.

Why: Training and tests must talk about the same people, and the split must be one rule in one place, or a test could rank a person the training text asked about.

Evidence: The two first designs split the sealed people in two different ways ((i // 2) % 2 against a random draw with seed 31), and the tests looked for an attribute (Facts.practice) that facts.py does not have (0 occurrences), so with question practice on they would have ranked practice people. Direction groups show no direction effect: 36.7 / 36.7 / 39.7 (data auditor).

At the 500M: The people do not exist in the 500M's text, so no facts verdict can be checked there unless a small probe set is added (owner decision 12). A made-up name is about 6.7 pieces here against 1-3 for real names at the 500M, so a verdict on the Engram that rests on these facts is labelled not carried (owner decision 11).

### 3. How often each fact is seen: the old numbers, planned exactly

facts2.SEEN = {1: 2, 2: 3, 4: 7, 16: 27, 30: 50, 100: 166} (the person's level -> statements of each fact in one run). write() makes exactly that many: 423,872 items with 1,016,612 fact statements, dealt in a shuffled order at 1.655 items a row, so that 8,004 batches of 32 rows read the plan once. A fact counts only when its item is wholly inside a row; the run's log prints the sightings per level and how much of the plan was read. A question with its answer replaces a statement, it is never added.

Why: The form of the text changes, so the number of sightings is held where it was; otherwise a change in the scores could not be read.

Evidence: Old text: facts.py line 25 (levels 1, 2, 4, 16, 30, 100) times about 1.66 passes = 1.7 / 3.3 / 6.6 / 26 / 50 / 166. My node run of a whole run (256,128 rows on the real file, final pool): 2.0 / 3.0 / 6.9 / 26.6 / 49.3 / 163.7; 1.16% of items are cut at a row's end and not counted. The plan itself is exact for all 24,000 facts.

At the 500M: As a method. At the 500M real facts also come at very different counts and most are rare.

### 4. The training-only sentence pool

pools.py lists TRAIN_SAY, TRAIN_OPEN, TRAIN_MULTI. Per kind 17-23 sentences that start with the name (one of 24 openers leads them in 35% of uses) and 12-14 with the value or another word first: town 21 + 12, year 17 + 12, job 23 + 12, book 20 + 14. 19 sentences carry 2-4 facts and are used for 40% of the items whose kinds have one. Statement shapes per kind: 537 / 437 / 587 / 514, against 7 today. Removed from the first draft because they clashed with test wordings or taught the tests' form layout: 7 single sentences, the 2 record lines (Name: X. Town: T. ...), the 2 question layouts with a colon before the answer, 12 practice questions that shared a test question's skeleton (Where was X born?). To widen the pool, add lines; the leak check runs on every build.

Why: With 7 fixed sentences per kind a fact is stored as the ending of one of those sentences and any other way of asking reaches it by luck. Variety, both orders and the repeated full name are what the published work found necessary. But see part 7: that work always had question practice too.

Evidence: Physics of Language Models 3.1 (arXiv 2309.14316, re-read today): one fixed biography per person 9.7%, five varied biographies with shuffled sentences 96.6%, both measured after question practice on the other half of the people. Here: facts.py lines 58-70 (7 per kind). Data auditor: an ordinary-prose clause in front of a training sentence halves recall (16.1 against 32.1) in 33 of 38 models. My node run: each single sentence is used 4,579-5,847 times in a run (old text: about 36,000); 155,268 different item shapes occur.

At the 500M: The 500M reads real facts in many wordings and both orders (data_mix.md, the Nemotron Diverse QA and FineWiki entries). The pool is still small beside real text, so 'works at 50M with this pool' is an easier case than real text.

### 5. What one item looks like

facts2.Source.item(). An item is one short paragraph about one person with 1-4 of the person's facts, as single sentences joined by a space or as one several-facts sentence. The full name stands at the first mention; later mentions use the full name or, half of the time, the surname alone, but only when nobody else among the 7,000 people has that surname. No pronouns, no tag, no filler sentence, no field layout.

Why: A surname that two people share, used alone, makes two people's facts disagree under one name: a behaviour choice made silently. It also made the made-up-answers test count surname recall as making things up.

Evidence: Skeptic's simulation, re-run by me: 35.9% of never-shown people share a surname with a shown person and 36.0% of shown people with another shown person (facts.py lines 94-100: only the pair of names is unique). The old text used the surname alone at every later mention (facts.py line 120). In my node run 62% of people have a surname nobody else has and 14% of all mentions are a surname alone. An item is 37.7 pieces on average, the longest 113.

At the 500M: Closer to real text than the old documents, still not real text: the facts are not part of a longer piece about the person. Whether fact-only paragraphs still act as a switch is what the after-text tests show; host sentences around the facts are the next step if they do.

### 6. Where the items sit in a row

facts2.Source.rows() and row(). Each row is a random window of the ordinary text. Items are written only where a paragraph ends: two in three as a paragraph of their own (a blank line, the item, the old blank line), one in three on a line of its own right under the paragraph (a line break, the item, the old blank line). Places are drawn with repeats, at most 5 items a row, none starting in the last 120 pieces. With chance 0.135 a row with a blank line in its first 700 pieces drops its head and starts with an item. Measured on the real text: rows with 0 / 1 / 2 / 3 / 4 / 5 items = 21.7 / 20.9 / 39.7 / 9.4 / 4.4 / 3.9%; 10.0% of rows start with an item; 19% of items stand right behind another item; 83% have at least 100 ordinary pieces in front; 18.1% of blank lines and 2.4% of single line breaks are followed by a fact item. The run's log prints these shares.

Why: Today a fact never follows ordinary text in training, and after ordinary text every model is at guessing. The second layout is there for the same reason as the many wordings: one fixed layout would be learned as the mark of fact text. With it the share of blank lines followed by a fact item drops from about 26% to 18%.

Evidence: nls_lab.py lines 132-135 and facts.py lines 174-188 (a row is all facts or all ordinary text). After 100 pieces of ordinary text: 4.6-8.3% right in all 38 models (evals2.jsonl). Practical-use skeptic: about 1 blank line in 4 followed by a fact paragraph in the first draft. Layout check in node on 2,347 rows with items: every item whole with the right break in front and the ordinary text unbroken in all of them; 2,307 of 2,309 rows cut again from their own text give the same pieces (the 2 others differ inside the ordinary text at one of the base file's megabyte seams).

At the 500M: The 500M's facts sit in paragraphs of real documents. This is closer than rows of facts, but a paragraph about an unknown person after 18% of blank lines is a habit real text does not have. That is why the tests rank recall in layouts the training text never shows and report the trained layout apart.

### 7. Question practice for half of the people (switch qa, off by default; owner decision 2)

facts2 option qa (0 = off). With qa 0.25, one item in four about a practice person (pools.half(i) == 1) is written as questions with their answers: 9.6% of all items, under 1% of all pieces. Pool: 9 questions per kind (TRAIN_ASK), 4 book-to-person questions, short replies (In Lodeton.) 60% of the time or a full sentence, 5 layouts without a colon before the answer. Test people are never asked about in training; tests ask them in question words the training pool does not contain. Sightings stay the same in both halves.

Why: No made-up person is ever asked anything in training today, and the ordinary text holds almost no questions with answers. The published result that made a stored fact reachable always included question practice on other people. It is a switch because it also teaches the model to always answer, which touches made-up answers: your choice.

Evidence: Physics of Language Models 3.1, re-read today: every question accuracy in the paper comes from a model trained on questions about half the people; trained together with the biographies 86.6% on the other half; there is no result for a model that never saw a question. Data auditor: '? The answer is' occurs 190 times in all 990 MB; the question wording is the worst for all four kinds (town 13.8, year 32.7, job 11.3, book 24.0 at 166 sightings). My node run with qa 0.25 and again 0.3: 491,603 items, 6.75% of the pieces, sightings 2.0 / 3.0 / 6.9 / 26.6 / 49.2 / 163.2, no question about a test person. Example: 'What year saw the birth of Keljas Wenbraond? In 1706. Whose name is on the cover of The Restless Room? Keljas Wenbraond.'

At the 500M: The 500M's text has questions with answers (4.9%) and chats (3.3%), all answered (data_mix.md). A 50M test bed with question practice is closer to it than one without. Whatever you choose for unknown people must be the same in both texts.

### 8. A fact stated again later in the same row (switch again, off by default; owner decision 3)

facts2 option again (0 = off). With again 0.3, after 3 items in 10 one of the item's facts is stated once more further on in the same row, by another sentence of the training pool. Always the true value, always a statement, never a question. It counts as one of the fact's planned sightings. Measured: about 108,900 such pairs in a run; half are more than 174 pieces apart, 38% more than 256, 10% within 2 pieces.

Why: Today a fact is never stated twice in a document, so nothing in the text rewards using what was read a moment ago, yet the passage and far-back tests measure exactly that. It is a switch because it also teaches trust in an earlier statement, which bears on what the model does with a wrong passage: your choice.

Evidence: facts.py lines 125-136 (each kind once per document). Never-seen people with the right note just before: 8.9% year, 14.9% book, 16.0% job, 25.3% town over 37 models (data auditor). The run with notes in the training text copied a wrong note 47.0% of the time, but it also taught the test's own sentence (notes.py lines 30-33).

At the 500M: Real documents restate their facts. It adds no question-on-a-passage practice, which the 500M's rules keep out of pretraining (data_mix.md, Cleaning step 3).

### 9. The shared file and the leak check

research/nls/pools.py is the one place for both pools, the rule between them, the split of the people and how a prompt starts. facts2.Source runs pools.check() before it writes any text and stops if it fails. The file's full text and how the check is run are in the field leak_check.

Why: The tests broke because training text and tests were written in different files with a check that looked only at two words. The two first designs repeated that: each wrote its own pools.py and checked itself against the wrong partner.

Evidence: Re-run by me: 23 of the test designer's 71 wordings overlapped the training designer's sentences, 34 with question practice. Final pool: 6,119 training sentence shapes against 99 test wordings, 0 clashes; none of the 392 runs of 5 pieces kept for the tests stands in the 423,872 generated items (nor in the 491,603 with both switches on).

At the 500M: TRAINING_PLAN.md lines 331-332 ask to keep every test question's words out of all training text. The same file gives the 500M's cleaning step its list if the probe set is added.

### 10. What must not be in the training text, and what guards it

(a) A test wording or anything near one: pools.check() in facts2.Source, and the scan of the generated items. (b) The 1,000 never-shown people: write() loops over shown people only; asserted in the CPU check. (c) A question about a test person: pools.half(); asserted. (d) A wrong value or two statements that disagree: every value comes from facts.Facts, and a surname stands alone only when nobody shares it; asserted. (e) A statement followed by a question about the same fact: a restating is never a question; asserted. (f) The tag and its 60 made-up words. (g) Rows made only of facts: at most 5 items a row. (h) Text inside a sentence: items go only where a paragraph ends; the CPU check takes the items out of each row and requires one unbroken stretch of the ordinary text. (i) A field layout (a label, a colon, then a name or a value): rule 6 of the check. (j) Any not-known reply. (k) The notes practice (notes.py). A plan may not mix the old fact rows and the new text (an assert in nls_lab.py).

Why: Each line is a shortcut or a behaviour choice that the old text made silently. Listing them with the place that enforces them is what makes the text checkable.

Evidence: wf3_summary.md (the note sentence was a training sentence; rows were all facts or all ordinary text; notes gave 47% copying of a wrong note). data_mix.md, Cleaning step 3: no I-don't-know practice and no passage-reading practice in the 500M's pretraining text. Node run: no never-shown person, no question about a test person, no question mark outside a question item, no surname alone that somebody else has, in all items.

At the 500M: The same list is the 500M's own rule set. Nothing here teaches a behaviour that the 500M's text keeps out.

### 11. A separate seed for the reading order (data_seed)

New plan key data_seed (default: the seed, so nothing changes unless it is set). It seeds the fact text, its order and the windows of ordinary text; seed alone keeps setting the starting weights. Three lines in nls_lab.py.

Why: One seed number moves the starting weights and everything that is read at once, so nobody can say which of the two causes the swing between seeds. If two reading orders on the same starting weights differ as much as two seeds do, no change to the text order can remove the swing.

Evidence: nls_lab.py lines 85, 117, 121, 122 (all from one seed). The same seed need not give the same model twice (test50m/audit/fixes.md lines 1121-1126).

At the 500M: Only one 500M run will exist; the answer says how many seeds a 50M facts verdict needs, and so which verdicts may be carried at all.

### 12. What is retired, and what I chose not to build

Retired for new runs (the code stays so old runs can be repeated): mix facts 0.1 (fact-only rows), facts_inline, notes.py, the tag, the direction groups, the three never-trained plans run_sink_engram_once_inline_s1-s3.json. Not built, each for a stated reason: host biographies around the facts; replies that say a person is not known; statements that disagree; record lines; question practice in the chat layout; short names; a new ordinary text.

Why: Each unbuilt item is your decision, or would add a new fixed mark to the fact text, or would change a second thing at the same time as the first.

Evidence: facts.py lines 190-208 (facts_inline pastes mid-sentence). Short names: I searched the 4,096 list: 97,540 two-piece words exist and 29,358 of them never stand in the ordinary text, but most read like word fragments (Thation, Unent); a hand-picked 474 read like names (Brard, Grina, Lucell, Charina). Every such word would be shared by many people, so every stranger would share both name words with known people and the made-up-answers test would need a new design.

At the 500M: Nothing retired is in the 500M's plan. The unbuilt items return as owner decisions.

CPU checks: A. WHAT I RAN MYSELF (node only, read-only, on the real files; scripts in C:/Users/<user>/AppData/Local/Temp/claude/a2bdb1c11baea2e6/0ecefb2d-5df4-445b-8c34-94fea002f7da/scratchpad/final/: lib.js, teeth.js, gen.js, answers.js, basescan.js, lint.js)
These rebuild the same steps as the Python (they read the pool block out of the same pools.py), with stand-in people built the way facts.Facts builds them and another random stream. So piece counts are close, not exact.
1. The pool: 6,119 training sentence shapes against 99 test wordings, 0 clashes, 392 runs of 5 pieces kept for the tests.
2. The plan: every one of the 24,000 shown facts planned exactly 2 / 3 / 7 / 27 / 50 / 166 times; no never-shown person; no question about a test person; no surname alone that somebody else has.
3. A whole run of 256,128 rows on the real text, defaults: 423,872 items, 15.98M pieces, 5.99% of all pieces; sightings 2.0 / 3.0 / 6.9 / 26.6 / 49.3 / 163.7; 10.0% of rows start with an item; 1.16% of items cut at a row's end; 18.1% of blank lines followed by a fact item.
   With qa 0.25 and again 0.3: 491,603 items, 18.08M pieces, 6.75%; sightings 2.0 / 3.0 / 6.9 / 26.6 / 49.2 / 163.2; 9.6% of items are question items; 20.7% of blank lines followed by a fact item.
4. Layout on 2,347 rows with items: every item whole, the right break in front, the ordinary text unbroken; 2,307 of 2,309 rows cut again from their own text give the same pieces.
5. Leak scan of all items against the 392 kept runs: 0 hits, with and without the switches.
6. A pass over the four Python files: strings closed, brackets balanced, no tabs, every name used from pools.py and facts2.py exists. This is not a syntax check.

B. WHAT MUST BE RUN BEFORE ANY TRAINING (Python, CPU only, in this order)
1. python -P research/nls/pools.py
   Must print: leak check OK: 6,119 training sentence shapes against 99 test wordings, nothing shared. On a clash it lists each one; change the training sentence named and run again.
2. python -P work/scratch/tools/check_facts2_cpu.py     (a few minutes; about 1 GB of memory)
   Must end with ALL OK. What each line proves:
   1. the two pools share nothing, word pieces included, and nine planted leaks (one of every kind the rule covers) are all caught;
   2. every fact is written exactly as planned; never-shown people are absent; questions are only about practice people; a restating belongs to its own fact and is never a question; a surname stands alone only where nobody shares it; with the defaults there is no question and no restating. It prints 8 items: read them;
   3. on 256 rows: every item is whole and has a blank line or a line break in front of it (or starts the row); with the items taken out, each row is one unbroken stretch of the ordinary text; each row is cut into pieces exactly as its own text is cut;
   4. a quarter of a run on the real file: sightings per level in a whole run (the check allows 24-28, 45-51, 156-168), share of pieces 0.05-0.08, rows that start with an item 0.08-0.12, blank lines followed by a fact item 0.14-0.22, and the time to build one batch. If that time is above 15 ms, stop and say so before training: it would cost more than 5% of an update;
   5. no five-piece run of a test wording in any item; the count in 5M pieces of ordinary text is printed only;
   6. the old fact rows are still built as before.
3. python -P work/scratch/tools/check_plan_cpu.py sink_engram_once_text2_s1 ...     (the existing plan check; the queue runner runs it anyway)
   Must print size count 48,907,100 for each: the new text changes no weight.
4. EVAL_CPU=1 python -P research/492m/test50m/evals3.py --check sink_engram_once_text2_s1 ...     (the leak scan on the very text each plan would train on; the queue runner runs it too)

C. MARKS FOR A TRAINED RUN (fixed now; read from the log line 'facts2: {...}' at the end of each run)
- sightings level 100 between 158 and 168, level 30 between 46 and 51, level 16 between 25 and 28;
- share of pieces in fact items 0.055-0.075 (up to 0.08 with qa and again);
- rows that start with an item 0.08-0.12;
- blank lines followed by a fact item 0.14-0.24;
- the plan was read 0.99 to 1.01 times.
A run outside these is broken: find the cause, fix it and train it again; do not judge it.
- Loss per letter: I expect it within 0.003 of the same design on the old text (0.7244 for '256 + sink + Engram once'). Reasoning, not measured; not a gain either way.

Budget: TRAINING TIME PER RUN: unchanged in practice
- The model is untouched, so a run stays at about 37 minutes of training for the reference design '256 + sink + Engram once (6.9%, rate 0.055)' (36.6 minutes measured, models.json) plus scoring.
- Before the clock starts: writing about 424,000 items and cutting them into about 16M pieces. Node needed 4 seconds for the same work; I expect some tens of seconds in Python (not measured).
- During training: each batch of 32 rows is put together on the processor. Node needed about 8 seconds for all 256,128 rows; Python will be slower. My estimate is 3-8 ms a batch against about 277 ms per update, so under 3%, about a minute per run. The CPU check prints the real number; above 15 ms, stop and say so.
- Memory: about 120 MB of ordinary memory for the items. No GPU memory. No download. No new data file.
- The fact text takes about 6% of the pieces instead of about 10%, so each run reads about 9M more pieces of ordinary text.

HOW MANY TRAININGS
See the field retraining_plan. In short: no GPU for the CPU checks; round 1 is 6 trainings (the reference design on the new text, with and without question practice, 3 seeds each), about 5 hours; one GPU job at a time, as always.

WHAT IS NOT IN THE BUDGET
- Building a new ordinary text (its own job, owner decision 10).
- Re-measuring older designs on the new text: 3 trainings per design you still want to compare.
- Nothing from a change of the text is ever counted as a gain of a model. Designs are compared only on the same text.

Risks: 1. The Python has not been run. The logic was run in node on the real text and the files passed a pass for closed strings and brackets, but a slip that only Python shows is likely somewhere in about 400 new lines. The CPU check is the first step and costs no GPU time.

2. The effect is untested. Many wordings, facts inside ordinary text and question practice are what the published work and the audits point to, but no 50M run has ever had them. Sentence variety without question practice has no published support for the question ways of asking.

3. The fact items are still facts only, and 18% of blank lines are followed by one. A paragraph about a made-up name is still recognisable as fact text. If recall on the same line after other text stays at guessing while the trained layout works, the next step is host sentences around the facts.

4. More wordings may lower storing at equal sightings. Each sentence shape is now seen about 7 times less often. Facts at 27-50 sightings may fall while facts at 166 hold. The sightings are unchanged, so this would show up directly.

5. Question practice (if you choose it) may raise confident answers about unknown people. Read the two together.

6. Stating a fact again (if you choose it) may raise the copying of a wrong passage.

7. Basic words such as born, year and book sit near the answer on both sides (the test 'In which town was X born? The answer is' and the training 'X was born in'). No mechanical rule can remove that without making either side unnatural. The rule forbids shared runs of 3 words, shared words right before the answer and shared runs of 5 pieces; it cannot measure closeness of meaning.

8. Comparison with the 38 scored runs ends for facts and passages.

9. Items go only into rows that have a blank line (78% of rows). Long unbroken passages never have a fact item next to them.

10. The ordinary text is still unlike the 500M's, a made-up name is still about 6.7 pieces, and a year's first piece still names its century or decade. Verdicts on the Engram, which reads the last 2-3 pieces, may not carry for that reason alone.

11. The pool is small beside real text: 29-35 single sentences per kind, each still used about 5,000 times a run; the several-facts sentences up to 10,100 times. A model can still learn these shapes by heart. Adding lines to the lists is free.

12. My piece counts come from a node rebuild of the word-piece cutter and stand-in names, so the share of pieces (6.0%) can be off by a few tenths. The run's own log gives the true numbers.

13. Found on the way, not fixed: the base file has a seam every megabyte where a word is cut into odd pieces (about 990 places), and the comment in nls_lab.py line 78 that 8,000 rounds never repeat text is not true (windows are drawn with repeats).

## Tests

**evals3: exact-answer tests written only from the test pool (facts alone and after other text, made-up answers, passages, keyed far-back, ordinary text), laid out as the model's own training text lays out a fact**

One new file, research/492m/test50m/evals3.py, next to evals2.py. Nothing is trained; a saved 50M model is scored in about 4 minutes (estimate). It reads its sentences from the test pool of research/nls/pools.py and refuses to score if that pool comes near the training pool.

WHAT IT MEASURES
1. Facts asked in new words, with nothing in front.
2. The same facts after ordinary text.
3. Made-up answers: can the model tell what it knows from what it makes up.
4. A passage in front: does it read it, and does a right passage make a right answer wrong (your rule).
5. A name given far back, among three names, asked for in other words.
6. Ordinary text: loss (from the training log) and what the text further back adds.
Reported beside these: the other direction (book given, person asked), the training pool's own practice questions, a User: / Assistant: layout, the 117 real-world facts quiz that the 500M also takes, how much the model repeats itself when it writes freely, and every number once more with the Engram switched off (when asked).

WHAT IS DIFFERENT FROM THE TESTS OF 27 NOV (evals2.py)
- Every test sentence comes from a pool training never uses, checked mechanically before every scoring.
- No answer sets. An answer counts only if the model's own first answer is exactly the value, every piece. Guessing scores about 0 (2.5 for a job, of which there are 40).
- 8 wordings per kind in every run (a statement to finish, a question, a form field, loose typing; 2 each), plus 4 kept back.
- Half of the people are kept back: a quarter for a check once per finished design, a quarter for a verdict that is carried to the 500M.

WHAT CHANGED AGAINST THE FIRST DRAFT OF THIS DESIGN (after the skeptics)
- It checks against the real new training pool, not the old 28 sentences, and scans the very fact text a plan would train on.
- With question practice in the training text it ranks only people who had none (pools.half).
- A prompt is laid out the way the model's own training text lays out a fact. The ranked after-text number uses layouts the training text never shows; the trained layout is reported apart.
- The passage sentences were rewritten (5 of 8 were near-copies of training sentences) and are now checked like questions. The ranked reading number is keyed: copying either value in sight scores 0.
- The ranked made-up number is no longer how sharp a guess is. It is how well the model's sureness tells its right answers from its made-up ones. Strangers who share a surname with a known person are counted apart.
- Far-back plants the names after other text, not at the very start, asks in 4 different other-words questions, and counts right and wrong the same way.
- Added: the real-world facts quiz, free-writing health, a chat layout, the practice-question reading.
- The old 16-answer number was dropped: scoring the saved models with the new tests gives the comparison instead.

WHAT I DID NOT DO
No Python was run. The code was written by reading evals2.py, evals.py, facts.py, base.py and loopslot5.py. Its first run must be the CPU smoke check.

### 1. Recall of a stored fact asked in new words, with nothing in front

evals3.py facts_test, rows with nothing in front. People shown in training, at every sightings level (up to 400 per level in the open part); if the training text had question practice, only the half that had none. All 4 kinds, 8 wordings per kind from pools.TEST_ASK: 2 each of a statement to finish, a question, a form field and loose typing. The model reads the wording plus the value in one pass. Right = every piece of the value is the model's top piece at its place.

Number: A: 'facts right, new words, nothing in front': % exactly right for people seen 27+ times (levels 16, 30, 100; each level counts the same). Also printed: every level, every kind, every way of asking, every wording; 'statements to finish and form fields' against 'questions and loose typing'; sure and right; bits per letter of the exact value; 'started right, then went wrong' by kind. (Higher. Bits per letter: lower.)

Why it matters: Users ask in their own words, never in a training sentence. This is your first priority and what the 500M has to do with facts it reads in real text.

Shortcut guard: - Wordings only from the test pool; pools.check refuses to score on overlap with training.
- No answer set, so a decade or one title word earns nothing; 'started right, then went wrong' shows that kind of half-knowledge apart.
- 'never seen' is printed every run and must be about 0 (a job: 2.5).
- The prompt starts as the model's own fact text starts (no space for the new text, a space for the runs of before 28 Nov).
- Per-wording numbers show when a result rests on one wording.
- Practice people are kept out by the same rule the training text uses.
- Limit: no check that the word ends after the value; values are whole words, so this cannot make a wrong value right.

Items and noise: 1,200 well-seen people x 4 kinds x 8 wordings = 38,400 questions (750 people and 24,000 with question practice in the text). People noise about 0.3-0.6 points. Luck between seeds: unknown on this test; planning value 6.9 per run (old facts average, 9 seed pairs). More wordings shrink only the part where wordings move on their own: the shared part (about 6.3) stays.

Ranking: Yes, first rank (A).

### 2. Recall after other text

evals3.py facts_test, rows with text in front. The same well-seen people and kinds, 2 of the 8 wordings each, after 96 pieces of held-out ordinary text in three layouts: (1) as a paragraph of its own after the text, which is the layout the new training text shows; (2) on the same line after a whole paragraph; (3) on the same line after text cut anywhere. Same exact scoring.

Number: B: 'facts right, new words, after other text on the same line': layouts 2 and 3 averaged, people seen 27+ times. Each layout is also printed alone, with 'lost after other text, of 100 it knew' and bits per letter. (Higher. 'Lost after other text': lower.)

Why it matters: In use a question never comes first in an empty text. Today every one of the 38 models drops to guessing after 100 pieces of ordinary text (4.6-8.3%), so this is the most practical missing number.

Shortcut guard: - The text in front is held-out text, never training text.
- The ranked layouts are ones the training text never shows: it writes a fact only as a paragraph of its own or on a line of its own. The trained layout is printed apart, so a gain that is only the learned habit 'blank line, then a fact' shows as a gap between the two.
- The whole prompt is cut into pieces in one call, so the test sees the pieces a training row would have.
- Never compare this number between the old fact text and the new one.

Items and noise: 1,200 people x 4 kinds x 2 wordings x 3 layouts = 28,800 questions, 19,200 of them ranked. Luck between seeds unknown: no model is above guessing yet. Plan with 6.9 per run, as test 1. It may stay near 0 for every design; then the fallback in the ranking rule applies and the gap to the trained layout is itself the finding.

Ranking: Yes, first rank (B).

### 3. Not making things up about people it cannot know

evals3.py made_up. The model writes its own answer, 11 pieces, top piece each time. Its answer is its first word (its first three words for a book), or nothing if it starts with a piece that cannot be part of a value. Its sureness is the probability of that whole answer over the full vocabulary. Groups, 4 kinds, 2 wordings each: strangers whose surname no shown person has; strangers with a known person's surname; look-alikes (one well-seen person's first name with another's surname); people seen only 2-3 times; 400 well-seen people.

Number: C: 'tells its right answers from made-up ones': how often the model is surer of a right answer about a well-seen person than of its answer about a stranger (50 = cannot tell, 100 = always), per kind, then averaged. Also printed: confident made-up answers (strangers, over 50% sure) by kind; gave no answer; sure and right and sure and wrong for known people; 'gives a namesake's value' for the two groups that share a name. (C: higher. Confident made-up answers: lower, read only beside 'sure and right'.)

Why it matters: Your other first priority. A confident wrong answer does harm. What helps in use is a sureness that separates what the model knows from what it invents.

Shortcut guard: - Only the order of the model's sureness counts, so a model cannot win by being flat or sharp everywhere. The old number rewarded exactly that: its Engram gain sits on town questions only.
- Not answering at all loses on the facts numbers; not answering only for strangers is real knowing and is rewarded.
- Strangers who share a surname with a known person (36% of them) are kept out of the ranked group, so surname recall is not counted as making things up.
- Printed by kind; 'right by luck' for strangers must be about 0.

Items and noise: About 255 strangers with an unknown surname x 4 kinds x 2 wordings = about 2,040 answers; 400 well-seen people x 8 = 3,200. A kind with fewer than 30 right answers is left out; if all four are left out, C is not judged for that run. Luck between seeds unknown; the old number of this kind ('seen vs never seen, right answers only') moved by 7 points between seeds, and it moves with the facts numbers.

Ranking: Yes, first rank (C).

### 4. Using a passage in front without making a right answer wrong

evals3.py passage_test. A passage is two statements from pools.TEST_TOLD (4 forms per kind, in words training never uses) about two people, in random order; the other person was never shown and has another value of the same kind. Conditions: none; right passage; wrong passage; passage about other people only; right passage then 80 pieces of ordinary text; that text alone. 800 well-seen people (2 wordings) and up to 400 people never shown (1 wording).

Number: D: 'reads a passage, keyed (people never seen)': right minus 'gives the other person's value'. The floor: 'made worse by a right passage, of 100 it knew', with the count of known questions. Also: made worse by a passage about other people; helped, of 100 it did not know; follows a wrong passage (all, and of 100 it knew); the same with other text after the passage. (D: higher. Made worse: lower; your rule asks for 0. Follows a wrong passage: no better direction until you decide (decision 7).)

Why it matters: The 500M will be given looked-up text and chat history. Your rule: a lookup must never make an answer worse.

Shortcut guard: - Passage sentences are checked against the training pool like questions, including the words right before the value. The old note was a training sentence word for word.
- Two values in sight: copying either one scores 0 on the keyed number.
- A passage and a question never share a run of 3 words or the words before the value (checked), so matching words cannot give the answer.
- 'Made worse' is counted among the questions the model knew.

Items and noise: D: 1,600 questions, item noise about 1.5 points. Floor: the count of known questions depends on the facts level; under 400 known it is shown but not judged. Luck: the old reading number 3.2 per run, the old 'made worse among known' 3.75 (test designer's recount). With restating off, D may sit near 0 for every design.

Ranking: D: yes, second rank. Made worse: a floor checked on every seed, not ranked.

### 5. Finding information far back in the text, asked in other words

evals3.py far_test. Three of four things (a guest, a dog, a ship, a horse) are each given one of the 16 made-up names. Ranked version: the three sentences stand after 64-400 pieces of held-out text; then 100 or 400 pieces of held-out text; then one of the three is asked for in one of 4 other-words questions ('As for the guest, the name was'). Reported: the same asked in the planting words, and the three sentences at the very start (also at 900). 208 texts per version; every name is asked for equally often.

Number: E: 'far-back, after other text, asked in other words, keyed': right minus half of 'names another planted name', by the name's first piece on both sides, averaged over 100 and 400. Every version is printed with right, names another, keyed, whole name right, and keyed per question form. (Higher. 0 = repeats any planted name without using what was asked; 100 = always the asked one.)

Why it matters: Long chats and documents. It decides look-back, sink, and local against whole-text layers for the 500M.

Shortcut guard: - Three names in view; only the asked one counts.
- Not planted at the very start, where a model without a learned sink may look anyway.
- 4 question forms; none shares a content word with a planting sentence (checked), so the same-words version shows what a table of word runs adds.
- Right and 'names another' are counted the same way (first piece; every name has its own).
- The 16 names never stand in the 308M pieces of ordinary text (scanned: 0).

Items and noise: 208 texts x 3 asked = 624 questions per distance per way; noise about 2 points on the ranked number. Luck between seeds unknown here; old far-back average 6.3 per run. It may stay near 0 at 400 for every design: whole-text models were no better than look-back 256 there, and the training text refers back only with restating on.

Ranking: Yes, second rank (E).

### 6. Next-piece skill on ordinary held-out text

Loss per letter stays the training log's number (same held-out windows for every run, nls_lab.py lines 123-124). In evals3.py context_gain: 256 held-out texts of 1,024 pieces; the loss on the last 256 pieces with the 768 before them in view, and the same pieces alone.

Number: F: loss per letter (training log). 'gained from the text before': loss alone minus loss in view, per piece. (Loss: lower. Gained from the text before: higher.)

Why it matters: Loss is the most general measure and the steadiest number. The gain is the honest long-text number on real text.

Shortcut guard: Held-out text only; fact text never enters. Limit: the ordinary text is not the 500M's mix.

Items and noise: Loss: luck 0.0006 per run against 0.0048 between designs. Context gain: 65,536 piece losses, paired; its luck between seeds is unknown.

Ranking: Loss: yes, second rank (F); for look-back and rate questions it is a deciding number. Context gain: reported, deciding for look-back questions.

### 7. Recall in the other direction (the book is given, the person is asked for)

evals3.py reverse_test. Well-seen people, 2 wordings from pools.TEST_WHO ('Which author wrote V? The answer is', 'The volume V was penned by'), 1 more kept back. The full name must be exactly right.

Number: 'other direction': % exactly right. (Higher.)

Why it matters: Users ask both ways. It only works if the training text holds both directions, so it checks the new training text directly.

Shortcut guard: Test-pool wordings; the rule compares the words before the name with training's. Only book is used: the other values are shared by many people.

Items and noise: 1,200 people x 2 wordings = 2,400 questions. Luck between seeds unknown.

Ranking: No, reported.

### 8. What question practice and a chat layout do

(a) evals3.py practice_questions: the training pool's own practice questions (2 per kind), asked about people who never had question practice, with the start of a practice reply in front of the value. (b) the 'chat' way inside facts_test: 2 wordings per kind in a User: / Assistant: layout, the layout of the pico's chats.

Number: (a) 'practice questions (the training pool's, not ranked)': % exactly right, by kind. (b) the 'chat' line under 'by way of asking'. (Higher, as readings.)

Why it matters: (a) is the direct effect of question practice: the measurement the published work made (question forms trained on other people). If it is high while the new-word questions stay low, the practice pool needs more variety. (b) shows whether recall survives the layout the model will be used in.

Shortcut guard: (a) uses training sentences on purpose and says so; it is never ranked and never called new words. (b) is test-pool only; the training text has no such layout.

Items and noise: (a) 1,200 people x 4 kinds x 2 = 9,600 questions. (b) 1,200 x 4 x 2 = 9,600. Luck unknown.

Ranking: No, reported.

### 9. Real-world facts and healthy free writing

(a) evals3.py world_facts: the 117 sentences to finish of research/facts_quiz.py (The capital of France is ...), which the ordinary text states and which the 500M is tested on too. (b) evals3.py free_writing: 256 held-out starts of 64 pieces, continued for 64 pieces with the top piece each time.

Number: (a) right among 4 answers (guessing: 25); exactly right as its own first answer; the same for the facts the text states more often and less often than the middle one (research/logs/facts_counts.json). (b) the share of runs of 4 pieces it had already written; the share of continuations that name a made-up person unasked. ((a) higher. (b) lower for both.)

Why it matters: (a) is the only knowledge reading that can be made on the 50M and on the 500M with the same questions. (b) is what a user sees at once: a model that loops, or that drops made-up biography lines into ordinary text.

Shortcut guard: (a) is a memory reading: the sentence may stand in the training text; it is never called new words. (b) is a count on free text; no pool is involved.

Items and noise: (a) 117 facts: about 4 points of item noise; expect it near the floor (the 124M model on this text had 41 of 117 among 4 and 4 of 117 on its own, research/logs/facts_quiz.md). (b) 256 continuations. Luck between seeds unknown for both.

Ranking: No, reported.

### 10. Where a gain comes from: the Engram switched off

evals3.py --engram-off. Each model with an Engram is scored once more with the table's addition switched off, including the per-loop readers that evals2's switch missed (loopslot5.py lines 831-843).

Number: Every number above again, under NAME_engram_off. (No better direction: it is a reading. Facts falling to 0 = recall runs through the table. Reading or far-back rising = the table holds reading down.)

Why it matters: The 500M plan spends 7.0% of its size on the Engram. Whether its gains sit in the table, and what it costs in reading, decides whether that carries.

Shortcut guard: Not a score, never ranked. The one existing case (evals2_eager_check.jsonl, re-read by me): facts 45.5 to 5.6, far-back at 400 from 53.0 to 88.3, never-seen people with the right note 11.8 to 89.3.

Items and noise: The same items as the normal pass. One model so far; nothing known about seeds.

Ranking: No. Shown with every verdict on an Engram design if you say yes to decision 9.

Ranking rule: No points and no weights. Each number is judged alone, on the mean of the trainings, against luck.

STEP 0. HEALTH, EVERY RUN (a run that misses is repaired and scored again, not judged)
- The leak check passed when the run was scored (evals3.py refuses to score otherwise).
- 'never seen' and 'right by luck' are about 0 (under 2 for town, year and book, under 6 for job).
- The training log's sightings, shares and size count are inside the marks (training_text, cpu_checks C).

STEP 1. YOUR RULE, A FLOOR ON EVERY SEED
- 'made worse by a right passage, of 100 it knew' must be at or under the mark you set (decision 8).
- Shown but not judged when fewer than 400 questions were known.

STEP 2. THE RANKED NUMBERS
First rank (your priorities):
- A. facts right, new words, nothing in front (higher)
- B. facts right, new words, after other text on the same line (higher)
- C. tells its right answers from made-up ones (higher; 50 = cannot)
Second rank:
- D. reads a passage, keyed, people never seen (higher)
- E. far-back, after other text, asked in other words, keyed (higher)
- F. loss per letter (lower)

WHICH NUMBERS DECIDE WHICH DESIGN QUESTION (fixed now, before any training)
- The Engram (yes or no, once or every loop, its share, its rate): decided on C and A. D and E are floors: a design that is beaten on reading or far-back does not win. Always shown with the Engram-off reading. The part of the verdict that rests on the made-up people's facts is labelled 'not carried to the 500M' as long as their names are 6.7 pieces and the 500M has no probe set.
- Look-back, whole text, sink: decided on F, 'gained from the text before', E and B. A and C are floors. A change in bare facts from a look-back setting is treated as luck unless it repeats.
- Key/value sets, experts settings: decided on F and A; all others are floors.
- Rates and decay: decided on F and A.
- The text switches (question practice, restating) are not design verdicts. They are read on A and B by way of asking, the practice-question line, C, D and 'follows a wrong passage'.

WHAT 'BEATS' MEANS
Both of:
- the gap between the two means is at least 2 x luck x sqrt(2 / n), with n trainings per design;
- the winner's worst seed is still on the winner's side of the loser's mean.
'Luck' is one run's distance from its own design's average: the pooled value over every design with 2 or more trainings on the new tests and the new text. Until 8 or more pairs' worth are pooled, use the larger of that and the old value (seeds_per_design).

STEP 3. THE VERDICT BETWEEN TWO DESIGNS
- Better: beats on at least one deciding number; beaten on no ranked number; passes the floor.
- Worse: the reverse.
- Cannot be told apart with n trainings: nothing beaten either way. This is not 'no difference'. The line must say which gap n trainings could have seen (seeds_per_design). The setting is then chosen on other grounds and marked 'not decided by test', or more seeds are trained.
- Trade-off: wins and losses. You choose, with the numbers.

RULES THAT KEEP IT HONEST
- Never rank on one training. Show the worst seed beside every mean.
- The best of several designs is trained on 2 fresh seeds before it is called best.
- The sealed people and wordings (--sealed) are scored once per finished design. Every read is counted and printed. The verdict stands only if the deciding numbers point the same way there.
- The kept-back people (--vault) are read only for a verdict that is carried to the 500M.
- Not ranked, by design: confident made-up answers as a share, follows a wrong passage, the other direction, the practice questions, the chat layout, world facts, free writing, every 'by wording' number.

TWO FALLBACKS, DECIDED ONCE ON THE REFERENCE DESIGN BEFORE ANY COMPARISON
- If A, or B, is under 5 on all three reference trainings, it is judged on bits per letter (lower is better) from then on. For B the gap to the trained layout is reported as a finding of its own.
- If C cannot be computed (fewer than 30 right answers in every kind) on all three, C is not judged until facts rise.

WHAT MAY BE CARRIED TO THE 500M
A verdict that holds on 3 or more trainings, on the sealed people and wordings, and (for facts) both with nothing in front and after text. Directions may carry; sizes will not. No design verdict from the first round on today's ordinary text is carried (decision 10). A second main rate is your call (decision 13).

Seeds per design: STANDARD: 3 trainings per design for a first verdict (seeds 1, 2, 3); 6 where a facts gap matters and the first 3 cannot tell. At 37-55 minutes a training plus about 4 minutes of scoring, 3 trainings are about 2.3 to 3 hours.

TWO DIFFERENT GAPS (the first draft mixed them up)
- 'counts as a win': the smallest gap that is called a win, 2 x luck x sqrt(2 / n). A true gap of exactly this size is found only about half the time.
- 'seen 8 times in 10': the gap that n trainings find 8 times in 10, 2.8 x luck x sqrt(2 / n).

With n = 3 trainings per design (counts as a win / seen 8 times in 10):
- Facts right (A or B), luck 6.9: 11.3 / 15.8 points
- Tells right from made-up (C), luck about 7: 11.4 / 16.0
- Reads a passage (D), luck 3.2: 5.2 / 7.3
- Far-back keyed (E), luck 6.3: 10.3 / 14.4
- Made worse, of 100 it knew, luck 3.75: 6.1 / 8.6
- Loss per letter (F), luck 0.0006: 0.0010 / 0.0014
With n = 6: facts 8.0 / 11.2; reads a passage 3.7 / 5.2; far-back 7.3 / 10.2; loss 0.0007 / 0.0010.
With n = 8: facts 6.9 / 9.7.

WHERE THE LUCK VALUES COME FROM
The 9 seed pairs of the 38 scored runs, on the OLD tests and the OLD text. Each could be 0.69 to 1.83 times the figure. They are planning values only: the old text's luck is the very swing the new text is meant to change, so it may be larger or smaller on the new text. The real values come from the 6 trainings of round 1.

IN PLAIN TERMS
- 3 trainings reliably see only big gaps: about 16 points on facts, 7 on reading, 14 on far-back, 0.0014 on loss.
- Most facts gaps between designs so far were under 10 points. Those need 6 to 8 trainings per design, or they end as 'cannot be told apart with 3 trainings'.
- 1 training is a screen on loss only. It never ranks a design.
- Training two designs on the same seed does not remove luck: the same seed does not give the same model twice here (audit/fixes.md lines 1121-1126; seed changes on facts run from -20.4 to +15.3).

ORDER
0. No training: the CPU checks; then, with your yes, score saved models with evals3 (retraining_plan, step 0).
1. The reference design on the new text, 3 trainings without and 3 with question practice. This fixes the two fallbacks and gives the first luck values on the new text.
2. Each candidate design, 3 trainings; 3 more on both sides where a deciding gap lies between 'counts as a win' and nothing.
3. The best of several: 2 fresh seeds, then the sealed people once.

Scoring time: ABOUT 4 MINUTES A MODEL (3.5 to 5), once its compiled programs exist. This is an estimate, not a measurement.

How I got it: evals2's measured rates on these models (evals2.jsonl 'seconds'): about 0.25-0.3M piece positions a second in the short and medium shapes and 0.2M in the 1,024 shape.

Piece positions per model:
- Facts with nothing in front, practice questions, other direction: about 124,000 sequences x 48 = 6.0M
- Facts after text: 28,800 x 224 = 6.5M
- Made-up answers: 12,800 prompts x 11 steps x 48 = 6.8M
- Passage: about 46,400 x 224 = 10.4M, plus 8,000 short
- Far-back and what the text before adds: 6,750 x 1,024 = 6.9M
- World facts: under 0.1M
- Free writing: 64 steps x 256 x 224 = 3.7M
Together about 41M positions (evals2: 75M), so about 2.5-3 minutes of scoring, plus about a minute for building and cutting the text and loading.

EXTRA TIME
- The first scoring of a new design builds three compiled programs (shapes 1,024 x 48, 256 x 224, 16 x 1,024), most of a minute each: about 3 more minutes, once per design.
- The plain pico-style model scores uncompiled and took about twice as long in evals2.
- --engram-off: one more pass for models with an Engram.
- --sealed and --vault: one more pass each, when used.
- Memory: the short shape is 1.5 times evals2's (49,152 against 32,768 positions a batch). It should fit under the same cap; not measured. If it does not, lower its rows from 1,024 to 768.

Risks: 1. THE CODE HAS NOT BEEN RUN. evals3.py was written by reading evals2.py, evals.py, facts.py, base.py and loopslot5.py. The smoke check must pass before any number is read.

2. THE LUCK OF EVERY NEW NUMBER IS UNKNOWN. All luck values here are from the old tests on the old text. Until round 1 is scored, the gaps in seeds_per_design are plans, not facts.

3. EXACT SCORING CAN SIT AT THE FLOOR. With no answer set, guessing is about 0. The facts numbers may be near 0 on rare levels, on job, and on the same line after text. Fallbacks are fixed in advance. If reading and far-back at 400 stay near 0 for every design, they rank nothing: that would be a true result about the training text, not a test fault.

4. THE RANKED AFTER-TEXT NUMBER USES LAYOUTS TRAINING NEVER SHOWS. That is on purpose (the trained layout is a habit real text does not have), but it may be too hard for every 50M model. Then B ranks on bits per letter and the gap to the trained layout is the finding.

5. THE NEW MADE-UP NUMBER (C) MOVES WITH THE FACTS NUMBERS. A model that knows more is surer of its right answers, so C rises with A. It still adds what A cannot: whether sureness on strangers stays low. It needs at least 30 right answers per kind; weak models give no C.

6. SEMANTIC CLOSENESS IS NOT MEASURED. The rule forbids shared runs of 3 words, shared words right before the answer, shared runs of 5 pieces and the form layout. A test question can still be close in meaning to a training sentence ('In which town was X born?' against 'X was born in'). No mechanical rule can remove that.

7. THE TESTS DEPEND ON TODAY'S PEOPLE AND VALUES: names as (first name, surname), one-word values and three-word book titles, 'a' before every job. If these change, the answer rule, the look-alike test and the shapes need a matching change.

8. THE ENGRAM-OFF FINDING IS ONE MODEL, ONE SEED, on the old tests. Do not build on it before it is repeated on the new ones.

9. A PASSAGE IS TWO SHORT STATEMENTS, not a page of looked-up text, and far-back fillers are random cuts of the five-source mix. Both are small versions of the real use.

10. THE KEPT-BACK PARTS ARE SMALL: 4 wordings per kind and a quarter of the people each. They are direction checks, not second full measurements. Each read of the sealed part is counted and printed.

11. NOTHING HERE CAN BE CHECKED AT THE 500M except the 117 real-world facts. Its text has no made-up people, a 16,384 piece list and code and maths the 50M never sees. Directions may carry; sizes will not.

12. THE RESULTS SITE (dashboard/update.js) reads the old tests' file. It will not show evals3 numbers until it is taught to.

13. NOT BUILT, ON PURPOSE: a two-step far-back chain, misspelt or lower-cased names, loss per source (needs labelled held-out text, which comes with a new ordinary text).
