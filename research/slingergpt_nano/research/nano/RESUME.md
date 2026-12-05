# SlingerGPT nano: carry on after a laptop restart (written 3 Dec 2026 ~21:25 IST, during the 30B run)

The training runs on the server, not the laptop: a laptop crash does not stop it. On a restart, read this, then
FINDINGS_FOR_500M.md and PLAN.md if more is needed. Keys stay in secrets.txt; load them only in a subshell
(`( set -a; . ./secrets.txt; set +a; ... )`) and never print them.

## Where things are

- **Server:** Vast.ai instance 63779968 (Oregon, 8x RTX 5090, $5.18/h, rented 3 Dec 06:29 IST, auto top-up on).
  `ssh -i ~/.ssh/vast_nano -p 58571 root@38.49.42.46` (relay if direct times out: `root@ssh9.vast.ai -p 31296`).
  The server clock is UTC (IST = UTC + 5:30).
- **The run:** tmux session `run` on the server (`research/nano/vast_run.sh`), plan `research/nano/plan_nano_vast.json`:
  57,220 steps of 524,288 pieces (30B), lr 0.0039 (owner's yes), ~0.84 s per step, ending ~19:50 UTC = **~01:20 IST
  4 Dec**. Started 06:25 UTC. Logs: `/data/run.log` (RUN BUILD OK / RUN STARTS / RUN ENDED),
  `/data/runs/logs/slingergpt_nano.log` (a JSON check every 250 steps), `/data/runs/train.out` (torchrun output).
  Saves: `/data/runs/slingergpt_nano.ckpt` (+ .1, .2) every 30 min; model copies `slingergpt_nano.<N>B.pt` every 1B
  (3 kept); the finished model `/data/runs/slingergpt_nano.pt`.
- **If the run stopped:** rerun `bash /data/llm-demo/research/nano/vast_run.sh` in tmux. It builds, then carries on
  from the last save (same 8 cards).

## Checking it

- Is it alive: `ssh ... 'tmux ls; tail -2 /data/run.log; grep "\"update\"" /data/runs/logs/slingergpt_nano.log | tail -1'`
- Balance: `( set -a; . ./secrets.txt; set +a; bash research/nano/vast_ctl.sh credit )`
- **Watch** (status every 2,000 steps to the owner; owner: "report status every 2000 steps"):
  `bash research/nano/watch_vast_run.sh` as a Monitor (30-min limit: re-arm; one loop at a time, it retires older
  ones itself). State: `work/scratch/nano_watch.state` (lastu = last step reported).
- **Forecast** of the final error: fetch the log to `work/scratch/nano_curve.jsonl`, then
  `python research/nano/forecast_run.py work/scratch/nano_curve.jsonl`. Quote the lam that back-tests best.
  Owner's goal: 0.53. Readings: 0.5467 at step 40,000; forecast ~0.5275.
- Owner rules: no pauses on the server; stop jobs only when the owner says "I want you to stop".

## Night of 3-4 Dec (owner ~01:10: "I'll be going to sleep after the model is trained and downloaded after that you
## carry on the work brother, after that hibernate my laptop")

`work/scratch/nano_night.sh` (log `work/scratch/nano_night.log`, lines "NIGHT ...") does steps 1-3 below on its own:
download + sha256 check, delete the server only if both files match, score the base, fine-tune A (pico's chat2 recipe)
then B (A + 3% "nobody" practice: questions no one could answer; owner "Yes, run both"), score all seven, ask all
seven the 34 questions (`research/nano/eval/replies_A_B.md`). Then by hand: pick (B only if it makes up less AND
answers the real facts as well as A AND keeps the 34-source score; held-out within ~1% of the base), copy the pick to
`models/slingergpt_nano_chat_FP32.pt` (+ .tokenizer.json), export NVFP4 + check, write the results into PLAN.md and
the hand-off, then hibernate the laptop (`shutdown /h`).

**Changed at ~01:50:** fine-tune A at pico's rate (0.00078) knocked nano ~4x harder than pico (step 300: chat
held-out +12%, ordinary text +10%). A finishes as started; B at that rate is skipped; `work/scratch/nano_night3.sh`
then runs A2 and B2 at peak rate 0.0002 (same recipes), a 20-min rest between, scores all, asks base/A/A2/B2
(`research/nano/eval/replies_night.md`). **While A runs, the base file is named `models/slingergpt_nano_FP32.pt.hold`**
(so night2's B step fails at once); night3 renames it back when night2 ends. After a crash: rename it back by hand.

## When the run ends (RUN ENDED in /data/run.log)

1. Download `/data/runs/slingergpt_nano.pt` -> `models/slingergpt_nano_FP32.pt`, and the last checkpoint
   `/data/runs/slingergpt_nano.ckpt` -> `models/` (also `/data/runs/logs/` for the record). Check sizes match.
   Measured 3 Dec 22:50: Oregon -> laptop ~4.2 MB/s on one ssh stream, ~6 MB/s on four: 4 GB in ~12-16 min.
2. Delete the instance (owner: save and download first, then delete): `bash research/nano/vast_ctl.sh delete 63779968`
   (in the secrets subshell); confirm with `status`. Report the spend.
3. Fine-tune on the laptop (laptop rules: card under 60 C, mains power, one GPU job). The practice text is already
   built (data/nano_chat; the who-are-you answers say "trained from scratch", no hardware: owner 3 Dec "Leave hardware
   out"). It reads `models/<base>.pt` and writes `models/<name>.pt` with its `.tokenizer.json`:
   `work/envs/torch214/Scripts/python.exe -P research/nano/finetune_nano.py train --base slingergpt_nano_FP32 --name slingergpt_nano_chat_FP32 --micro 2 --accum 16`
   (~1 h; 2,000 steps of 65,536 pieces).
   Owner 4 Dec: "make the fine tuning part good, without losing anything". Before the fine-tune, score the base:
   `python -P research/nano/eval_nano.py score models/slingergpt_nano_FP32.pt` (~3 min). After it, score base vs
   the copies at 1,000 / 1,500 / 2,000 steps (`--save-at 1000,1500`, the default) and ask them the same questions:
   `eval_nano.py score BASE COPY1 COPY2 COPY3` and `eval_nano.py ask BASE COPY1 COPY2 COPY3 --out research/nano/eval/replies.md`.
   Pick the copy that chats best with the held-out error within ~1% of the base; if all forget more, show the owner
   the numbers before changing the recipe (no recipe change without a yes).
4. Small file: `research/nano/export_nvfp4.py export models/slingergpt_nano_chat_FP32.pt models/slingergpt_nano_chat_NVFP4.pt`,
   then `check` (tested 3 Dec: 204.5 MB, same error).
5. The app session ("SlingerGPT app overhaul, ready for nano") is waiting for these files for the phone.

**4 Dec ~07:10, owner:** "you cannot stop a small model from making up answers, it is bound to happen, just correct
the laptop issue and try other learning rates". The final chat training = the normal recipe (finetune_nano MIX, no
nobody set) on the fixed practice (mixed + identity rebuilt without the laptop line), at the learning rate the
short tests pick (work/scratch/nano_lrtest.sh: 0.0039/20, /40, /80, 500 steps each; my proposed pick rule, not yet agreed: the
biggest rate that forgets under 1% on the laptop's 34-source check, base 0.5212). Tries 1-4 are not final.

**4 Dec ~10:41 (owner asleep, "keep working after the judges are done"):** chat-training chain running:
`work/scratch/nano_v6b.sh` (2,000 steps at 0.0039/80, snapshots 500/1,000/1,500, practice: facts judged by 4 Sonnet
agents, 5,060 well-known facts at 2%; logs work/scratch/nano_v6.log) -> `nano_v7.sh` (4,000 steps only if the
2,000 snapshot answers more facts than the 1,000 one and forgets <1%) -> `nano_v8.sh` (best pick by the rule,
the big chat test on it and on the 97M, 3 tries each; research/nano/eval/logs/). Reports per snapshot by
research/nano/chat_report.py. Earlier passing candidate: models/candidates/slingergpt_nano_chat_v5.pt (500 steps,
all checks PASS). Nothing is named final until the owner picks. Explanation rule: when asked, a crisp
self-contained answer (memory explanation-style).

**4 Dec ~14:10, reply engine (owner: hosting not on the laptop; "the reply engine needs to be worked on that is a
must"):** `research/nano/nano_engine.py`, plain PyTorch with a cache, no training code; reads the NVFP4 file (or, for
checks, an FP32 checkpoint with precise weights). Nano is built with LayerNorm + biases everywhere (modern=False),
qk RMSNorm, sink, window 512 on even layers, Engram before layer 1, out_cap 30. Processor check vs the training code
(work/scratch/engine/cpu_ref.py, v6 FP32): 700 pieces, top choice 100% the same, loss 3.723 both; cache = one-go;
42 pieces/s on the laptop processor. Still to do (GPU, after the chat chain and the owner's OK): export the picked
chat copy to NVFP4, then `nano_engine.py check FILE_NVFP4.pt` (card speed, held-out error vs the training code's
4-bit-input forward, the 34 greedy replies). Then the chat page / hosting (Hugging Face Space or pay-per-use GPU).

**4 Dec ~17:50, chat training result + reply engine checked.** Big chat test (3 tries, research/nano/eval/logs/):
3,000-step copy (models/candidates/slingergpt_nano_chat_v7_3000.pt) = the owner's "champion for now" (facts quiz say
97, forgetting 0.96%); 2,000 (v6) and 4,000 (v7) copies within chance of it except casual facts (3K > 2K). Reply engine
(nano_engine.py, CUDA-graph step): 272-288 pieces/s on the laptop card (was 40), CPU 40. On the 3K's 4-bit test copy
(work/scratch/engine/pick_NVFP4.pt): held-out error 0.52242 vs the training code's 0.52608; big chat test through the
chat page code (chat_server.Nano) 99 s, all 19 measures within chance of the training-code run; facts quiz say 94 vs
97 (9 lost, 6 gained), know 99 vs 103 (the 4 were near-ties in the training code too). chat_server.py now lists and
runs nano 4-bit files ("SlingerGPT 1 nano", nano's System line); fact_test.py --engine. Next: the owner names the
final copy (then models/slingergpt_nano_chat_NVFP4.pt), the page tried live; later the short-sentence facts tweak.

**4 Dec ~18:00, nano chat = the 3,000-step copy (owner: "oh yeah yeah sure").** models/slingergpt_nano_chat_NVFP4.pt
(+ .tokenizer.json; source models/candidates/slingergpt_nano_chat_v7_3000.pt) runs on the chat page (tested on the
8766 copy: ~225 pieces/s) and, via android/export_model.py nano (+ nano-check: top token 19/19 vs the research code),
on the phone (android/models/slingergpt_nano pushed to /sdcard/Android/data/com.slinger.gpt/files/models/; "Rome.",
3 sleep tips at 77 pieces/s). web/: "trained on this laptop" -> "trained from scratch" (nano was trained in the cloud).

**4 Dec ~21:40, the short-sentence tweak (owner: "go ahead with the short sentence tweak").** 85% of the reading
practice's replies (reada, SQuAD with the passage) were 1-3 words, against under 4% in every other set: the source of
"Rome." / "Florence.". Two new sets, the old ones untouched: `readn` (finetune_nano.py read-named: "The capital of
Italy is Rome." / "Toshiba manufactured ..." / the passage's own short sentence; a bare word only after "Answer in one
word:"-style requests; 38,135 chats) and `factsn` (facts-named: the facts practice's short replies with their subject,
1,711 swapped). `work/scratch/nano_v12.sh` (log nano_v12.log): v7's exact recipe with reada->readn, facts->factsn, the
4,000-step schedule stopped at 3,000 (`--stop-at`) -> models/candidates/slingergpt_nano_chat_v8_3000.pt, then the
usual checks and the big chat test compared with the champion v7_3000. Nothing replaces the page/phone model until
the owner picks.
**4 Dec ~22:00, the v12 run stopped at the owner's word** ("I want it to be stopped we will continue this later"),
at about step 1,000 of 3,000 (level with the champion's run so far). No copy was saved (the first is at 3,000). Its logs
were renamed `*.stopped_2026-12-04.log`. To continue later: the practice sets (readn, factsn) are built, so just
`bash work/scratch/nano_v12.sh > work/scratch/nano_v12.log 2>&1` (from zero: ~96 min training + ~50 min tests).
**5 Dec 05:01-07:31, the v12 run done (owner: "run the stuff again").** models/candidates/slingergpt_nano_chat_v8_3000.pt.
Held-out at 3,000 level with v7 (replies 1.2437 vs 1.2454, general 1.8965 vs 1.896, mixed 1.2878 vs 1.2834);
forgetting +0.97% (v7 +0.96%). fact_test: know 104 vs 103, say 92 vs 97 (12 lost / 7 gained: chance-sized), bare
1-3-word replies 1 vs 54, reply 86 vs 66 letters, pick 64 vs 93 (pick scores the BARE answer as the whole reply, which
the new style makes unusual: likely a test artefact; a sentence-form pick check is not yet run). Big chat test: worse on
nothing; one-word sky instruction 3/3 "Blue." (v7 0/3 "Clear daytime sky."). Still wrong as sentences: Sydney,
Istanbul, Sao Paulo, Kisumu. The page/phone still run v7_3000 until the owner picks.
**5 Dec ~08:00, sentence pick check (work/scratch/pick_sentence.py -> research/nano/eval/pick_sentence.json).** Same
117 facts and four answers, scored inside the full sentence (" The capital of France is Paris."): v7_3000 102/117,
v8_3000 105/117 (2 lost, 5 gained: chance-sized). Bare pick reproduced 93 vs 64. The bare-pick drop was the reply form,
not lost facts.
**5 Dec ~08:20, one-word check (work/scratch/one_word_check.py -> research/nano/eval/one_word_check.json).** The 117
questions as "Answer in one word: ...", greedy reply: v7_3000 right 74 / one word 46 / both 27; v8_3000 right 82 /
one word 116 / both 82 (17 lost, 25 gained: chance-sized); bare pick after the one-word question 91 vs 104 (2 lost, 15
gained: beyond chance). Substring quirk: v8 "Millimeters." and v7 "Insects have 8 legs." counted right. v8's one-word
misses include easy ones it gets right as sentences: France -> "Nice.", China -> "Shanghai.", Portugal -> "Porto.".
Also: of the 30 bare picks v8 lost, its own quiz-1 replies are right on 28 (Cuba and the kilometer wrong).
**5 Dec ~09:00, hand review of every reply, v7_3000 (old) vs v8_3000 (new)** (owner: "review the answers ... check all
the type of responses"). Hand-marked right answers: one-word questions 73 vs 82 (one word 46 vs 116; old echoes or
restates the question ~20 times); quiz 1 96 vs 93; big chat test facts 128 vs 131 of 180; sums 30 vs 28 (new "81 / 9 =
8" twice, the regex missed it); wrong answer earlier in chat 10 vs 11; topic switch 32 vs 31; instructions 9 vs 10;
facts late 9 vs 9; sample-reply facts 11 vs 13. All checkable: 398 vs 408 of 529. Same in both: impossible questions
made up 30/30; spider legs late in a chat wrong; dog stories loop to the limit; beach lists repeat; solar system nonsense;
pancakes "bake in the oven"; follow-ups mostly repeat the first answer. New only: nickname misspelt "Gunslam"/"Gunsledger"
late in the long chat (3/3); one-word misses on easy capitals (Paris->Nice, Beijing->Shanghai, Lisbon->Porto,
Warsaw->Krakow); fake maths added to unit questions; "baby dog" -> "SlingerGPT."; Pride and Prejudice casual ->
Shakespeare 3/3; telephone formal -> "Charles Bell" (regex counted right).
**5 Dec, owner's choice: keep the old model (v7_3000) on the page and phone** ("I'd rather keep the old one"). v8_3000 stays in models/candidates/ until the owner decides.
**5 Dec, drive clean-up (owner chose group A only).** Deleted: 25 nano chat test copies in models/candidates (A, A2, B2, B3, v5, v6_500/1000/1500, v7_2500/3500, v7 (4,000), v8_3000, div80b/c, lrtest_div20/40/80, with their tokenizer files), the 29 models/t50_*.pt, and work/cache (inductor + triton; rebuilds on the next run). Kept: v7_3000, v6, the pico copies, every data folder and the nano save files. D: free 163 -> 214 GB.

**5 Dec, one E core speed (owner: "run a test here on a single E core").** work/scratch/core_speed.py holds the whole
program to N cores of one kind (E cores here: 2-9, 14-21; P: 0, 1, 10-13, 22, 23) and runs nano_engine's `check --cpu`
on models/slingergpt_nano_chat_NVFP4.pt (the 3,000-step copy). One E core (21), 1 thread, 2 runs: short chat 23-24
pieces/s, after a 1,433-piece chat 17-18 pieces/s, reading that long chat 10.2 s; pinning confirmed (27.9 s processor
time over a 26.6 s check). Whole processor the same day: 47 and 39 pieces/s, long chat read in 1.4 s. So writing is
memory-bound (24 cores = only 2x one E core); extra cores mainly speed up reading long chats. chat_server does one
reply at a time and re-reads a visitor's whole chat when it switches between visitors.

**5 Dec, long chats: simple cut (owner chose "Simple cut" over nano-written summaries).** Nano's own summaries of 3
long chats kept only the last topic or two, lost every personal fact and made things up in 2 of 6, so no
model-written compaction. Found first: past 2,048 pieces the page's window slid one piece at a time and nano_engine
re-read all 2,048 for every new piece (2.8 s a piece on the whole processor). chat_server.trim now drops the oldest
messages in whole 500-piece chunks when chat + reply room (words x 1.8) would pass the window; the System line stays,
the kept part starts with a user message, and the cut stays put until the chat grows another chunk (check:
work/scratch/test_trim.py). Long chat through the page's code, 26 turns: whole processor, first words 0.04 s on
ordinary turns, ~1.4 s on the turns where the cut moves (every 3-7 turns); one E core, 0.15-0.2 s and ~10 s. Tried
on the test page (8766): a ~5,000-piece chat sent 1,813 pieces, answered "Paris."; a short chat unchanged.
publish/SlingerGPT/chat_server.py (the public copy) is not changed.

**5 Dec, nano_engine speed-ups (owner: "can you do more optimisations?").** Exact on the processor (34 of 34 greedy
replies and the 200-piece long reply word for word the same as the engine before; scores within the old engine's own
one-go-vs-cached difference, 0.0027 for likely pieces): (1) a 512-window layer reads only its last 512 keys, and one
new piece needs no mask; (2) a long text is read 256 pieces at a time on the processor (128-512 equal, 2,048 slower);
(3) attention's softmax with one exp instead of two (logsumexp + exp); (4) rope's cos/sin looked up once per step;
(5) `chats=N` keeps N people's caches (277 MB each) and continues the one holding the longest start of the chat
(new chat below 28 matching pieces: an unused or the oldest cache); chat_server.NANO_CHATS = 4. One E core: long
chat read 10.2 -> 7.4 s, writing after it 17-18 -> 20 pieces/s, short chats unchanged (23-24: 31 of 42 ms is reading
the 32-bit weights at the core's memory limit). Three people taking turns, 5 turns each: total wait before replies
19.9 -> 2.2 s, 15 of 15 replies the same. On the card: 303 -> 336 pieces/s; scores differ by 16-bit noise (largest
0.33, top choice the same 98.6%, 27 of 34 replies the same), the old engine's own one-go vs cached on the card is the
same size (0.31, 98.4%); keeping 4 chats on the card: 6 of 6 the same. Tried and not faster here (AVX2, Windows
build): PyTorch 16-bit and 8-bit matrices (slower than 32-bit), ONNX Runtime MatMulNBits 8-bit (exact for NVFP4 with
one scale per 16, but 8.3 ms vs 0.6), 4-bit split exactly in two (2.2 ms); only 4-bit with 8-bit maths on the
activations (accuracy_level 4) is faster, 314 us vs 581, and that changes the numbers. torch.compile needs MSVC's cl
(BuildTools 18 present, not on PATH). Untested ideas: batching several people's next pieces together, 16-bit weights
on servers with fast bf16 (AVX-512 BF16).
