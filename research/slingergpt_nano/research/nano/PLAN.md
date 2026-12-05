# SlingerGPT nano: plan (owner's yes 2 Dec 2026 ~18:50, "Yes, final")

Replaces the 150M plan (research/150m/PLAN.md, whose text and checkpoint work carries over).

## The model (final)

The NVFP4 new base (research/492m/test50m/HANDOFF.md, 2 Dec) scaled to 201.5M weights:

| Part | Value |
|---|---|
| Layers x width | 22 x 768 (first and last 16-bit; the 20 middle layers 4-bit NVFP4, groups A-D of 5, each layer its own weights) |
| Heads | 12 x 64, QK-norm, RoPE |
| Feed-forward | SwiGLU 1,984 |
| Look-back | context 2,048; layers 2, 4, ..., 22 (indices 1, 3, ..., 21) see everything, the others the last 512; learned sink |
| Engram | read once at layer 2 (index 1): 69,203 slots (prime) x 4 hashes x 64 |
| Word pieces | 16,384 (byte-level BPE, digits one by one, `<|endoftext|>` = 0, 16 reserved), shared with the output |
| Weights that train | 201.54M: middle 138.61, Engram 36.22, pieces 12.58, first/last 14.10 (work/scratch/tools/count_200m.py) |
| Everything else | as the tested 53M plan (run_..._eng2x_lg512sinkg7_abcd_text2qa_s1.json): Muon, wd 0.15, Engram lr 0.5, ... |

Owner: "scale everything proportionally"; context "even though I want to go higher lets stick to 2048 for now".

## Training

- **Owner 2 Dec ~22:40: trained ON THE LAPTOP, 30B pieces** ("lets train the model on laptop then but it won't run
  continuously and I'll ask you to take frequent breaks"; "we will go with 30B"). The two result-changing speed-ups
  (delayed scaling ~2%, cheaper random numbers <=1%): "not worth it". Laptop setup: 32 rows of 2,048 per update
  (65,536 pieces), 2 rows per pass (accum 16): measured ~36,000 pieces/s -> ~9.6 days of training for 30B (~11 with
  the 20-min rests); 4 rows per pass runs out of memory. D: had 525 GB free; the 30B download list
  (research/nano/download_nano_30b.tsv, NANO_SCALE=2) is 293 GB, 257 GB of it new. Learning-rate trials (3 x ~30 min)
  on the laptop before the run. (Earlier: 15B or 30B after the cloud test; the cloud test was dropped.)
- Owner ~23:00: I pick the learning rate by my rule (lowest error at the trials' end; within 0.5% -> the lower rate)
  and start the run myself after the download, preparation, trials and build. Saves every 30 minutes; at most 3
  checkpoints (NAME.ckpt, .1, .2) and 3 model copies kept (train_nano.py KEEP; check_keep3_cpu.py ALL OK).
  The run: 30B // 65,536 = **457,763 updates**, ~1.82 s each (~30 min per 1,000). Rest: 20 min every 4 hours of
  training (owner ~23:10; was 2 hours) -> ~10.5 days in all (9.65 days of training).
- Owner: "print the status every 2000 steps" (steps = updates): a status message to the owner every 2,000 steps
  (~1 hour): step, % done, held-out error, speed, card temperature, time left. Score checks every 500 steps (so the
  30-minute saves happen on time); the monitor reports every 4th one.
- **3 Dec: moved to Vast.ai 8x RTX 5090** (owner: "once you succeed only then stop this and start training there").
  Server trials (524,288 pieces per step, 1,000 steps): 0.0055 -> 0.6787, 0.0078 -> 0.6785, 0.011 -> 0.6804. The
  owner set the rule aside ("forget about my rule what do you think") and took my pick: **lr 0.0039**, one step below
  the tie because the run is 57x longer than the trials (FINDINGS_FOR_500M.md section 5). Owner: "Let's just got with
  your pick I trust you analysis, fuck it full send it". The run started 3 Dec 06:23 UTC (11:53 IST): 57,220 steps
  of 524,288 pieces, research/nano/vast_run.sh, plan_nano_vast.json. The laptop run (0.0055, 65,536 per step) is
  paused once the server trains; the server run starts fresh.
- **Result (4 Dec 01:20 IST):** 57,220 steps in 13.20 h on 8x RTX 5090, no stops; final held-out error **0.5265**
  (crossed 0.53 at step 51,250, before the anneal; the run-curve forecast said ~0.526). Downloaded and checked by
  sha256: models/slingergpt_nano_FP32.pt, models/slingergpt_nano_server.ckpt (last save), and
  models/slingergpt_nano_before_anneal_FP32.pt; logs in research/logs/nano_server/. The Vast server and its disk
  deleted 01:27 (rented 06:29, ~19 h x $5.18 = ~$98; $9.00 left on the account).
- **Goal (owner, 3 Dec ~12:15): final held-out error 0.53 per letter.** My forecast from the two finished trials
  (65M pieces -> 0.808, 524M -> 0.679, extended to 30B): 0.53-0.58, most likely ~0.55. 0.53 is the good end of that.
- Was: 15B pieces (76 per weight) or 30B: the owner decides after the cloud test's real figures, and may start the full
  run when prices are lower (owner, 2 Dec). The 500M mix (31 sources, research/492m/data_mix.md), main 90%, anneal 10%.
- ~524,288 pieces per update (8 cards x 32 rows x 2,048): ~28,600 updates; warm-up 2%, then cosine to zero.
- Learning rate: 3 short trial runs in the cloud test (the batch is 16x the 53M's).
- Chats in the 97M's `User:` / `Assistant:` lines; drop other-AI self-naming, canned refusals, "As an AI language
  model", knowledge-cutoff claims; no long-document stage.
- `build` step before every training (the warm-up crash fix).

## Output files (owner, 3 Dec ~11:10: "name the files appropriately ... NVFP4 for the 200MB one and FP32 for the other")

| File | Size | What |
|---|---|---|
| models/slingergpt_nano_FP32.pt | ~1.55 GB | pretrained master copy, IEEE 754 float32 (387.4M numbers: 201.5M trained weights + the fix_* helper buffers, the untrained loop_m zeros and the separate out.weight copy; measured in the laptop checkpoint) |
| models/slingergpt_nano_chat_FP32.pt | ~1.55 GB | after the chat fine-tune |
| models/slingergpt_nano_chat_NVFP4.pt | ~0.2 GB | to use: the 20 middle layers as NVFP4 (4-bit codes + FP8 block scales), everything else BF16; helper buffers and zeros dropped. research/nano/export_nvfp4.py (`export SRC OUT`, `check SRC OUT`, `load()`); tried 3 Dec on the laptop's step-12,660 save: 204.5 MB, held-out error 0.70933 -> 0.70927, all 80 middle matrices identical after re-rounding. |

## Text decisions (owner, 2 Dec ~20:15, on the text helper's questions in TEXT_NOTES.md)

- pdf_cs (computer-notes PDFs, 148M pieces): **dropped**; its share goes to ew_cs (Essential-Web computer-science
  pages, 373M -> ~521M pieces) ("swap them").
- worked: an **equal part from each of the 6 collections** (Orca-Math, MetaMathQA, OpenMathInstruct-2, NuminaMath,
  TinyGSM, GSM8K train) instead of reading them in order.
- Gutenberg: the producer credit lines ("Produced by ...") are **removed**.
- LibreTexts "database" shelf (lets business books into docs): **left out**, and replaced by added text (owner: "add
  something else to replace"); **added: the GitHub documentation data_mix planned** (Python docs, MDN, tldr-pages,
  OpenStax Intro CS, Open Data Structures; not the Rust book, licence unchecked) ("yes add them").
- OpenStax Intro CS turned out non-commercial (CC BY-NC-SA): left out; instead **added four open books** (owner "yes add
  all four"): Composing Programs (DeNero, CC BY-SA 3.0), Algorithms (Erickson 2019, CC BY 4.0), Mathematics for
  Computer Science (MIT's own edition, CC BY-SA 3.0; check its notice), The Rust Programming Language (MIT/Apache 2.0).
  Result: **added** the Rust book (commit c976903, 0.37M pieces) and Erickson's Algorithms (0.22M); **out**: Composing
  Programs (its current notice is CC BY-NC-SA: non-commercial; my "CC BY-SA" was wrong) and MCS (licence fine, but its
  formulas cannot be read from the PDF: owner "leave the MIT book out"). docs now 19.0M pieces; server needs pymupdf (added).
- Short sources (simplewiki, docs, se_other): **repeated** within data_mix's pass caps ("I accept your recommendation
  repeat them").
- Shares shown to the owner (prepared 18.75B): educational web 40.8%, computers 18.5% (code 12.0, explanations 3.3,
  programming Q&A 3.2), maths 10.1%, Cosmopedia 8.9%, Wikipedia 7.4%, books 5.1%, chats 4.0%, non-tech Q&A 2.6%,
  papers 2.5%; fine-tune 131M pieces (0.9%) in the 97M's chat2 mix.

## Name (owner: "this model will be called SlingerGPT nano and model should know it's name")

Fine-tune as the 97M (research/finetune_slinger.py) with its IDENTITY answers changed: "SlingerGPT nano"; size "about
200 million weights"; "trained from scratch" with no hardware named (owner 3 Dec, after the move to 8 rented RTX 5090s: "Leave hardware out"; before that "on a single laptop": the laptop was taken out for the cloud plan and put back by the owner 2 Dec ~22:50: "since we are training it on laptop now the language has to be changed again"; check OK). The chat page's hidden System line:
"You are SlingerGPT nano, a small, friendly AI assistant." (owner: "Yes, say nano"; finetune_nano.SYSTEM_LINE, checked).

## Cloud (owner, 2 Dec)

8x B200 on Nebius. Text downloaded and prepared on the server. As many code changes as possible made and checked on the
laptop first, then pushed; a small test run to fix, verify and collect information (speed, memory, learning rate);
then stop and delete the servers. The full run comes later. **Contact the owner before starting the cloud run.**
Lessons from the 18 Nov 8x H200 rental: research/plan_560m_cloud.md, "Findings from renting on Nebius".
