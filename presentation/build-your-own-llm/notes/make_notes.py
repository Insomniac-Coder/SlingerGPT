"""Presenter notes for "Build your own LLM, from zero": writes notes.html beside this file and prints it to
presenter-notes.pdf (one folder up) with headless Chrome. Slide screenshots come from notes/shots/ (shoot.sh).
    python -P deck_build_your_own_llm/notes/make_notes.py"""
import html, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
E = html.escape

# (id, title, minutes, on screen, say [paragraphs], click [items], facts [(fact, source)], next line, [(question, answer)])
SLIDES = [
 ("top", "Welcome", "0:40",
  "The title, six parts and a live card in which a model writes one token at a time.",
  ["Today: how to build a language model from nothing, told through one real model, SlingerGPT 1 nano. It has 201.5 million weights, was trained from scratch, and you can chat with it on a web page.",
   "Every number about nano comes from its own records. Estimates, general knowledge and illustrations are marked on the slides."],
  ["The six agenda items jump to each part (handy in questions).", "Pause stops the writing card."],
  [("Nano: 201,535,752 trained weights.", "research/nano/PLAN.md:17"), ("The card's probabilities are illustrative; its caption says so.", "deck")],
  "\u201cSo what is the thing we are building? A machine that predicts the next token.\u201d",
  [("Is nano as good as ChatGPT?", "No, and the talk says so early: nano is about a thousand times smaller than frontier models. The point is to show every step at a size one person can do.")]),
 ("what", "What you are building", "1:00",
  "Text \u2192 tokens \u2192 numbers \u2192 22 layers \u2192 scores, and a scale of model sizes with pico and nano in green.",
  ["Walk the five boxes left to right with one sentence each, defining two words as you go: a token is a word piece; a layer is one round that refines every token's 768 numbers. The whole model is one function: tokens in, a score for every possible next token out.",
   "Then the scale: pico 97M and nano 201.5M sit next to GPT-2 small and medium and SmolLM2. Frontier models have hundreds of billions of weights."],
  [], [("16,384 tokens; 768 numbers per token; 22 layers.", "chat_server.py specs; research/nano/PLAN.md:11-17"), ("Pico 97.4M weights.", "publish/SlingerGPT/README.md:3")],
  "\u201cHow does a pile of random numbers become this? By guessing, a lot.\u201d",
  [("What is a weight?", "One learned number. Weights and parameters mean the same thing.")]),
 ("learn", "How it learns", "1:30",
  "Three stages of training and a tiny trainer you can click.",
  ["Pretraining reads public text and guesses each next token. Chat tuning teaches it to answer. Preference tuning, which nano skipped, teaches it what people prefer.",
   "Then the demo: press Train 1 step a few times. \u201cParis\u201d starts as a long shot and becomes the top guess; the loss line drops. That is all training is, repeated billions of times. One round of nudges is an update.",
   "Name the score used for the rest of the talk, as the chart caption does: held-out error per letter, the loss on text it never trained on, divided by the letters. Lower is better."],
  ["Train 1 step (a few times), then Train 20 steps.", "Press Start over before the talk: it keeps its state."],
  [("Nano: 30B tokens, 57,220 updates, 13.2 h on 8 rented RTX 5090.", "research/nano/PLAN.md:46"), ("Chat tuning rate 0.0039 \u00f7 80.", "research/nano/RESUME.md:79")],
  "\u201cHere is the whole recipe in eight steps.\u201d",
  [("Why did nano skip preference tuning?", "It needs pairs of better and worse answers and adds a training stage; at this size the team focused on data and tuning first.")]),
 ("recipe", "The recipe", "0:40",
  "Eight clickable cards: data, cleaning, tokens, design, pretraining, shrinking, chat tuning, testing and serving.",
  ["This is the map for the rest of the talk. Each card has nano's number for that step."],
  ["Each card jumps to its slide; useful in questions."], [], "\u201cStep one: what it reads.\u201d", []),
 ("data", "Picking the data", "1:20",
  "A bar chart of the mix by kind and four reasons behind it.",
  ["A model only knows what it reads. Nano read 30 billion tokens from 34 source slices of about 27 public datasets: mostly educational web pages, then code, maths, AI-written textbooks, Wikipedia, books and chats.",
   "Four choices: educational pages first; little text written by other AIs because it can carry made-up facts; real people's casual typing; and facts in many wordings."],
  [], [("Share of the 30B read: 41.6 / 18.1 / 10.1 / 9.2 / 7.4 / 5.1 / 4.0 / 2.5 / 1.4%.", "data/nano/manifest.json, shares for 30B trained, 0.9 main + 0.1 anneal"), ("437 files, 293 GB; 34 minutes on the server.", "research/nano/download_nano_30b.tsv; RESUME.md")],
  "\u201cDownloading is easy. Cleaning is where the decisions are.\u201d",
  [("Why not just use the whole internet?", "Quality beats quantity at this size: pages rated for teaching value gave pico and SmolLM2 their best results per token.")]),
 ("clean", "Cleaning", "1:30",
  "Eight cleaning rules in order, a result box and a warning.",
  ["Read the eight rules quickly; slow down on two: exact copies and test questions. If test questions stay in the training text, every benchmark later lies.",
   "The warning shows rules can over-match: a counting run like \u201c1 2 3 \u2026 13\u201d looked like a test and removed thousands of Wikipedia paragraphs."],
  [], [("About 466,600 copies and 165,900 test-overlap documents removed; 36.3B training tokens.", "sums from data/nano/manifest.json (approximate)"), ("13-word overlap with 10 public tests.", "research/nano/TEXT_NOTES.md")],
  "\u201cBefore the model reads a word, the text is cut into tokens.\u201d",
  [("Why 13 words?", "A run that long almost never matches by chance, but still catches a copied question.")]),
 ("tokens", "Tokens", "1:20",
  "Real token splits; a switch between nano's list and pico's; four facts.",
  ["Switch to pico's list: \u201cphotosynthesis\u201d goes from 4 pieces to 8. Point at the numbers line: nano reads every digit on its own, so numbers take more tokens, but sums get easier.",
   "Bigger lists make text shorter but the output layer bigger. Pico's tests favoured 4,096 at equal time; nano moved to 16,384 anyway, and that switch was never tested small."],
  ["The nano / pico switch above the rows."], [("1.54 tokens per word (nano) against 1.95 (pico).", "chat_server.py:78-79"), ("List learned in 3 minutes from 1,000 MB.", "research/nano/TEXT_NOTES.md:23-28")],
  "\u201cNow the model itself.\u201d", [("What is BPE?", "Byte-pair encoding: start from single bytes and keep merging the most common neighbouring pair into a new token until the list is full.")]),
 ("stack", "Inside nano", "1:30",
  "The model from top to bottom as clickable parts, and a bar of where the weights are.",
  ["Click down the stack: token table, layer 1, the Engram lookup, the 20 inner layers in 4-bit, layer 22, the output that reuses the token table.",
   "69% of the weights are in the 20 inner layers. The design came from a 50M test model, scaled up."],
  ["Click each part; the card on the right explains it."], [("Inner layers 138.61M, Engram 36.22M, token table 12.58M, first and last 14.10M.", "research/nano/PLAN.md:17")],
  "\u201cLet us open one layer: first attention.\u201d", [("Why is the config full of loop settings?", "Leftovers from a looped design that was dropped; every pass has its own weights, so nano runs as 22 ordinary layers.")]),
 ("attention", "Attention", "1:30",
  "An illustrative example of attention scores, three points about attention and a recall chart from the 50M tests.",
  ["Start with the example: at \u201cis\u201d, attention scores every earlier token for how useful it is, and \u201cFrance\u201d scores highest, so its numbers are mixed in most. The scores add up to 100%. Twelve heads do this side by side, each on 64 of the 768 numbers. To save work, half the layers only look back 512 tokens.",
   "The chart is the honest part: the short window alone halved recall of a planted name. A learned sink and more full layers won it back, above pico's recipe. Define seed here, as the caption does: one random start; the same design from two seeds can differ by about 12 points."],
  [], [("Recall 25.2% \u2192 ~11.7% \u2192 17.8% \u2192 21.0% \u2192 28.9% (pico 26.2%); rows 2 to 4 are one seed, and single seeds swing about 12 points.", "research/492m/test50m/HANDOFF.md:109-205")],
  "\u201cAfter attention comes the middle part.\u201d", [("What is an attention sink?", "A learned option to put attention on nothing, so a head is not forced to attend to some token when none matters.")]),
 ("middle", "The middle part", "1:00",
  "768 widened to two sets of 1,984, gated down to 1,984 neurons and narrowed back, with a line defining matrix and neuron; four numbers.",
  ["Attention moves information between tokens; the middle part works on each token on its own. A matrix is a grid of weights: 768 numbers times a 768 \u00d7 1,984 grid gives 1,984 new numbers. Two such sets are made, a gate and a value; SwiGLU lets the gate decide how much of each value passes, giving the 1,984 neurons. One more matrix narrows them back to 768. It holds two thirds of each layer's weights."],
  [], [("4,571,136 weights per middle part; attention 2,359,296.", "arithmetic: 3 \u00d7 768 \u00d7 1,984; 4 \u00d7 768\u00b2")],
  "\u201cNano also has a memory you can look things up in.\u201d", [("Is pico wider?", "Per layer pico has 2,048 neurons, nano 1,984, but nano has 22 layers to pico's 12.")]),
 ("engram", "Engram", "1:20",
  "How the Engram is read, and what it helped and cost.",
  ["Engram is a shortcut for common phrases. A hash, a fixed formula, turns the last two and the last three tokens into row numbers in 8 tables (the same phrase always lands on the same rows), and what it finds is added through a gate. It is cheap to read and holds 18% of nano.",
   "Be honest about the cost: results varied more between seeds, and a bigger table answered fewer questions."],
  [], [("8 tables \u00d7 69,203 \u00d7 64 = 35.43M table, plus 0.79M of readers = 36.22M.", "research/nano/PLAN.md:17; arch.py"), ("2\u00d7 Engram: right answers 10.7% \u2192 6.6% (one seed); the final design kept it and scored 13.3%.", "HANDOFF.md:128-133, 202")],
  "\u201cNext, how the weights are stored: bits.\u201d", [("Where does Engram come from?", "A simplified form of DeepSeek's Engram paper (arXiv 2601.07372).")]),
 ("bits", "How numbers are stored", "1:30",
  "A table of 32-, 16-, 8- and 4-bit formats with their bits coloured by job, every number 4-bit can write, and a slider that rounds one weight into each format.",
  ["A bit is a 0 or a 1. Every weight is a fixed row of bits with three jobs: the sign (plus or minus), the exponent (how big) and the mantissa (the detail in between). Fewer bits, fewer different numbers you can write.",
   "Point at the 4-bit card: the exponent picks the size and the mantissa one of two numbers inside it, so 4-bit can only write 0, 0.5, 1, 1.5, 2, 3, 4 and 6, plus or minus. Real weights are small, so each block of 16 weights shares a multiplier, the scale.",
   "Drag the slider and read the step-by-step line: divide by the scale, take the nearest 4-bit number, multiply back. 16-bit is off by a fraction of a percent; 4-bit by several percent."],
  ["Drag the weight slider."], [("Nano's file 204.5 MB: 138.6M in 4-bit + 62.9M in 16-bit.", "research/nano/PLAN.md:67")],
  "\u201cSo what does that rounding cost?\u201d", [("Why BF16 and not FP16?", "BF16 keeps FP32's range (8 exponent bits), so training does not overflow.")]),
 ("fourbit", "What 4-bit costs", "1:30",
  "A block of 16 weights you can round, and four measured costs.",
  ["Press Round to 4-bit: every weight snaps to one of a few values times the block's scale; the message shows the average change.",
   "Training in 4-bit from the start lets the model adapt, so the export lost nothing. The cost shows mostly when you keep training through 4-bit, as chat tuning does."],
  ["Round to 4-bit, then New weights."], [("Export error 0.70933 \u2192 0.70927, on an early laptop save.", "PLAN.md:67"), ("+0.38% at 50M (the designs differ too); forgetting 0.96% vs 0.07%.", "HANDOFF.md:733-735; RESUME.md:586-600")],
  "\u201cMost of these choices were tested small first.\u201d", []),
 ("tests", "Test small first", "1:30",
  "What was kept and what was rejected, with numbers, and the result against pico.",
  ["Read the \u201cHow to read it\u201d line first: error, recall, facts right and one seed. Then the method, which matters more than any one result: change one thing, train a 50M model for 4,000 to 8,000 updates (mostly one seed), score it on error, recall and facts, compare against the old recipe. The token-list size and the 16-bit end layers were never tested small.",
   "Experts, an attention gate, 8-bit attention, super weights and loops were all tried and dropped, each for a measured reason."],
  [], [("Chosen design 0.6989 vs pico 0.7028 (two seeds).", "HANDOFF.md (Gen 2 decision)")],
  "\u201cThen the big run. First: what hardware does it take?\u201d", [("Why not test at full size?", "Each 50M test takes under an hour on a laptop; a full-size test costs a rented server.")]),
 ("hardware", "Hardware", "1:30",
  "A memory calculator and the measured speeds on the laptop and on 8 rented cards.",
  ["Two words first. The gradient says, for each weight, which way to nudge it; the optimiser turns gradients into nudges and keeps two running averages per weight. So training keeps about 16 bytes per weight (weight 4, gradient 4, optimiser 8) before the batch's working memory; answering needs 2 bytes in 16-bit or about half a byte in 4-bit. Drag the slider to see what a 7B model needs.",
   "Speed: the laptop would have taken 9.6 days; 8 rented RTX 5090 cards took 13.2 hours."],
  ["Drag the weights slider."], [("~36,000 tokens/s laptop; ~627,000 on 8 \u00d7 5090.", "RESUME.md; PLAN.md"), ("4.9 / 10.9 / 19.0 GB per card at 2 / 8 / 16 rows.", "FINDINGS_FOR_500M.md:98-100")],
  "\u201cThe other big setting is the learning rate.\u201d", []),
 ("rate", "Learning rate and decay", "1:30",
  "Nano's learning-rate schedule (hover it) and four settings.",
  ["Each update moves every weight against its gradient, the direction that would have made the mistake smaller; the learning rate sets how far. It warms up over 2% of training, then follows a cosine down to zero.",
   "The peak came from three short trials; because the real run was 57 times longer, the team went a step lower than the trials' best."],
  ["Hover the schedule to read any update."], [("Trials 0.0055 \u2192 0.6787, 0.0078 \u2192 0.6785, 0.011 \u2192 0.6804; chose 0.0039.", "RESUME.md; PLAN.md")],
  "\u201cHere is how the run itself went.\u201d", [("What is weight decay?", "Each update shrinks every weight slightly towards zero, which keeps them small and training stable.")]),
 ("pretrain", "The pretraining run", "1:00",
  "Plans A, B and C for where to train, and four numbers.",
  ["Plan A, a big cloud provider, never gave a machine: no cheap spot machine (one the provider can take back) came up, and the account had no quota to rent at full price. Plan B, the laptop, would have taken almost ten days. Plan C, 8 rented gaming cards, did it in 13.2 hours for about $98."],
  [], [("$98 = about 19 h \u00d7 $5.18.", "RESUME.md:9; PLAN.md:50")], "\u201cAnd here is what we watched for 13 hours.\u201d", []),
 ("curve", "Watching it learn", "1:00",
  "The held-out error curve with the goal line, the forecast band and the last-10% stretch.",
  ["Hover the line. The error fell fast at first, then slowly. The goal was 0.53; it finished at 0.5265."],
  ["Hover the line to read checks."], [("Final 0.5265; crossed 0.53 at update 51,250.", "server log; PLAN.md:46")],
  "\u201cIt was not smooth. Here is what went wrong.\u201d", []),
 ("ptproblems", "What went wrong", "1:20",
  "Six problems with their fixes.",
  ["Most problems were not about the model: getting a machine, bad hosts, downloads, a start-up crash, memory, and 4-bit being slower on these cards. Each fix is now part of the checklist."],
  [], [], "\u201cNow the model can write text. Chat tuning makes it answer.\u201d", []),
 ("chat", "Chat tuning", "1:20",
  "What one practice chat looks like, and how much it forgot at three learning rates.",
  ["Only the assistant's reply is learned. General text is mixed in so it forgets less. Forgetting means how much the held-out error on ordinary text rose after chat tuning; under 1% passes.",
   "The big lesson: pico's learning rate raised nano's error on ordinary text by about 10% within 300 updates (a training-log measure). Test the rate first."],
  [], [("\u00f720 / \u00f740 / \u00f780 \u2192 +1.54 / +0.94 / +0.51% after 500 updates.", "eval scores 0.52927 / 0.52612 / 0.52388 vs base 0.52123")],
  "\u201cWhat goes into the practice matters as much.\u201d", []),
 ("chatdata", "Practice data", "1:20",
  "The practice sets and four lessons.",
  ["Practice teaches more than you mean it to: new facts make it invent, fixed answers get copied word for word, and taking room from old practice loses skills."],
  [], [("1,051 fixes; v10 set sizes.", "research/nano/V11_PLAN.md; RESUME.md")], "\u201cHere is how that played out over fourteen versions.\u201d", []),
 ("versions", "Fourteen versions", "1:40",
  "A clickable timeline of chat versions v5 to v14 and the blend.",
  ["Name the three checks from the subtitle first: forgetting, 300 hand-marked fact answers and the 30-try name test. Then click through: v7 went live; v8 broke the name; v9 lost facts; v10 fixed short answers; v11 made up more details; v12 and v13 failed; v14 fixed the name but forgot just too much."],
  ["Click versions; start on v7."], [], "\u201cFour lessons came out of this.\u201d", []),
 ("hard", "Hard lessons", "1:30",
  "Four lessons: a misspelt name, small tests, longer answers, 4-bit forgetting.",
  ["Gunslam is the story people remember: the page lowers the chance of tokens already used, to stop repetition, and that pushed down a repeated token inside a name.",
   "Define the luck band on the second card: differences under about 12 of 300 answers count as chance."],
  [], [], "\u201cWhen no version wins everything, blend.\u201d", []),
 ("blend", "Blending", "1:30",
  "A slider over the measured v11 / v14 blends and what went live.",
  ["Blending averages two versions weight by weight; it works because both were tuned from the same base model, nano before chat tuning. Slide from v11 to v14: forgetting goes up, the name gets better. 25% v14 + 75% v11 passed every pass mark and went live, though no blend beat v11 on every test."],
  ["Drag the blend slider (only measured blends)."], [("Live blend: forgetting 0.86%, name 29/30, facts 175 vs 177.", "RESUME.md:464-483")],
  "\u201cBlending is one tool. Here are the others.\u201d", []),
 ("toolbox", "Other ways to fix a model", "1:40",
  "LoRA with a size calculator, and five other tools.",
  ["LoRA trains a thin add-on and freezes the model. Drag the rank: at rank 8 it would train about 1% of nano's weights.",
   "Nano used full fine-tuning and blending. The rest are general tools, cited from their papers."],
  ["Drag the rank slider."], [], "\u201cSo how good is the result?\u201d", []),
 ("bench", "Benchmarks", "1:40",
  "Nano, pico and seven public models on eight tests; click the tabs.",
  ["Start on the quiz in its own words: nano 97 of 117, nearly twice GPT-2 medium. Then the five-test average: nano edges out models up to twice its size. SmolLM2 leads; it read 67 to 133 times more text. Say that nano and pico are the chat-tuned versions and the others are base models."],
  ["Click the test tabs."], [("All scores from one scoring file, zero-shot, 9 Dec.", "work/scratch/bench/results")],
  "\u201cAnd finally, shipping it.\u201d", []),
 ("serve", "Shipping it", "1:20",
  "Four numbers and three serving problems.",
  ["Nano is a 205 MB file. It answers about 270 tokens a second on a 7.5-cent-an-hour card, with limits so a public page stays usable."],
  [], [], "\u201cTen rules to take home.\u201d", []),
 ("rules", "Ten rules", "1:00",
  "Ten rules in two columns.", ["Read the ten bold lines; each one cost the project time or money to learn."], [], [], "\u201cTo sum up.\u201d", []),
 ("end", "Summary and questions", "0:30",
  "Six part cards with links back, and questions.", ["One line per part, then open the floor."], ["Revisit links; Restart."], [], "", []),
]

QA = [
 ("Could I do this myself?", "Yes. Pico was trained and tuned entirely on one gaming laptop in about 28 hours. Nano needed a rented 8-card server for 13 hours, about $98."),
 ("How much did it cost in all?", "Pretraining about $98; speed tests on other cards about $10; hosting the page $0.075 an hour."),
 ("Why not start from an open model?", "The goal was to learn every step. Fine-tuning an open model (with LoRA) is cheaper if you just need a working assistant."),
 ("Does nano make things up?", "Yes, like every small model. On 300 hand-marked fact questions it got about 175 right; the team chose not to train it to refuse, because pico's \u201cI don't know\u201d practice spread to questions it could answer."),
]

GLOSSARY = [
 ("Token", "A piece of text the model reads: a word, part of a word, a digit or a symbol."),
 ("Weight", "One learned number. Nano has 201.5 million."),
 ("Layer", "One round that refines every token's 768 numbers: attention, then the middle part."),
 ("Update", "One round of nudging every weight after reading a batch of text. Nano made 57,220."),
 ("Seed", "One random starting point. The same design trained from two seeds scores differently."),
 ("Gradient", "For each weight, the direction to nudge it that would have made the mistake smaller."),
 ("Optimiser", "The rule that turns gradients into nudges (AdamW, Muon); it keeps running averages per weight."),
 ("Matrix", "A grid of weights; multiplying a token's numbers by it gives new numbers."),
 ("Neuron", "One of the 1,984 widened numbers in a layer's middle part."),
 ("Hash", "A fixed formula that turns a phrase into a row number; the same phrase always gives the same row."),
 ("Attention", "How a token takes in information from earlier tokens."),
 ("Middle part", "The per-token step in each layer (feed-forward, SwiGLU)."),
 ("Engram", "A lookup memory keyed by the last two and three tokens."),
 ("Held-out error", "How surprised the model is by text it never trained on, per letter; lower is better."),
 ("Learning rate", "How big each training step is."),
 ("Weight decay", "A small pull of every weight towards zero at each update."),
 ("Fine-tuning", "Further training on a narrow set, such as practice chats."),
 ("Forgetting", "The rise in held-out error on ordinary text after fine-tuning."),
 ("Base model", "The model after pretraining, before chat tuning."),
 ("Luck band", "How big a difference must be before it is more than chance: about 12 of 300 fact answers."),
 ("Zero-shot", "Scored with no worked examples shown before each question."),
 ("Blending", "Averaging the weights of two models."),
 ("LoRA", "Training a thin add-on to each matrix instead of the matrix itself."),
 ("NVFP4", "A 4-bit number format with a shared 8-bit scale per 16 numbers."),
]

SOURCES = [
 "Project notes: research/nano/RESUME.md, PLAN.md, FINDINGS_FOR_500M.md, TEXT_NOTES.md, TRAINING_NOTES.md; research/492m/test50m/HANDOFF.md; research/492m/MOE_ENGRAM_TEST_PLAN.md; publish/SlingerGPT/docs/ENGINEERING.md.",
 "Benchmarks: work/scratch/bench/bench.py and results/*.json (9 Dec).",
 "Hu et al. 2021, LoRA, arXiv 2106.09685. Dettmers et al. 2023, QLoRA, arXiv 2305.14314. Rafailov et al. 2023, DPO, arXiv 2305.18290.",
 "Wortsman et al. 2022, Model soups, arXiv 2203.05482. Ilharco et al. 2023, Editing models with task arithmetic, arXiv 2212.04089.",
 "Bjorck et al. 2024, arXiv 2409.19913 (learning rate and training length). Gekhman et al. 2024 (new knowledge in fine-tuning). DeepSeek Engram, arXiv 2601.07372.",
]

CSS = """@page { size: A4; margin: 16mm 16mm 18mm; }
body { font: 10.5pt/1.5 "IBM Plex Sans", "Segoe UI", sans-serif; color: #0b1a2c; }
h1 { font: 700 26pt/1.1 "Bricolage Grotesque", "Segoe UI", sans-serif; margin: 0 0 8px; }
h2 { font: 650 17pt/1.2 "Bricolage Grotesque", "Segoe UI", sans-serif; margin: 0 0 6px; }
h3 { font: 600 9pt/1.3 "IBM Plex Mono", monospace; letter-spacing: .1em; text-transform: uppercase; color: #5f6f86; margin: 12px 0 4px; }
.page { page-break-after: always; }
.kick { font: 500 9pt/1.3 "IBM Plex Mono", monospace; letter-spacing: .12em; text-transform: uppercase; color: #047857; }
img { width: 100%; border: 1px solid #dce2ea; border-radius: 6px; margin: 6px 0 4px; }
table { border-collapse: collapse; width: 100%; } td, th { border-top: 1px solid #dce2ea; padding: 4px 6px; text-align: left; vertical-align: top; }
ul { margin: 2px 0; padding-left: 18px; } li { margin: 2px 0; } .src { color: #5f6f86; font-size: 9pt; }
.q b { display: block; } .q { margin: 4px 0 8px; }"""


def build():
    total = sum(int(m) * 60 + int(s) for _, _, t, *_ in SLIDES for m, s in [t.split(":")])
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>Presenter notes</title><style>{CSS}</style></head><body>"]
    out.append("<div class='page'><p class='kick'>Presenter notes</p><h1>Build your own LLM, from zero</h1>"
               "<p>How SlingerGPT 1 nano was designed, trained, tuned, tested and shipped. 29 slides in six parts, "
               f"about {round(total / 60)} minutes, then questions.</p>"
               "<p><b>How to use these notes.</b> Each slide has a page: a screenshot, what the audience sees, what to say, "
               "what to click, the facts to have ready with their sources, the line into the next slide and likely questions. "
               "Then grouped questions, a glossary and the sources.</p>"
               "<h3>Set-up</h3><ol><li>Open index.html in Chrome or Edge, full screen (F11), zoom 100%.</li>"
               "<li>Be online if you can: the fonts come from Google Fonts (it falls back to system fonts offline).</li>"
               "<li>Rehearse the interactive slides once: 3, 7, 8, 12, 13, 15, 16, 18, 22, 24, 25, 26.</li>"
               "<li>Press Start over on the trainer (slide 3) before the talk.</li></ol>"
               "<h3>Controls</h3><table><tr><td>\u2192 \u2193 Page Down Space, scroll</td><td>next slide</td></tr>"
               "<tr><td>\u2190 \u2191 Page Up</td><td>previous slide</td></tr><tr><td>G, or click the counter</td><td>slide list; Esc closes</td></tr>"
               "<tr><td>Engineer's note</td><td>bottom bar, on slides with a deeper note</td></tr>"
               "<tr><td>Green dotted link (\u201cslide 16\u201d)</td><td>jumps to the slide that explains a word; a Back button then appears in the bottom bar</td></tr></table>"
               "<h3>Running order</h3><table><tr><th>#</th><th>Slide</th><th>Time</th></tr>")
    for k, (sid, title, t, *_ ) in enumerate(SLIDES, 1):
        out.append(f"<tr><td>{k}</td><td>{E(title)}</td><td>{t}</td></tr>")
    out.append(f"</table><p>Total about {total // 60} minutes {total % 60:02d} seconds.</p></div>")
    for k, (sid, title, t, screen, say, click, facts, nxt, qs) in enumerate(SLIDES, 1):
        out.append(f"<div class='page'><p class='kick'>Slide {k} \u00b7 {t}</p><h2>{E(title)}</h2>")
        out.append(f"<img src='shots/s{k:02d}_{sid}.png' alt=''>")
        out.append(f"<h3>On screen</h3><p>{E(screen)}</p><h3>Say</h3>" + "".join(f"<p>{E(p)}</p>" for p in say))
        if click:
            out.append("<h3>Click</h3><ul>" + "".join(f"<li>{E(c)}</li>" for c in click) + "</ul>")
        if facts:
            out.append("<h3>Facts to have ready</h3><ul>" + "".join(f"<li>{E(f)} <span class='src'>({E(s)})</span></li>" for f, s in facts) + "</ul>")
        if nxt:
            out.append(f"<h3>Into the next slide</h3><p>{E(nxt)}</p>")
        if qs:
            out.append("<h3>Questions it may raise</h3>" + "".join(f"<p class='q'><b>{E(q)}</b>{E(a)}</p>" for q, a in qs))
        out.append("</div>")
    out.append("<div class='page'><h2>Questions and answers</h2>" + "".join(f"<p class='q'><b>{E(q)}</b>{E(a)}</p>" for q, a in QA))
    out.append("<h2>Glossary</h2><table>" + "".join(f"<tr><td><b>{E(a)}</b></td><td>{E(b)}</td></tr>" for a, b in GLOSSARY) + "</table></div>")
    out.append("<div><h2>Sources</h2><ul>" + "".join(f"<li>{E(s)}</li>" for s in SOURCES) + "</ul></div></body></html>")
    (HERE / "notes.html").write_text("".join(out), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE.parent / 'presenter-notes.pdf'}", (HERE / "notes.html").as_uri()], check=True, capture_output=True)
    print("notes:", len(SLIDES), "slides,", f"{total // 60}:{total % 60:02d} total")


if __name__ == "__main__":
    build()
