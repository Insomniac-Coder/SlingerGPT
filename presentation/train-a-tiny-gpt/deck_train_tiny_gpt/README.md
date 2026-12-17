# Train a tiny GPT, from zero

A step-by-step presentation for beginners on how a language model learns, told through one real model: the 1,022,938-weight GPT in `demo_cpp/tiny_gpt.cpp`, which learns to write like public text about Trane and HVAC (33 Wikipedia articles, `data/hvac/`) in just over 2 minutes on a laptop processor.

It has **22 slides in six parts** and runs about 42 minutes, including a live training run. It is written for people who have never trained a model: every idea is said in plain words, with the idea behind its maths worked once on real numbers, a few lines of pseudo code instead of C++, and a step-by-step animation you can play, pause and step through.

1. **The idea:** a model guesses the next character, and training is guess, measure, blame, nudge, repeat.
2. **Text to numbers:** tokens, and snippets whose answers are the next character.
3. **The model:** one character's trip through it (slide 5), then one slide per stop, told as one story that follows the last “e” of “Trane Technologie” until it says “s”: the start numbers, the tidy-up, the weighted sum, look back (matching, then shares and the mix), think, repeating 5 times, and the score. A small map at the top of each slide shows where on the trip it is.
4. **Probabilities and loss:** 90 scores become probabilities, and the loss measures the surprise.
5. **Learning:** the gradient, the backward pass and the nudge (AdamW).
6. **The run:** one step and the loss curve, writing with a temperature, the live demo, and the road to big models.

The deck uses the same engine and look as *The Next Word Is Ours* and *Build your own LLM*.

## The running example

One example runs through the whole deck: **"Trane Technologie" → "s"**.
- Before training, the model gives "s" 1.0% (rank 51 of 90).
- After training, it gives "s" 90%, its top guess: it has learned the company name.

Every number on the slides is real. Each comes from the demo's own code and model, through `tools/`.

## The training text

`data/hvac/trane_hvac.txt` (816,082 characters, 90 different ones, plain ASCII) is built from 33 English Wikipedia articles about Trane and HVAC, used under CC BY-SA 4.0 and credited with their revision ids in `data/hvac/SOURCES.md`. Every sentence that names another company was removed. The Trane articles appear 12 times in the first 90% (the part it learns from), so the model sees Trane more often; the last 10% (the test part) is 4 other HVAC articles it never trains on. Every 100 steps the run writes 200 characters starting from "Trane" (the text's first 5 characters) at temperature 0.6, so each sample names the company.

## Opening and using it

**To present, double-click `start_deck.cmd`.** It starts a small server on this computer only (`serve.py`, port 8790) and opens the deck in your browser. Keep its window open while you present. Then:
- Press F11 for full screen.
- On **slide 20**, press **Start training**. The laptop trains a 3 times bigger version of the slides' model (3,222,106 weights) for 1,000 steps. By default it runs on the graphics chip (`demo_cpp/tiny_gpt_gpu_3m.exe`, 162 s on the laptop it was built on). Set **Train on** to Processor to use `demo_cpp/tiny_gpt_3m.exe` instead (about 7 minutes there). The slide shows:
  - the step, the time and the loss as they're printed;
  - a loss chart that fills in;
  - what the model writes after 0, 100, 200 … 1,000 steps, typed out as it's produced.
- After the run, type a start and press **Write** to have the model you just trained continue it.

You can also double-click `index.html`. That needs nothing installed, but slide 20 can then only replay the recorded rehearsal. The fonts come from Google Fonts when you're online, and fall back to system fonts offline.

| Control | What it does |
|---|---|
| Arrow keys, Page Up/Down, Space, mouse wheel, swipe | Move one slide |
| Home / End | Jump to the first / last slide |
| **G**, or click the slide counter | Open the slide list |
| **Engineer's note** (bottom bar) | Show the deeper technical version of the slide |
| Green "slide N" link | Jump to the slide that defines a word; a Back button appears |

On a phone, the slides scroll as one page.

## Files

| File | What it is |
|---|---|
| `start_deck.cmd`, `serve.py` | Open the deck with live training. `serve.py` serves the deck and, when slide 20 asks, runs `tiny_gpt_gpu_3m.exe` or `tiny_gpt_3m.exe` in `live_run/` and streams its output to the slide. It only listens on this computer and only runs the demo's own programs. Each Write is checked against a short list of words that read badly in Hindi and written again if one appears |
| `index.html` | The deck. It's built by `tools/assemble.py` from `tools/head.html`, `parts/p1.html`, `p2.html`, `p3.html` and `tools/tail.html` |
| `parts/p*.css`, `parts/p*.js` | Each part's own styles and live widgets (`p3_live.*` is slide 20's live training) |
| `styles.css`, `llm.css`, `app.js` | The engine and look, copied from the earlier decks, plus this deck's shared teaching pieces (the trip map, the pseudo-code box and the step-by-step animation player, marked BUILD:teach) |
| `presenter-notes.pdf` | One page per slide: screenshot, what to say, what to click, facts with sources, and likely questions. Then a set-up checklist, a glossary and the sources. Rebuild it with `notes/shoot.sh`, then `python -P notes/make_notes.py`. `tools/measure.sh` checks that every slide fits the screen |
| `tools/numbers.cpp`, `tools/line.cpp` | Pull every number out of the demo. They include `tiny_gpt.cpp` itself and use the saved model. `numbers.cpp` also replays the 1,000 steps for the curves |

The live demo itself, with its commands and what to expect, is in `demo_cpp/README.md`.
