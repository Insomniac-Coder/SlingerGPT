# Train a tiny GPT, from zero

A step-by-step presentation for beginners on how a language model learns, told through one real model: the 1,020,111-weight GPT in `demo_cpp/tiny_gpt.cpp`, which learns to write like Charles Dickens from *A Tale of Two Cities* in about 2 minutes on a laptop processor.

It has **25 slides in six parts** and runs about 35 minutes, including a live training run:

1. **The idea:** a model guesses the next character, and training is guess, measure, nudge, repeat.
2. **Text to numbers:** tokens, and snippets with their answers.
3. **The model:** the tables, the weighted sum, LayerNorm, attention, heads, feed-forward, and scores to probabilities.
4. **Measuring how wrong:** the loss.
5. **Learning:** the gradient, the backward pass, the check, and AdamW.
6. **The run:** one step, the loss curve, what it writes, temperature, the live demo, and the road to big models.

The deck uses the same engine and look as *The Next Word Is Ours* and *Build your own LLM*.

## The running example

One example runs through the whole deck: **"It was the best of tim" → "e"**.
- Before training, the model gives "e" 0.9%.
- After training, it gives "e" 86%, its top guess.

Every number on the slides is real. Each comes from the demo's own code and model, through `tools/`.

## Opening and using it

**To present, double-click `start_deck.cmd`.** It starts a small server on this computer only (`serve.py`, port 8790) and opens the deck in your browser. Keep its window open while you present. Then:
- Press F11 for full screen.
- On **slide 23**, press **Start training**. The laptop trains a 3 times bigger version of the slides' model (3,216,463 weights) for 1,000 steps. By default it runs on the graphics chip (`demo_cpp/tiny_gpt_gpu_3m.exe`, 155 s on the laptop it was built on). Set **Train on** to Processor to use `demo_cpp/tiny_gpt_3m.exe` instead (about 7 minutes there). The slide shows:
  - the step, the time and the loss as they're printed;
  - a loss chart that fills in;
  - what the model writes after 0, 100, 200 … 1,000 steps, typed out as it's produced.
- After the run, type a start and press **Write** to have the model you just trained continue it.

You can also double-click `index.html`. That needs nothing installed, but slide 23 can then only replay the recorded rehearsal. The fonts come from Google Fonts when you're online, and fall back to system fonts offline.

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
| `start_deck.cmd`, `serve.py` | Open the deck with live training. `serve.py` serves the deck and, when slide 23 asks, runs `tiny_gpt_gpu.exe` or `tiny_gpt.exe` in `live_run/` and streams its output to the slide. It only listens on this computer and only runs those two programs |
| `index.html` | The deck. It's built by `tools/assemble.py` from `tools/head.html`, `parts/p1.html`, `p2.html`, `p3.html` and `tools/tail.html` |
| `parts/p*.css`, `parts/p*.js` | Each part's own styles and live widgets (`p3_live.*` is slide 23's live training) |
| `styles.css`, `llm.css`, `app.js` | The engine and look, copied from the earlier decks |
| `presenter-notes.pdf` | One page per slide: screenshot, what to say, what to click, facts with sources, and likely questions. Then a set-up checklist, a glossary and the sources. Rebuild it with `notes/shoot.sh`, then `python -P notes/make_notes.py` |
| `tools/numbers.cpp`, `tools/line.cpp` | Pull every number out of the demo. They include `tiny_gpt.cpp` itself and use the saved model. `numbers.cpp` also replays the 1,000 steps for the curves |

The live demo itself, with its commands and what to expect, is in `demo_cpp/README.md`.
