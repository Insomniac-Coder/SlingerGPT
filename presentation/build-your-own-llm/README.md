# Build your own LLM, from zero

An interactive slide deck that teaches how to make a language model, told through one real model:
**SlingerGPT 1 nano**, 201.5 million weights, trained from scratch, chat-tuned and served on a chat page.
**29 slides in six parts, about 40 minutes**, then questions.

1. **Foundations**: what an LLM is, how it learns (a tiny model you can train step by step), the eight-step recipe.
2. **The data**: picking 30 billion tokens, the eight cleaning rules, the 16,384-token list.
3. **Designing the model**: the layers, attention, the middle part, the Engram lookup memory, how bits work, what
   4-bit costs, and how every choice was tested on 50M models first.
4. **Pretraining**: hardware, learning rate and decay, the 13.2-hour run on 8 × RTX 5090, its curve, what went wrong.
5. **Chat tuning**: the learning-rate lesson, practice data, fourteen versions, hard lessons, blending, LoRA and other tools.
6. **Results and shipping**: benchmarks against seven public models, serving on a $0.075-an-hour card, ten rules.

## Open it

Open `index.html` in Chrome or Edge, full screen (F11). Double-clicking works: no build step, no dependencies.
Fonts come from Google Fonts when online and fall back to system fonts offline.

- One scroll, one arrow key, Page Up/Down or a swipe moves one slide; Home and End jump to the ends.
- **G** (or clicking the slide counter) opens the slide list. The bottom bar shows the six parts.
- On slides with a technical deep-dive, an **Engineer's note** button appears in the bottom bar.
- Words are defined on the slide where they first appear; green dotted links (“slide 16”) jump to the slide that
  explains a word, and a **Back** button in the bottom bar returns.
- Twelve slides are interactive: the tiny trainer, token splits, the model stack, bit formats, 4-bit rounding,
  a memory calculator, the learning-rate schedule, the training curve, the version timeline, the blend slider,
  a LoRA size calculator and the benchmark chart.

`presenter-notes.pdf` has a page per slide: a screenshot, what is on screen, what to say, what to click, the facts
behind it with their sources, the line into the next slide and likely questions; then questions and answers, a
glossary and sources.

## Where the numbers come from

Every number about nano comes from the project's own records (the notes and logs in `research/slingergpt_nano/`),
and the benchmarks from one scoring file run on every model on 9 Dec 2026. Estimates, rules of thumb, general facts
(LoRA, QLoRA, DPO, model merging, bit formats) and illustrations are marked as such on the slides and cite their
sources. Every claim was checked against those sources before publishing.

## Rebuilding the notes

`notes/shoot.sh` screenshots every slide into `notes/shots/` (Git Bash, Chrome), then
`python -P notes/make_notes.py` writes `notes/notes.html` and prints it to `presenter-notes.pdf`.

The slide framework (navigation, slide list, styles in `styles.css`) comes from an earlier deck, *The Next Word Is
Ours*; `llm.css` and the demos in `app.js` are this deck's own.
