# Train a tiny GPT, from zero

A presentation for beginners, with a live demo. It's 21 slides (about 40 minutes) on how a language model learns, told through one real model: a 1,022,938-weight GPT in one C++ file (`demo_cpp/tiny_gpt.cpp`, no libraries). Every idea is explained in plain words, with the idea behind its maths worked once on real numbers, a few lines of pseudo code, and a step-by-step animation.

The model learns from public text about Trane and the heating and cooling (HVAC) world it works in: 33 Wikipedia articles, about 816,000 characters (`data/hvac/`). Slide 19 trains a 3 times bigger version (3,222,106 weights) live from inside the deck, and shows what it writes every 100 steps, always starting from the word "Trane".

## Run it on another Windows laptop

You need **Python 3.8 or newer** (for the small local server) and **Chrome or Edge**. No compiler is needed: the programs in `demo_cpp/` are prebuilt for 64-bit Windows and any processor with AVX2. They come with `vcomp140.dll`, Microsoft's redistributable OpenMP runtime, which spreads the work over every core.

1. Double-click `deck_train_tiny_gpt\start_deck.cmd`. The deck opens in your browser. Keep the black window open.
2. Press F11. On **slide 19**, press **Start training**. Its status line must first say "Ready", and **Train on** shows the graphics chip it found. Training runs on that chip (`demo_cpp/tiny_gpt_gpu_3m.exe`, OpenCL, which comes with the graphics driver); switch Train on to Processor to use `tiny_gpt_3m.exe` instead.
3. After the run, the Write box already holds "Trane": press **Write** (or type another start).

On the laptop it was made on (Core Ultra 9 275HX), slide 19's 1,000 steps of the 3M model take 162 s on its Intel graphics chip and 357 s on its processor. The 1M model of the slides takes 64 s and 131 s. To time another laptop's graphics chip, run 50 steps in PowerShell, in `demo_cpp`, and multiply the time by 20:

```powershell
.\tiny_gpt_gpu_3m.exe train ..\data\hvac\trane_hvac.txt 50
```

If `start_deck.cmd` stops with a message, it says what is missing (usually Python 3.8 or newer).

## What is where

| Folder | What it holds |
|---|---|
| `deck_train_tiny_gpt/` | The deck: open `index.html`, or `start_deck.cmd` for live training. It also has the presenter notes (`presenter-notes.pdf`) and the tools that pulled every number from the model. See its README |
| `demo_cpp/` | The model and trainer in one C++ file, a guide (`README.md`), the rehearsals' output (`expected_output.txt`, `expected_output_3m.txt`), a trained model (`tiny_gpt.bin`) and the prebuilt programs |
| `data/hvac/trane_hvac.txt` | The text it learns from: English Wikipedia articles about Trane and HVAC (CC BY-SA 4.0), each credited with its revision in `data/hvac/SOURCES.md`. Every sentence naming another company was removed, and the Trane articles appear 12 times in the part it learns from |

To rebuild the programs from source, you need Microsoft's C++ Build Tools: run `demo_cpp\build.cmd`.
