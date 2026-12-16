# Train a tiny GPT, from zero

A presentation for beginners, with a live demo. It's 25 slides (about 40 minutes) on how a language model learns, told through one real model: a 1,020,111-weight GPT in one C++ file (`demo_cpp/tiny_gpt.cpp`, no libraries). The model learns to write like Charles Dickens from *A Tale of Two Cities* on a laptop processor. Slide 23 trains a 3 times bigger version (3,216,463 weights) live from inside the deck, and shows what it writes every 100 steps.

## Run it on another Windows laptop

You need **Python 3.8 or newer** (for the small local server) and **Chrome or Edge**. No compiler is needed: `demo_cpp/tiny_gpt.exe` is prebuilt for 64-bit Windows and any processor with AVX2. It comes with `vcomp140.dll`, Microsoft's redistributable OpenMP runtime, which spreads the work over every core.

1. Double-click `deck_train_tiny_gpt\start_deck.cmd`. The deck opens in your browser. Keep the black window open.
2. Press F11. On **slide 23**, press **Start training**. Its status line must first say "Ready", and **Train on** shows the graphics chip it found. Training runs on that chip (`demo_cpp/tiny_gpt_gpu_3m.exe`, OpenCL, which comes with the graphics driver); switch Train on to Processor to use `tiny_gpt_3m.exe` instead.
3. After the run, type a start in the Write box and press **Write**.

To measure this laptop's speed first, run 50 steps in PowerShell, in `demo_cpp`, and multiply the time by 20:

```powershell
.\tiny_gpt.exe train ..\data\books\tale.txt 50
```

On the laptop it was made on (Core Ultra 9 275HX), slide 23's 1,000 steps of the 3M model take 155 s on its Intel graphics chip and 423 s on its processor. The 1M model of the slides takes 64 s and 138 s. To time a laptop's graphics chip, run 50 steps in `demo_cpp` and multiply the time by 20:

```powershell
.\tiny_gpt_gpu_3m.exe train ..\data\books\tale.txt 50
```

If `start_deck.cmd` stops with a message, it says what is missing (usually Python 3.8 or newer).

## What is where

| Folder | What it holds |
|---|---|
| `deck_train_tiny_gpt/` | The deck: open `index.html`, or `start_deck.cmd` for live training. It also has the presenter notes (`presenter-notes.pdf`) and the tools that pulled every number from the model. See its README |
| `demo_cpp/` | The model and trainer in one C++ file, a guide (`README.md`), the rehearsal's output (`expected_output.txt`), a trained model (`tiny_gpt.bin`) and the prebuilt program |
| `data/books/tale.txt` | The book it learns from: Charles Dickens, *A Tale of Two Cities* (1859, public domain) |

To rebuild the program from source, you need Microsoft's C++ Build Tools: run `demo_cpp\build.cmd`.
