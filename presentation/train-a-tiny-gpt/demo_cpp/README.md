# Tiny GPT in C++: presenter guide

The presentation that goes with this demo, which can run the training from its own slide 23, is `deck_train_tiny_gpt/` (open it with `start_deck.cmd`).

`tiny_gpt.cpp` is one C++ file that builds a small GPT with 1,020,111 weights and teaches it to write like Charles Dickens, using *A Tale of Two Cities*.

- **No libraries.** Every piece of maths is written out by hand, including the backward pass that PyTorch normally does for you.
- **Fast enough to show live.** On this laptop's processor, 1,000 steps take 2 to 3 minutes (123–126 s when the laptop is cool, 137–146 s when it is warm, 152 s from the deck).

## Before the talk (once)

Run these in PowerShell, inside `demo_cpp`.

1. **Build it.** This makes `tiny_gpt.exe`.
   ```powershell
   cmd /c build.cmd
   ```
2. **Prove the maths is right.** It should end with "All parts agree".
   ```powershell
   .\tiny_gpt.exe check
   ```
3. **Rehearse the training.** This takes 2 to 3 minutes.
   ```powershell
   .\tiny_gpt.exe train ..\data\books\tale.txt 1000
   ```

**Rehearsal = the live show.** The random seeds are fixed. On this laptop, every run ends with bit-for-bit the same weights, prints the same losses and writes the same sample text. This was checked by comparing the saved weights of repeated runs: only the seconds column moves. `expected_output.txt` shows exactly what the audience will see.

## Live: three commands

| Command | Time | What it shows |
|---|---|---|
| `.\tiny_gpt.exe check` | under 1 s | The hand-written maths matches reality (optional) |
| `.\tiny_gpt.exe train ..\data\books\tale.txt 1000` | 2–3 min | It learns, live |
| `.\tiny_gpt.exe write "It was the" 400` | under 1 s | It writes from your start |

## What they will see, and what to say

**1. The opening lines.**
- "771,503 characters, 79 different ones": every different character gets a number. That number is its **token**. The model only ever sees numbers.
- "1,020,111 weights": the model is just a list of a million numbers. Training means finding good values for them.

**2. "What it writes after 0 steps".**
- This is pure noise, because the weights are random.
- The `�` marks are half-characters. Curly quotes take 3 bytes, and the model hasn't learned yet that those bytes come in groups.

**3. The loss table.**
- **Loss** means how surprised the model is by each real next character. Lower is better.
- The first number to point at is 4.37: guessing blindly among 79 characters.
- From the rehearsal: 2.46 after 100 steps, 1.87 after 500, 1.63 after 1,000.
- The two columns are text it learns from and text it never saw. They stay equal, so it is learning patterns, not memorising the book.

**4. The writing samples.** Every 100 steps the run writes 200 characters. Point at how it improves (real quotes from the rehearsal):

| After | It writes |
|---|---|
| 100 steps | fragments, but spaces, line breaks and quote marks in place, and a few short words ("What", "he", "the") |
| 300 steps | more words spelled right: "of", "to", "in", "sun", "the" |
| 600 steps | runs of real words: "and he can to be", "the Miss", "there to his" |
| 900 steps | speech the way Dickens ends it: a closing quote, then "said Mar…" |
| 1,000 steps | Dickens's rhythm with made-up words: "in the nothing about to his brought the" |

**5. `write`.**
- You give it a start, and it keeps picking a likely next character.
- **Temperature** (the last number, default 0.8): lower is safer and more repetitive, higher is wilder.
  ```powershell
  .\tiny_gpt.exe write "It was the" 400 0.5
  ```
  ```powershell
  .\tiny_gpt.exe write "It was the" 400 1.2
  ```

## On the graphics chip

`tiny_gpt_gpu.exe` is the same model, trained on the laptop's graphics chip. It includes `tiny_gpt.cpp` and moves only the forward pass, the backward pass, clipping and AdamW onto the chip, as small OpenCL programs that the graphics driver compiles when it starts. Nothing extra needs installing.

```powershell
.\tiny_gpt_gpu.exe check
```
```powershell
.\tiny_gpt_gpu.exe train ..\data\books\tale.txt 1000
```

- **`check`** compares every gradient with the processor version on the same numbers. It should end with "The graphics chip agrees with the processor".
- **Speed:** on the Intel graphics chip of the laptop it was built on (64 units, 1.9 GHz), 1,000 steps took 64 s, against 138 s on its processor.
- **Same output:** the whole output matched `expected_output.txt` character for character, apart from the seconds.
- **The deck uses it automatically:** slide 23's Start uses the graphics chip whenever it finds one, and you can switch to the processor there.
- **Picking a chip:** `$env:TINY_GPT_DEVICE = "NVIDIA"` (any part of a chip's name) chooses another graphics chip; `.\tiny_gpt_gpu.exe device` shows which one it will use.

## The live demo's bigger model (3M)

Slide 23 trains a 3 times bigger version of the same model: 4 layers, 8 heads and width 256, for **3,216,463 weights**. `build.cmd` makes `tiny_gpt_3m.exe` and `tiny_gpt_gpu_3m.exe` from `tiny_gpt.cpp` with only those three sizes changed. It creates the two changed sources, builds them, then deletes them, so `tiny_gpt.cpp` stays the file to read.

```powershell
.\tiny_gpt_gpu_3m.exe train ..\data\books\tale.txt 1000
```

- **Speed:** 1,000 steps take 155 s on the Intel graphics chip of the laptop it was built on, and 423 s on that laptop's processor.
- **Result:** the loss ends at 1.45 / 1.48, against 1.63 / 1.63 for the 1M model.
- **Rehearsal:** `expected_output_3m.txt`. The graphics chip and the processor give identical output, apart from the seconds.

## Words to define on the way

| Word | Plain meaning |
|---|---|
| Token | A number standing for one character |
| Weight | One of the model's million adjustable numbers |
| Step | One round of guess, measure the loss, nudge every weight. Each step reads 32 snippets of 64 characters |
| Forward pass | Running the model: characters in, a score for every possible next character out |
| Backward pass | Working backwards to find, for every weight, which way to nudge it to lower the loss (its **gradient**) |
| Learning rate | How big each nudge is. It ramps up over 100 steps, then eases down |
| AdamW | The nudging rule. Weights with steady gradients move confidently, jumpy ones move carefully |
| Attention | Each character looks back at the earlier ones and takes what it needs. It may never look ahead |
| Feed-forward | Each character, on its own, works on what it gathered |
| LayerNorm | Keeps the numbers at a steady size, so nothing blows up |

## Map of the code

The sections are numbered, so you can scroll through them in order.

| Section | What it holds |
|---|---|
| 1 | All the settings: 5 layers, 4 heads, width 128, looks back 64 characters |
| 2 | Book → numbers |
| 3 | The weights: one long list, with a name for each part |
| 4 | The building blocks, each with a forward half and a backward half |
| 5 | Forward pass |
| 6 | Backward pass, walking the forward pass in reverse |
| 7 | AdamW, gradient clipping, learning-rate schedule |
| 8 | Writing |
| 9 | Save and load (`tiny_gpt.bin`, saved every 50 steps, so Ctrl+C still leaves a usable model) |
| 10 | The training loop. The heart of it is 3 lines: guess, blame, nudge |
| 11 | The check |
| 12 | Main |

**The weight count, as a sum:**
- 79 × 128 (letters table)
- \+ 64 × 128 (positions table)
- \+ 5 × 198,272 (layers)
- \+ 256 (last LayerNorm)
- \+ 128 × 79 + 79 (output)
- = 1,020,111

## Things you can change live

- **Steps.** 300 steps take about 40 s; 3,000 take about 6–7 min.
- **Another text.** Any `.txt` file works:
  ```powershell
  .\tiny_gpt.exe train path\to\your\book.txt 1000
  ```
- **Model size.** Edit section 1, then rebuild with `cmd /c build.cmd`.

## If something goes wrong

| Problem | Fix |
|---|---|
| "can't open ..." | Check the path to the book |
| "no trained model" | Run `train` first. It saves `tiny_gpt.bin` in this folder |
| Garbled quotes in the console | Use Windows Terminal (the default on Windows 11) |
| Much slower than 3 minutes | Plug the laptop in and close heavy programs. It uses every processor core |
