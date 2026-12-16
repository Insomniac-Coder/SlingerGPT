# Tiny GPT in C++: presenter guide

The presentation that goes with this demo, which can run the training from its own slide 19, is `deck_train_tiny_gpt/` (open it with `start_deck.cmd`).

`tiny_gpt.cpp` is one C++ file that builds a small GPT with 1,022,938 weights and teaches it to write like public text about Trane and HVAC: `data/hvac/trane_hvac.txt`, built from 33 Wikipedia articles, with every sentence that names another company removed (sources and licence in `data/hvac/SOURCES.md`).

- **No libraries.** Every piece of maths is written out by hand, including the backward pass that PyTorch normally does for you.
- **Fast enough to show live.** On this laptop's processor, 1,000 steps take just over 2 minutes (131 s in the rehearsal), and 64 s on its graphics chip.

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
   .\tiny_gpt.exe train ..\data\hvac\trane_hvac.txt 1000
   ```

**Rehearsal = the live show.** The random seeds are fixed. On this laptop, every run ends with bit-for-bit the same weights, prints the same losses and writes the same sample text. This was checked by comparing the saved weights of repeated runs: only the seconds column moves. `expected_output.txt` shows exactly what the audience will see.

## Live: three commands

| Command | Time | What it shows |
|---|---|---|
| `.\tiny_gpt.exe check` | under 1 s | The hand-written maths matches reality (optional) |
| `.\tiny_gpt.exe train ..\data\hvac\trane_hvac.txt 1000` | just over 2 min | It learns, live |
| `.\tiny_gpt.exe write "Trane" 400` | under 1 s | It writes from your start |

## What they will see, and what to say

**1. The opening lines.**
- "816,082 characters, 90 different ones": every different character gets a number. That number is its **token**. The model only ever sees numbers.
- "1,022,938 weights": the model is just a list of a million numbers. Training means finding good values for them.

**2. "What it writes after 0 steps".**
- This is pure noise, because the weights are random: every one of the 90 characters is about equally likely.

**3. The loss table.**
- **Loss** means how surprised the model is by each real next character. Lower is better.
- The first number to point at is 4.50: guessing blindly among 90 characters.
- From the rehearsal (text it learns from / never saw): 2.68 / 2.51 after 100 steps, 1.89 / 1.86 after 500, 1.54 / 1.59 after 1,000.
- The two columns are text it learns from and text it never saw. They stay close: it is learning patterns of HVAC writing, not memorising. The small gap at the end comes partly from the Trane articles appearing 12 times in the learning part, and from the test part being other HVAC topics.

**4. The writing samples.** Every 100 steps the run writes 200 characters. Point at how it improves (real quotes from the rehearsal):

| After | It writes |
|---|---|
| 100 steps | fragments after "Trane", with spaces in place and a few short words ("he", "at", "is") |
| 300 steps | more real words: "the", "in", "is", "that", "to" |
| 500 steps | HVAC words: "heat", "the refrigeration" |
| 700 steps | "Trane, Trane, and … James the Trane", "air", "cooling" |
| 900 steps | "In compressors …", "for cool …", "in systems. The compressor" |
| 1,000 steps | "Trane. The … company some of compressors are …", "heating", "refrigeratio…" |

Every sample starts from "Trane" (the text's first 5 characters) and is written at temperature 0.6, with the writing seed 61.

**5. `write`.**
- You give it a start, and it keeps picking a likely next character.
- **Temperature** (the last number, default 0.6): lower is safer and more repetitive, higher is wilder.
  ```powershell
  .\tiny_gpt.exe write "Trane" 400 0.5
  ```
  ```powershell
  .\tiny_gpt.exe write "Trane" 400 1.2
  ```

## On the graphics chip

`tiny_gpt_gpu.exe` is the same model, trained on the laptop's graphics chip. It includes `tiny_gpt.cpp` and moves only the forward pass, the backward pass, clipping and AdamW onto the chip, as small OpenCL programs that the graphics driver compiles when it starts. Nothing extra needs installing.

```powershell
.\tiny_gpt_gpu.exe check
```
```powershell
.\tiny_gpt_gpu.exe train ..\data\hvac\trane_hvac.txt 1000
```

- **`check`** compares every gradient with the processor version on the same numbers. It should end with "The graphics chip agrees with the processor".
- **Speed:** on the Intel graphics chip of the laptop it was built on (64 units, 1.9 GHz), 1,000 steps took 64 s, against 131 s on its processor.
- **Same output:** the whole output matched `expected_output.txt` character for character, apart from the seconds.
- **The deck uses it automatically:** slide 19's Start uses the graphics chip whenever it finds one, and you can switch to the processor there.
- **Picking a chip:** `$env:TINY_GPT_DEVICE = "NVIDIA"` (any part of a chip's name) chooses another graphics chip; `.\tiny_gpt_gpu.exe device` shows which one it will use.

## The live demo's bigger model (3M)

Slide 19 trains a 3 times bigger version of the same model: 4 layers, 8 heads and width 256, for **3,222,106 weights**. `build.cmd` makes `tiny_gpt_3m.exe` and `tiny_gpt_gpu_3m.exe` from `tiny_gpt.cpp` with only those three sizes changed. It creates the two changed sources, builds them, then deletes them, so `tiny_gpt.cpp` stays the file to read.

```powershell
.\tiny_gpt_gpu_3m.exe train ..\data\hvac\trane_hvac.txt 1000
```

- **Speed:** 1,000 steps take 162 s on the Intel graphics chip of the laptop it was built on, and 357 s on that laptop's processor.
- **Result:** the loss ends at 1.22 / 1.42 (learns from / never saw), against 1.54 / 1.59 for the 1M model. Its samples by step 900: "Trane's refrigeration compressors are air conditioning storage …"; at 1,000: "Trane. The chiller which the contack to the heat pump is …".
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
| 2 | Text → numbers |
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
- 90 × 128 (letters table)
- \+ 64 × 128 (positions table)
- \+ 5 × 198,272 (layers)
- \+ 256 (last LayerNorm)
- \+ 128 × 90 + 90 (output)
- = 1,022,938

## Things you can change live

- **Steps.** 300 steps take about 40 s; 3,000 take about 6–7 min.
- **Another text.** Any `.txt` file works:
  ```powershell
  .\tiny_gpt.exe train path\to\your\text.txt 1000
  ```
- **Model size.** Edit section 1, then rebuild with `cmd /c build.cmd`.

## If something goes wrong

| Problem | Fix |
|---|---|
| "can't open ..." | Check the path to the text file |
| "no trained model" | Run `train` first. It saves `tiny_gpt.bin` in this folder |
| Garbled quotes in the console | Use Windows Terminal (the default on Windows 11) |
| Much slower than 3 minutes | Plug the laptop in and close heavy programs. It uses every processor core |
