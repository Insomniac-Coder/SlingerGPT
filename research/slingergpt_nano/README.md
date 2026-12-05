# SlingerGPT 1 nano (December 2026)

A snapshot of the working files behind SlingerGPT 1 nano, the 201.5M-weight model that now runs on the chat page and
in the phone app. It is laid out as the project's own folder (the chat server at the top, `research/` under it), so
the commands in the notes run from here. Pico's, the 492M's and the 4+11 files elsewhere in this repository are
untouched.

## The model

| Part | Value |
|---|---|
| Layers x width | 22 x 768; the first and last in 16-bit, the 20 middle ones stored in 4-bit NVFP4 (each layer its own weights) |
| Attention | 12 heads x 64, QK-norm, RoPE; layers 2, 4, ..., 22 read the whole 2,048-piece chat, the others the last 512; a learned "look at nothing" sink |
| Feed-forward | SwiGLU, 1,984 wide |
| Lookup memory | an Engram read once at layer 2: 69,203 slots x 4 hashes x 64, keyed on the last two and three word pieces |
| Word pieces | 16,384 (byte-level BPE, digits one by one), shared with the output |
| Training | 30B word pieces on 8 x RTX 5090 (3-4 December), then a chat fine-tune; the 3,000-step chat copy was kept after a hand review of 529 replies |
| Shipped as | one 200 MB NVFP4 file (`research/nano/export_nvfp4.py`) for the chat page and the phone |

## Running it

`research/nano/nano_engine.py` is the reply engine: plain PyTorch, nothing from the training code, on a graphics card
(16-bit, one new piece recorded as a CUDA graph) or on a plain processor (32-bit). It keeps each chat's keys and
values so a new piece costs one piece's maths. 5 December work:

- **Speed on a processor** (one Intel E core, the size of a small cloud server): 23-24 pieces a second in a short
  chat, 20 after a 1,433-piece chat; reading that chat takes 7.4 s (10.2 s before). Each 512-window layer reads only
  its window, long texts are read 256 pieces at a time, and attention takes one exponential instead of two. On the
  processor the replies are word for word the same as before (34 of 34, and a 200-piece reply after a long chat).
- **Several people:** `chats=N` keeps N people's caches (277 MB each) and continues the one that already holds the
  chat, so switching between people no longer re-reads their chats (three people taking turns: 19.9 s of waiting
  before replies became 2.2 s, the same 15 replies).
- **Being tested (not yet on the chat page):** `maths8=True` runs the 80 middle matrices through ONNX Runtime's
  8-bit kernel (the 4-bit weights fit 8 bits exactly; each piece's inputs are rounded to 8 bits in blocks of 16):
  38 pieces a second on one E core instead of 23-24, quality check running. `scores_many` writes several people's
  next pieces in one step (the weights are read once; each piece reads only its own chat), speed not yet measured.

`chat_server.py` (the chat page's server) runs nano with 4 chats kept and cuts a long chat in whole 500-piece
chunks of its oldest messages once it would pass the 2,048-piece window (the System line stays); without the cut,
every new piece re-read the whole window. Check: `work/scratch/test_trim.py`.

## Start with

| File | What it is |
|---|---|
| `research/nano/PLAN.md` | the design and the training plan (owner's yes, 2 December) |
| `research/nano/FINDINGS_FOR_500M.md` | what the nano run taught for the next, larger model: servers, setup, fixes, speeds, commands |
| `research/nano/TRAINING_NOTES.md`, `TEXT_NOTES.md` | the training run and the training text |
| `research/nano/RESUME.md` | the running notes, newest at the bottom (chat fine-tunes, the hand review, the 5 December speed work) |
| `research/nano/train_nano.py`, `prepare_nano.py` | pre-training and its text (`download_nano*.tsv`: the download lists) |
| `research/nano/finetune_nano.py` | the chat fine-tune and its practice sets |
| `research/nano/export_nvfp4.py`, `nano_engine.py` | the 200 MB file and the reply engine |
| `research/nano/eval_nano.py`, `fact_test.py`, `chat_suite_nano.py`, `chat_report.py` | the checks: held-out text, the 117-fact quiz, the 420-reply chat test |
| `research/nano/eval/` | the checks' results and every candidate's replies |
| `research/nls/mech/loopslot5.py` | the model as trained (with `base.py`, `loopslot.py`, `replicas.py`) |
| `research/*.py` | the shared code nano's files import, as of 5 December |
| `work/scratch/` | the run scripts (`nano_*.sh`) and the 5 December tests (`core_speed.py`, `test_trim.py`, `q8/`) |
| `research/nano/vast_*.sh`, `nebius_ctl.py`, `server_setup.sh` | renting and setting up the training servers |

Not included: trained models, training text, run logs. Server credentials were kept in a `secrets.txt` that is not
part of this repository; the notes name it but never its contents.
