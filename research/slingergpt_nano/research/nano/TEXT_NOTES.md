# SlingerGPT nano: the text side (2 Dec 2026, text helper)

The plan is research/nano/PLAN.md: 15B pieces trained, prepared x 1.25 = 18.75B, the 500M mix (main 90% / anneal
10%), chats as `User:` / `Assistant:` lines, plus the owner's "Text decisions" of 2 Dec ~20:15 (section below). The
pipeline is research/prepare_150m.py's, with the same rules. New: the size, the folders, the use of many cores, and the
owner's decisions.

## Files

| File | What |
|---|---|
| `data/nano/tokenizer.json` | the 16,384-piece list (fixed: copy it to the server, never retrain it there) |
| `data/nano/tokenizer_sample.json` | what the list was trained on (MB, documents and seconds per source) |
| `research/nano/prepare_nano.py` | the nano's commands (check, tests, sample, tokenizer, cut, passes) and the owner's text decisions; folders from NANO_RAW / NANO_OUT, size from NANO_TRAINED |
| `research/prepare_150m.py` | changed, its defaults, rules and output unchanged (see below); backup of the old version: work/scratch/backup_prepare150_nano/ |
| `research/nano/hf_pick_nano.js` | makes the download list from Hugging Face's public listing, plus the pinned documentation files (laptop; node) |
| `research/nano/download_nano.tsv` | the list: 291 files, 152.8 GB (URL, path under NANO_RAW, exact bytes) |
| `research/nano/download_nano.sh` | the server's downloader (bash + curl; resumable, size-checked, JOBS at a time, HF_TOKEN optional and sent to Hugging Face only) |
| `work/scratch/tools/measure_yield_nano.py` | pieces per GB of downloaded file, per source (sizes the list) |
| `work/scratch/tools/compare_cut_nano.py` | the parallel cut against the old serial one on the same slice (byte comparison) |
| `work/scratch/tools/read_nano_slice.py` | decodes documents of every source from the piece files, to read |

## The word-piece list (done on the laptop, 2 Dec 18:52-18:55)

`python -P research/nano/prepare_nano.py tokenizer`, exactly as prepare_150m.py's `tokenizer()`. It uses byte-level
BPE with 16,384 pieces, every digit its own piece, `<|endoftext|>` = 0 plus `<|reserved_1..15|>` (16 reserved). It was
trained on 1,000 MB of cleaned text in data_mix's tokenizer shares, each document capped at 20,000 letters, from
data/raw150, raw128 and raw_slinger (FineWeb-Edu: the 97M's sample-10BT copy). Every source reached its wanted MB:

fineweb 105, fineweb_best 105, dclm 70, dclm_best 70, cosmopedia 70, stack_python 80, stack_other 100, stack_html 10,
kaggle 10, se_tech 40, docs 10, ew_cs 30, finemath4 40, finemath3 20, se_math 20, worked 20, finewiki 65, simplewiki 15,
gutenberg 20, doab 20, arxiv_abs 15, pes2o 15, smoltalk 20, ultrachat 10, soda 10, wildchat 10 (MB). These are
prepare_150m's TOKENIZER_SHARE. se_other, opencoder, pdf_cs and infiwebmath3 have no share there, as before. The list
was made before the owner's text decisions. It is kept, because it is fixed for the server. The decisions change a
few hundredths of the mix.

Checks: the round trip on prose, chat, code and digits passed, and every digit is one piece. Letters per piece on the
slice were prose 3.5-4.1, Cosmopedia 4.6, code 2.8-3.2 and maths 2.4-3.2.

## Changes to research/prepare_150m.py (its defaults, rules and output unchanged)

- Every folder is a module global that prepare_nano.py sets: `TESTS` (None means `OUT.parent / "p150_tests"`, so
  check_decontam150.py still works), `PICO` (the 97M's held-out files) and `NAME`. The FineMath 4+ folder used to be
  bound at import; it is now looked up when read.
- `_fineweb` reads both layouts: int_score as a column (the 97M's sample-10BT) or inside `metadata` (SmolLM-Corpus
  fineweb-edu-dedup, which is what the server downloads).
- **Bug fixed: WildChat crashed the tokenizer run on Windows** (pyarrow needs a time-zone database for its nested
  timestamps). `parquet_rows` now takes the zone off nested timestamps first. No rule reads them.
- `clean()` is split into the generator and `finish()` (one document). `_worked()` reads its six collections through
  `WORKED_SETS`, in the same order. `_docs()` takes an optional LibreTexts rule. The "questions" decontamination flag
  also covers names starting with `worked`. `tokenizer()` also writes tokenizer_sample.json.
- **`cut` is parallel.** The main process reads each source (its files, its own filters, the format). Batches of 256
  documents (or 8 MB) go to a pool of "spawn" worker processes, which apply the rest of the rules, decontaminate, take
  the digest and the held-out hash, and cut into pieces. The main process takes the results back in order, drops
  copies (first copy kept, data_mix's priority order) and writes. The default is all cores - 2 workers. `--docs N` is
  the trial limit. The manifest records seconds per source.
- **Proof that the 150M's output is unchanged:**
  - The parallel cut is byte-identical to the reviewed serial cut on a 2,000-document slice of all 30 sources
    (compare_cut_nano.py).
  - After the owner-decision refactor, the 150M's `_worked()` and `_docs()` give the same documents as the reviewed
    copy (1,721,584 and 5,403 documents, same SHA-256).
  - `prepare_150m.py check` and check_decontam150.py pass.

## The owner's text decisions (PLAN.md "Text decisions", implemented in prepare_nano.py)

1. **pdf_cs dropped; its share goes to ew_cs.** pdf_cs is out of SOURCES and the shares, and ew_cs needs 521M (was
   373M). The download list has no FinePDFs. Essential-Web goes from 9 to 13 files (2.5 GB, about 727M pieces at the
   measured 291M per GB, which is need x 1.4).
2. **worked in six equal parts.** The six collections are cut as their own sources (`worked_gsm8k`, `worked_orca`,
   `worked_metamath`, `worked_tinygsm`, `worked_omi2`, `worked_numina`), in that order (smallest expected supply first)
   and in worked's place in the priority order.
   - Each set needs (what worked still needs) / (sets left), where "still needs" is worked's total less what the sets
     before it gave (read from the manifest). A set smaller than its part is therefore taken whole, and the rest is
     shared evenly by the sets after it.
   - After cut, their manifest shares are set in proportion to the pieces each gave, so training reads them equally
     too (equal passes).
   - Tested with a small target (12M in all, 2M per set): GSM8K gave all it has (1.26M), and the other five got
     2.09-2.20M each against a need of about 2.14M.
   - Expected on the server (supply measured on the laptop; NuminaMath has 5 files there): **GSM8K train ~1.2M (all of
     it), Orca-Math ~51M (all of it), MetaMathQA, TinyGSM, OpenMathInstruct-2 and NuminaMath ~65M each.** That is 313M
     in all. Each set is read ~0.8 times at 15B. The exact numbers will be in the server's manifest.
3. **Gutenberg credits removed** (`drop_credits`, after the licence cut).
   - Removed: the leading paragraphs that are credits ("Produced by ...", "E-text prepared by ...", "This file was
     produced from images ...", "Credit for e-text ...", leftover `...***` header lines), and paragraphs among the
     first 8 that name Project Gutenberg, its Distributed Proofreaders, the HTML version, `[Etext #N]`, or the
     Internet Archive. Each removed paragraph is under 1,000 letters.
   - A story's own "Produced by the river ..." after the title stays (it is in the self-check).
   - On 2,000 books: **1,583 of the 1,739 English books changed; median 87 letters removed** (largest 1,472).
   - Before: `Produced by Ted Garvin, Ben Courtney and PG Distributed Proofreaders` / `SENECA` / `APOCOLOCYNTOSIS` ...
     After: `SENECA` / `APOCOLOCYNTOSIS` ... (indentation kept).
   - Before: `E-text prepared by Jonathan Ingram ... and the Project Gutenberg Online Distributed Proofreading Team` /
     `THE MIRROR OF LITERATURE ...`. After: `THE MIRROR OF LITERATURE ...`.
   - Before: `This file was produced from images generously made available by the Bibliothèque nationale de France
     ...` / `MY FIRST YEARS AS A FRENCHWOMAN`. After: `MY FIRST YEARS AS A FRENCHWOMAN`.
   - Before: `December, 1971 [Etext #1]` / `The Project Gutenberg Etext of The Declaration of Independence.` / two more
     PG paragraphs. After: those four removed; the transcriber's own note ("This file was never copyrighted ...")
     stays.
4. **docs**
   - LibreTexts without the "database" match. That removes 63 pages (business and information-literacy courses) and
     keeps 1,088.
   - Added, pinned, from the publishers (they are in the download list, under `raw150/docs-extra/`). Each is turned
     into plain Markdown-style text (one document per page or chapter) and goes through the same rules, copies and
     decontamination:

     | Set | Version | Licence (checked in the file fetched) | Documents | Pieces kept after the tests |
     |---|---|---|---|---|
     | Python docs: tutorial, HOWTOs, library reference | 3.14.10 text archive (python.org) | PSF (examples 0BSD) | 369 (6 dropped by the tests) | 1.94M |
     | MDN: guides and Learn pages (775 pages, not the reference) | mdn/content at 3dea345 | prose CC BY-SA 2.5; code CC0 (MIT before Aug 2010) | 775 (0) | 2.64M |
     | tldr-pages, English | v2.3 release | CC BY 4.0 | 7,706 (2) | 1.55M |
     | Open Data Structures, Java edition (LaTeX + the book's own Java code; all 159 code imports resolved) | patmorin/ods at 9d22c44 | CC BY | 15 chapters (1) | 0.13M |
     | The Rust Programming Language (owner, 2 Dec ~21:00) | rust-lang/book at c976903 | MIT / Apache-2.0 (COPYRIGHT, LICENSE-MIT, LICENSE-APACHE at that commit) | 111 pages (0) | 0.37M |
     | Algorithms, Jeff Erickson, 1st paperback edition 2019 (owner, 2 Dec ~21:00) | Algorithms-JeffE.pdf, 25,055,430 bytes | CC BY 4.0 (the book's copyright page) | 120 sections (7) | 0.22M |

     - MDN pages lose their navigation and live-sample macros; cross-reference macros become their words
       (`{{jsxref("Statements/for", "for")}}` -> `` `for` ``); links become their text.
     - ODS chapters have `#` headings, `-` lists, maths kept as LaTeX, and Java code fenced.
     - The Rust book is one document per page in SUMMARY.md's order. Its code listings are pulled in from `listings/`
       (whole file, ANCHOR or line range), rustdoc's hidden `# ` lines are taken out, `<Listing>` becomes "Listing N:
       caption (file)", and links become their words.
     - Erickson's book is read with pymupdf, one document per section (table of contents level 2; index, credits and
       colophon left out). Running headers and page numbers are taken out, paragraphs joined, pseudocode keeps its
       lines (not its indentation). pypdf and pdfium lose its old-style digits. Display maths is partly lost (the
       bracket pieces of a display); prose and inline maths are clean.
     - **The server's venv needs `pip install pymupdf`** (for Erickson's PDF). pymupdf is AGPL-3.0: fine as a tool
       used here; nothing of it is distributed.
   - **Not added (non-commercial or unreadable):**
     - OpenStax Introduction to Computer Science: CC BY-NC-SA 4.0 (OpenStax's own catalogue). Owner: stays out.
     - Composing Programs (DeNero): the current site (3rd edition) states CC BY-NC-SA 4.0. It "was originally
       authored in 2011 under the CC BY-NC-SA 3.0 Unported license ... upgraded to CC BY-NC-SA 4.0, but remains
       non-commercial". The old pages' footer links BY-SA 3.0, but their own text says "attribution non-commercial
       share-alike". So it is non-commercial, and left out.
     - Mathematics for Computer Science: MIT's own 2018 copy (courses.csail.mit.edu/6.042/spring18/mcs.pdf) says CC
       BY-SA 3.0. (OCW's 2015 textbook PDF says BY-NC-SA 3.0, so that one is not usable.) But its formulas are set
       in MathTime Pro 2 fonts without a Unicode map. Every PDF reader (pymupdf, pdfium, pypdf, poppler) gives "n D 2"
       for n = 2, "P .n/" for P(n), "n C 1" for n + 1, and the fonts' own glyph names are positional ("D", "zero"),
       so the symbols cannot be recovered without guessing. Keeping only the text blocks without those fonts drops
       57% of its letters and leaves fragments (0.17M pieces), so it is left out. Owner's choice: leave out
       (recommended), add the fragments, or add it with a guessed symbol table.
   - All of docs, cut in full on the laptop (these sets are complete on disk): **19.0M training pieces** (was 18.4M
     before the Rust book and Erickson).
5. **Passes in the manifest.** `cut` ends with `passes` (also a command on its own). It sets, for every source,
   `passes: {share of training, at 15B, at 30B, cap (data_mix)}`, and lists every source above data_mix's caps under
   "passes over data_mix's caps". The cap is 4 for every source and 2 for se_other.
   - A full source is read 0.8 times at 15B and 1.6 at 30B.
   - Short sources:
     - **docs 4.23 at 15B and 8.46 at 30B before the limit: over the cap of 4 at both** (measured: 19.0M pieces).
     - **se_other** ~1.6 at 15B and ~3.2 at 30B: over its cap of 2 at 30B (estimate, ~245M pieces).
     - **simplewiki** ~0.9 and ~1.8 (estimate, ~88M).
   - **Repeat limits applied in the manifest (owner, 2 Dec: "repeat within the mix plan's existing repeat limits").**
     A source over its cap is cut to exactly the cap, in both phases alike, and the excess share moves where data_mix
     says: docs to Cosmopedia (no topic column, so the cosmopedia source), and se_other to DCLM-Edu (main to dclm,
     anneal to dclm_best, since the anneal reads only the best pages).
   - This is done separately for 15B and for 30B. Both share sets are recorded ("shares for 15B/30B trained (repeat
     limits applied)"), together with the shares before the limits. The manifest's `main` / `anneal`, which the
     trainer reads, are the set for NANO_TRAINED (default 15B). Rerunning `passes` gives the same result.
   - With server-sized supply (every source at its need; docs 19.0M, se_other ~245M, simplewiki ~88M):

     | Source | main share before -> 15B / 30B | anneal share before -> 15B / 30B | passes 15B (before) | passes 30B (before) |
     |---|---|---|---|---|
     | docs | 0.480 -> 0.454 / 0.227 | 1.000 -> 0.945 / 0.473 | 4.0 (4.23) | 4.0 (8.46) |
     | cosmopedia | 9.300 -> 9.326 / 9.553 | 5.000 -> 5.055 / 5.527 | 0.80 | 1.65 (1.60) |
     | se_other | 2.520 -> 2.520 / 1.590 | 3.000 -> 3.000 / 1.892 | 1.59 | 2.0 (3.17) |
     | dclm | 11.160 -> 11.160 / 12.090 | 0 -> 0 / 0 | 0.80 | 1.73 (1.60) |
     | dclm_best | 3.720 -> 3.720 / 3.720 | 8.000 -> 8.000 / 9.108 | 0.80 | 1.64 (1.60) |

     All other sources are unchanged: 0.8 passes at 15B and 1.6 at 30B (simplewiki 0.92 / 1.84). **No source is over
     its cap at either size.**
   - `NANO_TRAINED` changes the size prepared (e.g. 30e9 for 30B, which needs about twice the download) and which
     share set the trainer gets.

## Context 2,048

`cut` does not depend on the context. Each source is one stream of whole documents, each ended by piece 0. The trainer
(research/nano/train_nano.py, `--data` default data/nano) takes random windows of the context it is given.

## Download list for the server (research/nano/download_nano.tsv)

Each source's yield (pieces per GB of downloaded file, after its filters) was measured on the laptop's files with the
new list. Files were picked for need x 1.3, where need = 18.75B x the source's share, which already includes the 1.25
spare. Files are spread evenly over each repository's sorted listing. The 97M's sources are fetched from their own
repositories into the laptop's folder layout (raw128/, raw_slinger/), so prepare_150m's readers work unchanged.

| Source (folder) | Files | GB | Measured M pieces / GB | Need (M) |
|---|---|---|---|---|
| FineWeb-Edu dedup (raw128/fineweb_edu_*) | 22 | 51.6 | 342 (rated 3) + 58 (rated 4+; sizes the download) | 2,725 + 2,235 |
| DCLM-Edu | 15 | 43.6 | 105 (rated 3) + 24.5 (4+; sizes it) | 1,901 + 784 |
| Stack-Edu (2 Python + 1 per other language) | 15 | 14.2 | 909 Python, 902 others | 843 + 1,135 |
| FineWiki English | 4 | 10.2 | 203 | 1,289 |
| Cosmopedia v2 | 8 | 9.4 | 237 | 1,678 |
| Stack Exchange (33 sites, all files; 45 of Stack Overflow's 335) | 127 | 4.6 | tech 274, maths 404, other 302 | 596 / 210 / 485 |
| SmolTalk all (9), UltraChat (3), WildChat (5), SODA (1) | 18 | 4.6 | 424 / 380 / 215 / 424 | 366 / 117 / 150 / 117 |
| FineMath 4+ (6), 3+ (2), InfiWebMath 3+ (1) | 9 | 3.5 | 615 / 660 / 521 | 709 / 446 / 223 |
| Essential-Web code (CS pages) | 13 | 2.5 | 291 | 521 |
| Worked maths (Orca, MetaMathQA, OMI-2 1, Numina all, TinyGSM 1, GSM8K) | 10 | 2.1 | see decision 2 | 313 |
| Books: Gutenberg 2, DOAB 2 | 4 | 2.6 | 649 / 588 | 458 / 506 |
| arXiv abstracts 2, peS2o 1 | 3 | 1.8 | 432 / 719 | 187 / 283 |
| Kaggle 2, OpenCoder 2, Stack v2 HTML 1 | 5 | 1.1 | 811 / 274 / 351 | 161 / 66 / 44 |
| Simple Wikipedia, docs (LibreTexts, PressBooks, PEPs, ArchWiki) | 5 | 0.9 | 169 / see decision 4 | 101 / 101 |
| Documentation and open books (Python docs, MDN, tldr, ODS, the Rust book, Erickson; pinned) | 6 | 0.10 | see decision 4 | (in docs) |
| Public tests (26 parquet files) | 26 | 0.02 | | |
| **Total** | **291** | **152.8** | | |

GitHub's generated archives (MDN, ODS) cannot be resumed. The downloader starts them fresh (tested with a broken-off
file). Their byte sizes were measured on 2 Dec; GitHub keeps commit archives stable. If one ever reports a size
mismatch, check its size against the listed one.

The yields come from the first few thousand rows of one or a few local files. If a source comes out SHORT on the
server, add files in hf_pick_nano.js, rerun it on the laptop, and run the downloader again (it skips finished files).

## The trials on the laptop

First trial (2 Dec 19:35-19:39, before the decisions): `cut --workers 12 --docs 2000`. All 30 sources passed format ->
filters -> copies -> held-out -> decontamination -> pieces -> files -> manifest: 347M pieces from 1,230 MB of text in
188 s.

Second trial (2 Dec ~20:30-20:45, with the decisions), three runs:
- (a) all 34 sources, 2,000 documents each;
- (b) the six worked sets, with a small target, to exercise the shortfall sharing;
- (c) all of docs.

All passed. Every file ends at a document break and the document counts match the manifest. Samples read: Python docs,
MDN, tldr and ODS read as intended; Gutenberg as above.

Measured speed (first trial):
- **Workers: 0.43-0.81M pieces per core-second, 0.48 overall.** The full 18.75B pieces need about 11 core-hours: about
  4-5 minutes of worker time on a 150-core server.
- **The main process** reads one source at a time on one core: about 60-70 minutes for the full run, extrapolated.
  More cores do not shorten it. The slow readers are DCLM 4+ and FineWeb 4+ (they scan past lower-rated pages),
  Stack Exchange (HTML to text) and Stack-Edu. FinePDFs, another slow one, is now dropped.
- The old serial cut took 186 s for 2,000 Gutenberg books. The parallel cut took 43 s on 12 workers.
- **Memory: ~710 MB per worker** plus ~1.2 GB main and ~2 GB of copy digests. Allow 0.75 x W + 4 GB.
- A 32-64-core CPU server should finish `cut` in about 1-1.5 h, and the download (153 GB) in well under an hour.

Decontamination removed what it should, mostly in question-shaped sources: per 2,000 documents, WildChat 51,
FineMath 3+ 39, FineMath 4+ 38, ew_cs 35, InfiWebMath 33, SmolTalk 32, se_math 18. Book paragraphs: Gutenberg 113 in
2,000 books.

## Still open (owner)

1. FineWeb-Edu on the server is SmolLM-Corpus fineweb-edu-dedup (data_mix's choice; 22 files, 52 GB). The 97M and the
   tokenizer sample used FineWeb-Edu sample-10BT. The code reads both.
2. Mathematics for Computer Science: leave out (recommended; its formulas cannot be read from the PDF), add the
   formula-free fragments (0.17M pieces), or add it with a guessed symbol table (decision 4).
3. Composing Programs is non-commercial (CC BY-NC-SA), so it is not added; OpenStax Intro CS stays out (owner).
4. The server's venv needs `pip install pymupdf` (server_setup.sh does not have it yet).

## Commands for the server

```
# laptop -> server: the code (research/), and
#   data/nano/tokenizer.json            -> $NANO_OUT/tokenizer.json
#   data/slinger/*/val.bin + tokenizer.json -> $NANO_RAW/slinger/   (the 97M's held-out text, 47 MB)
source /data/env.sh                                   # server_setup.sh's venv: pyarrow, tokenizers, numpy (+ pip install pymupdf)
export NANO_RAW=/data/raw NANO_OUT=/data/nano PYTHONIOENCODING=utf-8
cd /data/llm-demo     # the code lives on the data disk (server_setup.sh, nebius_ctl.py cost/save)
JOBS=16 bash research/nano/download_nano.sh           # 152.8 GB; rerun until "0 missing"
python -P research/nano/prepare_nano.py check          # rules self-check + the per-source needs
python -P research/nano/prepare_nano.py tests          # public tests -> /data/nano_tests
python -P research/nano/prepare_nano.py sample 300     # -> /data/nano_samples: read before cutting
python -P research/nano/prepare_nano.py cut            # all sources, then the passes table; SHORT where a source runs out
```
Output: $NANO_OUT/<source>/train.bin, val.bin and digests.bin (34 sources: worked is six), plus manifest.json (with
passes) and tokenizer.json, about 37.5 GB (18.75B pieces x 2 bytes). Disk: 153 GB raw + 38 GB prepared. If one source
is cut again on its own (`cut SOURCE`), run `passes` afterwards. That is done automatically at the end of `cut`.
