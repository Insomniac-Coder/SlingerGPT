# Four recent papers the owner found (27 Nov), read and summarised for LoopPack

Read in the papers themselves (arXiv HTML versions) on 27 Nov. Figures are the papers' own.

## 1. Search-native pretraining ("QueryLM"), arXiv 2611.26809 (Nov 2026; Ponkshe, Je, Taga, Raffel, Jaggi)
- **What:** ordinary pretraining documents get inline search queries and retrieved evidence (BM25 over 134M web
  documents) inserted where a fact follows; the loss is on the original text and the queries only, the evidence is
  masked. The model learns when to search and how to use what comes back. 100B+ tokens of augmented DCLM-Edu;
  models 360M-3.3B.
- **Figures:** a 1.4B QueryLM matches or beats a FLOP-matched 3.3B baseline on eight knowledge QA tasks with search;
  a 400M QueryLM with search beats SmolLM3-3B without search. The advantage survives fine-tuning.
- **Catch:** more steerable by evidence in both directions: it follows counterfactual (wrong) evidence more than the
  baseline, and is slightly worse closed-book (no evidence).
- **For LoopPack:** targets the weakest point on the new tests - the Engram models gain little from a right note (+9
  to +29 points against +50 for dense) and can hardly use a note 100 words earlier. Testable at 50M by inserting
  notes before a share of the made-up-people fact documents (loss masked on the notes) and rerunning the note test.
  Data, not architecture, so it carries to the 500M (needs a retrieval index and an annotator there).
- **New or not:** builds on Toolformer (2023); doing it at pretraining scale is new.

## 2. Model Carving, arXiv 2611.27962 (Nov 2026; Zheng, Sharma)
- **What:** every attention and feed-forward sublayer, in every loop of a looped Transformer, writes through a learned
  scalar gate; a "pressure" equal to what that sublayer's compute would buy as extra training tokens pushes gates to
  zero, and closed sublayers are removed during the run. Also learned connections between every pair of layers
  (coefficients, L1 bound <= 1). Tested on standard (140M-2.7B) and looped (140M-1.3B, 4 loops) Transformers.
- **Figures (looped):** 140M: bits per byte 0.899 -> 0.883 with 117 of 128 sublayer runs; 370M: 0.808 -> 0.788 with
  124 of 160. Equal training compute; carved beats models trained with up to 1.7x more compute; the gain grows with
  scale; up to 34% fewer FLOPs per token and 1.6x faster decoding.
- **Catch for LoopPack:** it saves compute, not stored weights (a sublayer's shared weight stays stored if any loop
  still runs it). Their looped design restarts every loop from the token embeddings and feeds queries from the
  previous loop, unlike LoopPack; the gates must work together with LoopPack's loop growing and per-loop rates.
- **For LoopPack:** lets training decide what was hand-picked (which loops use attention or feed-forward, Engram reads,
  where whole-text layers sit) and speeds up the phone model.

## 3. DeepCrossAttention (DCA), arXiv 2502.06785 (2025; Heddes et al., Google)
- **What:** instead of plainly adding all earlier layer outputs, each block's queries, keys and values are built from
  a learned, input-dependent weighted mix of earlier layer outputs (first and last-k layers). Negligible extra weights.
- **Figures:** reaches the baseline's perplexity in about a third of the training time (each step about 34% slower:
  8.14 -> 5.39 batches/s); the gain shrinks with width: -5.5% perplexity at width 384 (18.86 -> 17.83), -2.9% at
  1,024, -2.3% at 449M (17.17 -> 16.76).
- **For LoopPack:** a small gain at the 500M's width (1,280). Model Carving's learned connections cover much of the
  same idea. Existing family (DenseFormer, Hyper-Connections, LAuReL).

## 4. MemOnce, arXiv 2611.27973 (Nov 2026)
- **What:** a compact long-context memory: caches a fraction of final-layer states and decodes them into each
  layer's key/value cache on demand, with sparse retrieval; hybrid with linear-attention blocks. 1,313x smaller memory
  cache at 1M tokens (Qwen3.5-4B adapted).
- **For LoopPack:** not useful now (our texts are 1-4K pieces); maybe later for very long chats on the phone.
