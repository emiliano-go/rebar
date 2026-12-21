# Pass 2: bold mechanisms after the first round of tests

Date 2026-12-20. First-pass results are in `research/testing/super-transformers/`. This pass asks what the
null results imply and proposes mechanisms whose expected gain is not a 1-3% perturbation.

## What the eight tests actually established

| Candidate | Outcome | The number that matters |
|---|---|---|
| MBP-Byte | quality yes, speed no | byte-2 head within +0.048 nats of a real second forward; 1.03x bytes/s because a 2-token forward costs 1.95x |
| LoopReBar | null | -0.08% to +0.03% PPL at +0.63% params and 1.95x forward time; workspace adds nothing; elastic depth is stable |
| SGAT-Pool | null/negative | equal-param cosine to the shipped pool 0.665 vs 0.842 for a SwiGLU control; <1.2% of neurons ever selected |
| FFN-Profile | rejected, sign reversed | intrinsic dimension is middle-heavy but marginal loss is front-loaded (L0 +2.71 vs L4 +0.06 nats); middle-heavy at equal params is ~0.28 nats worse |
| RoPE-Budget | weak positive | 128 -> 64 pairs is free (-0.54% PPL); profile reallocation is worse; 6 pairs breaks 512-byte positions |
| ConvByte-Stem | weak positive | -1.64% PPL with base training, mostly input recalibration; 1-3% prefill cost |
| SinkGate-Precision | partial | keeping `emb` fp32 halves int8 KL (0.0040 -> 0.0019); int4 is unusable (KL 1.46, top-1 0.56) |
| CopySpec | positive | 1.12x (k=2) to 1.23x (k=4) with byte-exact parity, acceptance 0.73-0.91 |

The pattern: every candidate that *re-wires capacity inside* the 3M network lands within noise. The
representation already carries far more than the architecture exposes. Two probes make that concrete:

- **Copy source is linearly decodable but not attended.** On 120 short intent rows, the arm's attention puts
  mass 0.001-0.022 on the source position of a copied target byte (chance 0.0156, rank ~30 of 64). A
  32k-parameter bilinear pointer head trained on the frozen hidden states recovers the source with **top-1
  93.97%, top-5 99.8%** on held-out rows (chance 2.98%).
- **The target language is nearly closed under copy + template.** 68.7% of val target bytes are verbatim
  substrings of the user text, and **99.7%** are covered by prompt copy or a 4-gram template dictionary
  built from train targets (1,977 entries, greedy longest match).

So the model is not short of wiring; it is short of an *interface* that lets it use what it represents.
Pass 2 therefore targets output spaces, memory, objectives and data - not another block variant.

## Ranked pass-2 candidates

| # | Candidate | Radical claim | Expected gain | Confidence | Test cost |
|---|---|---|---|---|---|
| 09 | [SpanDecode](09-span-decode.md) | The output space should be spans + template, not bytes | BFCL +5-15pp, LME +2-5pp EM | high | medium (head + grammar, frozen arm) |
| 10 | [Memory-First](10-memory-first.md) | Capacity should live outside the 3M weights in huge gated n-gram tables | PPL -10-25%, LME +3-8pp | medium | low (table config + gate training) |
| 11 | [BlockDiffuse](11-block-diffuse-bytes.md) | Generate a block of bytes in parallel and refine, instead of one byte per forward | 2-4x bytes/s, PPL neutral | low-medium | high (new objective) |
| 12 | [AnyOrderByte](12-any-order-byte.md) | Byte pretraining should not be causal-only | PPL -5-15% | medium | medium (objective change) |
| 13 | [StructuredDepth](13-structured-depth.md) | Replace dense FFN matrices with structured transforms and spend the savings on depth | PPL -5-10% at equal params | low-medium | low (parameterization swap) |

## Why these are not incremental

Each one changes a *constraint* rather than a coefficient: the output alphabet (09), where parameters are
allowed to live (10), the number of bytes per forward and their joint distribution (11), the direction of
the training signal (12), and the matrix class (13). The first-pass candidates all kept the same output
space, the same parameter budget, the same causal objective and the same dense matrices, and changed how
they were arranged - which is exactly the space in which every test came back null.

## What justifies a larger test

SpanDecode does: the pointer probe is 94% top-1 on held-out rows for 32k parameters, the template+copy
coverage is 99.7%, and the current attention is at chance on the same positions. A larger test is: train
the span head and a 2k-entry template trie on the frozen arm, then evaluate BFCL argument EM and LME EM
against the byte decoder at equal decode budget. Kill criterion: BFCL improves by <2pp.

## Cross-reference with sibling super outputs

- **super-decode**: its branch-tree grammar verification is the decode machinery SpanDecode needs (a
  pointer grammar is a branch structure with forced spans), and its batching results bound BlockDiffuse's
  practical speedup. Its negative speculation result is why pass 2 does not propose another drafter.
- **super-memory**: its admission/authority/currency gates describe what a memory should *contain*; Memory-First
  is the capacity question of where that content can be stored at 3M. Its "structure is scale-conditional"
  conclusion supports making the controller small and the store large.
- **Earlier findings**: `small-models-heads` already found multilayer gated n-gram memory promising at 1B
  (finding 11); Memory-First is the 3M-parameter-accounting version, not a re-discovery. `small-model-training`
  found the harness substitutes for parameters at the small end, which is the same argument SpanDecode makes
  from the output side: put the structure in the interface, not the weights.
