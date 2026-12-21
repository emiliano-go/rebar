# Sources: fresh scan + citation follow (fetched 2026-12-21)

Six-month window from 2026-12-21 starts at 2026-06-21, so arXiv YYMM >= 2606.

## Read in full (abstract/description)

| id | title | <=6mo |
|---|---|---|
| 2610.20456 | The COUNT: Counting N-grams Unlocks Scaling on Host Memory and Training-Free Adaptation | yes |
| 2612.13575 | Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings (N-gram PLE) | yes |
| 2601.07372 | Conditional Memory via Scalable Lookup: A New Axis of Sparsity (Engram) | no (Jan 2026) |
| Zenodo 23803703 | Dynamic Engram: Answering from an Exact n-gram Memory Injected at Inference Time | 2026 record |

## Citation follow (Semantic Scholar graph API, references of the two primary papers)

From 2612.13575 (N-gram PLE):
- 2610.35985 Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory in LLMs
- 2610.31309 Extreme Compression of Per-Layer Embeddings via Cross-Layer Latent Vector Quantization
- 2610.31646 Low-Bit N-Gram Embeddings for Language Models
- 2610.21810 N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language Models
- 2610.14921 Representation Drift in Continual Learning: LoRA versus N-gram Memory
- 2610.12599 STAPLE: Static Sparse Upcycling of Pretrained Checkpoints via Embedding Modules
- 2610.10533 EngramEdit: Decoupled Knowledge Updates in LLMs through ...
- 2610.20456 The COUNT

From 2610.20456 (COUNT):
- 2606.08347 Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs (June 2026, edge of window)
- 2605.16893 NGM: A Plug-and-Play Training-Free Memory Module for LLMs
- 2602.03359 MeKi: Memory-based Expert Knowledge Injection for Efficient LLM Scaling
- 2601.07372 Engram / Conditional Memory via Scalable Lookup

## What they say together (one line each)

- COUNT: host-stored n-gram counts weight the model's own unembeddings; no learned table params; counts swap at inference.
- N-gram PLE: per-layer n-gram embeddings with channel gates beat one-site Engram (5.4 vs 0.7 pts on 1B).
- Engram: conditional memory as a sparsity axis beside MoE; U-shaped allocation law; 27B iso-FLOPs win.
- Dynamic Engram: a store of text recalled by exact n-grams and meaning, count memory injected through Engram gates + pointer copy, no weight change; 95.5% associative vs 2.7% no memory on a 350M model.
