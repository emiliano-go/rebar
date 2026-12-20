# Sources for 11-multilayer-gated-memory

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.13575 | Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings | 2026-12-08 | https://arxiv.org/abs/2612.13575 |
| 2611.37471 | Scaling Laws for LLM Memory Sparsity | 2026-11-27 | https://arxiv.org/abs/2611.37471 |
| 2608.02560 | Structured Memory for Edge Language Models ... O(1) SSM State Injection (PRECOG) | 2026-08-03 | https://arxiv.org/abs/2608.02560 |

## Exact quoted numbers

**2612.13575 N-gram PLE**
- Abstract: "raising the 11-task downstream average by 5.4 points over a dense 1B-parameter base model vs. only 0.7 points for an equally sized Engram module. On a 1B MoE model with 4B of tables, N-gram PLE raises the average by 3.5 points vs. 1.3 for Engram with the same table size."
- Sec. 1: "Collapsing the same tables onto one layer keeps only about two-thirds of the gain over a dense model. Two layers keep 86%, and sites at every second layer recover essentially all of it"; "Removing the hidden-state gate from the read-out costs about a quarter of the gain. Replacing it with Engram's single scalar gate recovers only a small part of that loss"; "At 299M, N-gram PLE keeps improving as its tables grow from 0.6B to 13B total".
- Serving: "on an H100 with NVMe storage, serving a 108B-parameter table for a 27B model"; "On a Windows PC the same table needs only about 70 MB/s of SSD bandwidth, about 2% of what a consumer".

**2611.37471 Memory sparsity scaling laws**
- Abstract: "PKM achieves the lowest predicted loss when capacity is abundant relative to compute, MoE is preferred in an intermediate regime, and dense Transformers become preferable when compute is abundant relative to capacity. Within PKM, increasing capacity at fixed compute favors greater sparsity, whereas increasing compute at fixed capacity favors more active parameters"; "A complementary roofline analysis estimates a 7.6x PKM token-throughput advantage over MoE in the modeled mobile inference setting."

**2608.02560 PRECOG**
- App. G.1 Table 6: bottom_12 F1 72.5 vs top_12 65.0.

## Notes on reliability
- N-gram PLE is an NVIDIA technical report with controlled ablations at 299M-1B; the ablation structure (many layers / rich gates / n-gram keys) is the strongest evidence in this folder. It is a single lab's architecture, but the ablations are one-factor-at-a-time.
- The scaling-law paper fits its own family; use its regime ordering, not its constants.
