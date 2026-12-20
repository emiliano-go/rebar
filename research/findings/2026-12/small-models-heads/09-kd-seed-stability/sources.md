# Sources for 09-kd-seed-stability

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2608.27729 | Below the Noise Floor: Bimodal Seed Collapse and Distinct Failure Modes in Small-Model Knowledge Distillation | 2026-08-27 | https://arxiv.org/abs/2608.27729 |
| 2612.28238 | A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth | 2026-12-18 | https://arxiv.org/abs/2612.28238 |
| 2610.37680 | Artifact Distillation: Training-Free Transfer from Frontier to Small Language Models | 2026-10-12 | https://arxiv.org/abs/2610.37680 |

## Exact quoted numbers

**2608.27729**
- Abstract: "(i) per-seed standard deviation ranges from 2.8 to 48.7 percentage points, swallowing every claimed KD gain below five points; (ii) three of seven KD variants exhibit bimodal collapse, with at least one in three to five seeds falling below 55% accuracy while the others train normally, and a fourth showing elevated variance; (iii) collapse has distinct modes - wrong-function selection for ce_Knowledge Distillation and ce_paraphrase, and a previously undocumented output-truncation mode for reasoning_kd, where the model emits reasoning but terminates before producing a function name (0.9% accuracy); (iv) only progressive_kd and rank_kd avoid collapse across observed seeds, with sigma <= 3.9 pp; (v) a naive cross-split +3.78 pp gain from input enrichment reverses to -2.70 pp under controlled within-split multi-seed re-testing."
- Results: "progressive_kd (delayed-onset KD, sigma = 2.8 pp over four seeds) and rank_kd (order-only KD, sigma = 3.9 pp over four seeds)"; "Neither significantly beats the baseline on mean accuracy (-0.1 and -1.7 pp), but both achieve sub-baseline variance."

**2612.28238**
- Sec. 1: "improving overall capability recovery by 8.2 to 14.5 percentage points over domain-routed MOPD."

**2610.37680**
- Sec. 4: "Pooled raw-bank gains are +0.071 for Haiku 4.5"; Table 1 reports means of five runs with paired t statistics.

## Notes on reliability
- 2608.27729 is a single task (healthcare API routing) with a 1.5B student, but its multi-seed protocol is exactly what most KD papers omit. The qualitative lesson (bimodality, early-KL instability) is the transferable part.
- The comparison with Depth-MOPD is not a like-for-like replication; it is included to show that large distillation gains do exist when supervision is dense.
