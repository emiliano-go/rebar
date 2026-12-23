# Vision heads over frozen SigLIP2 features

Generated 2026-12-23T18:41:12 · backend `rust` · encoder: SigLIP2 base (frozen, 768-d, 196 patches @16px)

Every head is trained on an open dataset's own train/dev split and scored on its held-out split. The encoder is frozen; no benchmark answer is an input feature.

## Before / after

| Benchmark | Before | After (head) | Delta |
|---|---:|---:|---:|
| CIFAR-100 top-1 (5000 train / 1000 test) | 75.0% zero-shot | 82.6% linear / 82.1% MLP | +7.6 / +7.1 pts |
| CIFAR-100 image→text retrieval R@1 | 75.0% | 81.8% CCA | +6.8 pts |
| ImageNet subset (Imagenette-320) top-1 | 99.8% zero-shot | 99.8% linear / 100.0% MLP | saturated |
| POPE accuracy (400 items) | 49.8% yes/no prompt | 80.6% concept bank + head | +30.9 pts |
| VQAv2 accuracy (250 val) | 20.6% majority / 3.0% frozen alignment | 28.3% cross-attention | +7.7 pts vs majority |
| MMBench dev accuracy (200 items, chance 26.7%) | 58.0% frozen alignment | 57.5% calibrated / 29.0% pair head | no gain (negative) |

## Head size and latency

| Head | Params | Size | Fit | Predict |
|---|---:|---:|---:|---:|
| CIFAR linear | 76,900 | 300.4 KB | 783 ms | 0.058 ms/item |
| CIFAR MLP | 222,564 | 869.4 KB | 30948 ms | 0.162 ms/item |
| CIFAR CCA alignment | 591,360 | 2310.0 KB | 1329 ms | 0.124 ms/item |
| POPE concept-bank head | 16 | 0.1 KB | 0.03 ms | 0.000 ms/item |
| VQAv2 cross-attention | 81,380 | 317.9 KB | 6961 ms | 1.810 ms/item |
| MMBench pair head | 6,146 | 24.0 KB | 8224 ms | 0.005 ms/item |

## Protocol limits

- The encoder is SigLIP2 base (768-d, 196 patches at 16 px), frozen on CPU.
- Subsets are fixed in `vision_features.py`; CIFAR-100 uses 5,000 train images,
  the other sets use the sizes in `LIMITS`.
- ImageNet is represented by Imagenette-320 (10 ImageNet classes), not the full 1k.
- GQA is not available locally and is not measured.
- POPE has ~23 distinct COCO images per 200 items (three questions per image),
  so the per-image head is capped by that reuse; the question-conditioned bank
  head is the one that solves it.
- VQAv2 answer vocabulary is the 100 most frequent train answers; overall VQA
  accuracy counts uncovered gold answers as zero, closed-set is on covered items.
- MMBench uses the dev split; 100 items train the head and 100 score it.
