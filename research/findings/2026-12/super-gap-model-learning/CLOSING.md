# Closing inventory: what stands, what is closed, what is open

Scan 2026-12-20/21. Every number below was measured locally on CPU unless marked otherwise;
commands and exits are in the method files and
`research/prototypes/super-gap-model-learning/results/`.

## What stands

1. **Lookup memory is compute-efficient capacity.** 467,616 active transformer parameters
   plus 18.9M hashed n-gram rows reach heldout BPB **1.7805** (2 seeds: 1.8080 / 1.7529)
   at **1.21M FLOPs/byte**, against dense **1.9975** (2.0340 / 1.9620) at 1.16M
   FLOPs/byte. A 1.82M-parameter dense control at **3.53x** the FLOPs reaches **1.6914**
   (1.7253 / 1.6575). Reading: -0.22 BPB at equal compute; dense needs 3.5x compute to
   gain another 0.09. This is the one mechanism in the scan that clears the seed spread.
2. **The memory gain is stored capacity, not addressing.** A product-key table with the
   same 65,536 addressable cells from 128x fewer stored values scores **2.0286** (dense
   level), and an injective hash base scores **1.8254** (no better than the colliding
   base's 1.8080, inside the spread).
3. **Cosine LR decay has a depth threshold.** Gap (constant - cosine, positive = cosine
   better): **-0.0648** at 1 layer / 2,400 steps, **-0.0069** at 1 layer / 4,800 steps
   (the reversal is a convergence artifact), **+0.0501** at 3 layers, **+0.0542** at 6,
   **+0.0642** at 8 (5 seeds at 3 layers for cosine; 2 at 3L constant; 2 each at 6L/8L).
   Cosine helps once depth >= 3, is neutral at 1 layer, and does not keep growing.
4. **Protocol facts.** Exact-match at 1M is knife-edge: one baseline configuration moved
   from 16.5% to 1.3% across runs differing only in thread count and host load. Dense
   corpus runs are bit-reproducible (2.033980394980695 and 1.9619575348488978 reproduced
   exactly by two different scripts). Use teacher-forced metrics and >= 3-5 seeds.
5. **Papers.** 3,194 unique arXiv records across the reused and fresh corpora; 30
   full-text, 21 targeted abstracts, 183 ranked scan, plus 26 recent citation-followed
   references recorded with ids and dates.

## What is closed (measured negatives, with the scale they were measured at)

| Direction | Result | Where |
|---|---|---|
| Ternary QAT on real bytes | **Killed**: 1.9884 vs 1.7238 dense (5+5 seeds), ratio 1.1535 > 1.15 gate; ~15% BPB tax. Toy's 1.75x overstated it | `methods/09` |
| Multi-token prediction (plain / hierarchical) | **Killed**: 1.7732 (w=.5), 1.8407 (w=1), 1.8681 (k=2 hier), 2.0139 (k=3 hier) vs 1.7238 dense | `methods/10` |
| Loops for composition | **Killed**: OOD TF 26.2% looped vs 30.8% plain, 29.0% at 2x params | `methods/12` |
| Loops + prefix workspace | **Killed**: 22.6% (worst), workspace alone neutral (30.7%) | `methods/12` |
| Product-key memory | **Killed**: 2.0286 vs hashed 1.7805 | `methods/08` |
| Injective n-gram hash base | **Killed**: 1.8254 vs 1.8080 | `methods/07` |
| Longer attention window | **Closed**: 2.2321 (w32) / 2.2479 (w64) / 2.2778 (w128) / 2.2855 (full), second seed 2.1651 / 2.1832 / 2.1931 / 2.1961 - shorter is better at 800 steps | `methods/06` |
| Expert iteration at 1M | **Negative**: rounds 5.5% -> 5.0% -> 1.0% in-dist; only ~12% of samples verify | `methods/03` |
| Depth-state auxiliary supervision | **Negative**: 0.5% EM / 28.5% TF vs 3.5-5.5% / 34.4-35.8% baseline | `methods/01` |
| Context distillation | **Predicted null** by the window result; not run | `methods/06` |

## What is open

- **Real-arm transfer** of every mechanism: none of these runs touched the shipped 3.08M arm
  or its benchmarks (LME/BFCL were untouched by design).
- **Memory-first reallocation inside the arm**: replacing the redundant expert pool / slow
  path with n-gram tables at matched total parameters is the highest-value untested form.
- **Trace learning**: teacher-forced trace accuracy is high (86-92%) and organ correction
  gives 29-61% in-dist answers, but free-running value accuracy is only 4-8% and step count
  5-25%; grammar-constrained decoding does not fix the count. The open question is whether
  any objective (organ-scheduled structure, RL on structure) makes the count learnable.
- **Loops at scale**: the loop negatives are at 1M parameters; 2608.18171's tool-calling
  gain is at a much larger scale.
- **Ternary at lower bit-widths / per-row scales**: only per-tensor absmean at 3 values was
  tested.
- **Why the LR gap is 10x smaller on a transformer than an MLP**: the depth curve explains
  the sign flip, not the magnitude difference.

## Best next test

Replace the 4-expert pool (790.5k parameters) with per-layer n-gram tables at matched total
parameters in the shipped arm, train on the intent stream, and evaluate on the held-out
intent sets (not LME/BFCL). Prediction: equal or better exact match at lower decode cost;
kill if exact match drops by more than the measured seed spread of the arm.

## Residual

One corpus (20 MB documentation bytes), one model shape (d96/3L for campaigns, d128/4L for
task prototypes), 1-5 seeds per arm, host load 6-90 from other agents throughout, and no
product-benchmark evaluation.
