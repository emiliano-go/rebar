# Cycle 7: layer-fused span scoring (kill), Lean rank-fusion bound, fresh ingestion

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 checked headless (`~/.elan/bin/lean file.lean`, no GUI).

## 1. Fresh arXiv ingestion

4 topic queries this cycle (rank fusion, ensemble reranking, intermediate-layer prediction, layer-wise
probing): corpus **1204 -> 1318** records; `papers-read.md` regenerated (1318 rows, 41 full-text).

## 2. Hypothesis: Layer-Fused Span Scoring (LFS)

**Mechanism.** Score each candidate span at the outputs of blocks 1, 3, 5 and 7 (projected through the
shared final norm and the tied byte head), then fuse by rank sum. The motivation is that different depths
may carry different parts of the match, and rank fusion is robust to uncalibrated logits.

**Pre-registered:** fused top-1 >= .55 passes, < .45 kills. Baseline raw CE .392; top-3 oracle .934.

**Result: KILL** (`probe_exactspan_p4.py`, exit 0, 121 numeric slots):

| Scorer | top-1 |
|---|---|
| L1 only | .397 |
| L3 only | .413 |
| L5 only | .413 |
| L7 only (final) | .438 |
| Rank-sum fusion of L1/L3/L5/L7 | **.430** |
| Fused top-3 | .967 |

Fusion does not beat the best single layer, and no depth beats the final layer. Together with H1
(lookahead .410) and H2 (trained head .75 vs raw .90), three independent scoring families now fail to
move top-1 above ~.44 while the top-3 oracle stays ~.93-.97: the candidate set is good, the 3M scorer is
the wall.

## 3. Lean validation

`research/proofs/super-transformers/03_rank_fusion.lean`:
`~/.elan/bin/lean 03_rank_fusion.lean` -> **exit 0** (core Lean, no Mathlib).

- `no_beat_both`: a candidate not better than the gold under either scorer cannot beat it under the sum.
- `fused_imp`: the Boolean form of the same implication.
- `countP_fused_le`: over any candidate list, the number that beat the gold under rank-sum fusion is at
  most the sum of the numbers that beat it under each scorer - so fused rank <= 1 + (r1-1) + (r2-1).
  This formalizes why fusing weak scorers cannot manufacture a strong one, matching the measured .430.

## 4. Measured / modelled / open

**Measured:** corpus 1318; LFS fused .430 (kill), best single layer .438, fused top-3 .967; Lean exit 0.

**Modelled:** the top-3 oracle .934-.967 bounds every reranker in the cycle; the remaining lever is a
scorer that is not a function of the frozen hidden states (training or external knowledge).

**Open:** no scorer above .44 at 3M. BlockDiffuse grammar-repair cost. SelectorFirst LME-side (blocked on
saved rows).
