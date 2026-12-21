# Cycle 31: the block/AR CE ratio grows with capacity (5.70x), Lean compute-gain bracket

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 block-scaling queries under the six-month window: corpus **3860 -> 3942**. Semantic Scholar follow on
2612.27951: 27 arXiv references, 17 new: corpus **3942 -> 3959**. `papers-read.md` regenerated
(3959 rows, 41 full-text).

## 2. Hypothesis: the block/AR CE ratio shrinks with capacity

**Mechanism.** Same matched-parameter comparison as cycle 30 (causal prefix + B=8 masked positions with
in-block bidirectional attention, teacher-forced CE on the same held-out positions) at d=96, 6 layers,
FFN 384, 4,000 steps (about 2.7x the parameters and 1.6x the steps).

**Pre-registered:** the ratio must fall below cycle 30's 2.79x to support the claim; the same kill bar
applies (ratio > 1.5x kills the quality claim).

**Result: KILL, and the ratio grew** (`probe_block_train_big.py`, exit 0):

| Model | AR CE / BPB | Block CE / BPB | Ratio |
|---|---|---|---|
| d64, 4L, 2,500 steps | 1.120 / 1.616 | 3.123 / 4.506 | 2.79x |
| d96, 6L, 4,000 steps | **0.499 / 0.720** | **2.845 / 4.105** | **5.70x** |

Capacity helps AR far more than the parallel objective: AR CE fell 55% while block CE fell only 9%. The
"the ratio may shrink with capacity" hypothesis is falsified in the opposite direction. Compute-normalized
gain is 8/5.70 = 1.40x at this size (vs 2.87x at the smaller one), because the ratio grew faster than the
bytes per forward.

## 3. Lean validation

`research/proofs/super-transformers/26_compute_gain.lean`: `~/.elan/bin/lean 26_compute_gain.lean` ->
**exit 0** (core Lean, no Mathlib).

- `compute_gain_ge_one`: if the CE ratio is at most B, the compute-normalized gain B/r is at least 1.
- `compute_gain_le`: the gain never exceeds B.
- `compute_gain_bracket`: both together.

## 4. Measured / modelled / open

**Measured:** corpus 3959; AR CE 0.499, block CE 2.845, ratio 5.70x at the larger size (2.79x at the smaller);
Lean 26 exit 0.

**Modelled:** at 3M-scale budgets the parallel block objective does not close the gap with capacity; it
widens it here. Block decoding's case rests on bytes per forward (8x) minus the CE ratio, which is 1.40x
compute-normalized at this size.

**Open:** a downstream task where BPB 4.1 is acceptable; a much larger block model would be needed to test
whether the ratio eventually turns; SelectorFirst LME-side (blocked).
