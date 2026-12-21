# Cycle 30: a properly block-trained decoder is 2.8x worse in CE than AR (kill), Lean mask properties

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 block-training queries under the six-month window: corpus **3806 -> 3838**. Semantic Scholar follow on
2612.23653: 22 arXiv references, 22 new: corpus **3838 -> 3860**. `papers-read.md` regenerated
(3860 rows, 41 full-text).

## 2. Hypothesis: a block-trained decoder trades quality for parallelism at a fair rate

**Mechanism.** Two tiny transformers with identical shapes (d=64, 4 layers, 4 heads, FFN 256) and the
same data/budget (2M train bytes, 2,500 steps, batch 16 x 128):

- `ar`: causal next-byte.
- `block`: causal prefix, then B=8 masked positions predicted in parallel with bidirectional attention
  inside the block (the BlockDiffuse objective).

Evaluated by teacher-forced CE on the same 8 held-out positions per window.

**Pre-registered:** block CE <= 1.25x AR passes; > 1.5x kills.

**Result: KILL** (`probe_block_train.py`, exit 0):

| Arm | CE (nats/byte) | BPB |
|---|---|---|
| AR | **1.120** | 1.616 |
| Block (B=8) | **3.123** | 4.506 |
| Ratio | **2.79x** | - |

A block-trained parallel decoder at matched parameters and data is 2.79x worse in CE. The honest framing:
it produces 8 bytes per forward instead of 1, so per unit compute it is 8/2.79 = 2.87x better even though
per byte it is worse. The quality claim dies; the throughput trade-off is what remains, and it is the same
trade-off BlockDiffuse's speed measurements point at.

## 3. Lean validation

`research/proofs/super-transformers/25_blockmask.lean`: `~/.elan/bin/lean 25_blockmask.lean` ->
**exit 0** (core Lean, no Mathlib).

- `prefix_causal`: no prefix position sees a later position.
- `block_no_leak`: a block position never sees a position at or after the block's end.
- `block_bidirectional`: inside the block the mask is bidirectional.
These are the exact properties of the training mask used above (no leakage, full in-block visibility).

## 4. Measured / modelled / open

**Measured:** corpus 3860; AR CE 1.120, block CE 3.123 (2.79x, kill); Lean 25 exit 0.

**Modelled:** at equal parameters the parallel objective loses 2.79x CE for 8x fewer forwards; the
compute-normalized comparison (2.87x) is the only sense in which block decoding wins at this scale, and it
requires the downstream task to tolerate BPB 4.5.

**Open:** a larger block-trained model (the ratio may shrink with capacity - the frozen-arm head result
improved from 45.8% to 57.1% when capacity grew), and a downstream-task evaluation rather than BPB.
SelectorFirst LME-side remains blocked.
