# Cycle 33: 3-seed replication - block/AR downstream parity, not superiority (mean ratio 1.03)

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 replication/probe queries under the six-month window: corpus **4133 -> 4239**. Semantic Scholar follow
on 2612.25687: 17 arXiv references, 3 new: corpus **4239 -> 4242**. `papers-read.md` regenerated
(4242 rows, 41 full-text).

## 2. Hypothesis: the block downstream advantage replicates

**Mechanism.** Same tiny-model downstream probe as cycle 32 (14-way tool-family classification from the
last-prompt hidden state, linear probe, 120 labelled rows, 70/30 split), run at seeds 0, 1, 2 (model init
and data order change with the seed).

**Pre-registered:** block must reach >= 80% of AR in every seed to keep the case; < 60% kills.

**Result: parity, not superiority** (`probe_block_downstream.py`, exit 0, 3 seeds):

| Seed | AR probe acc | Block probe acc | Ratio |
|---|---|---|---|
| 0 | .6970 | .8485 | 1.217 |
| 1 | .7879 | .6970 | 0.885 |
| 2 | .7273 | .7273 | 1.000 |
| Mean | **.7374** | **.7576** | **1.027** |

The pre-registered bar holds in every seed (ratios .885-1.217, none below .6), but the direction is
inconsistent (one win, one loss, one tie): cycle 32's single-seed 1.22 did **not** replicate. The defensible
claim is that block-trained representations are on par with AR for this downstream classification despite
a 2.79x worse BPB - which still argues that BPB is the wrong gate for the block objective, but no longer
that the block objective is better.

## 3. Lean validation

`research/proofs/super-transformers/28_seeds.lean`: `~/.elan/bin/lean 28_seeds.lean` -> **exit 0**
(core Lean, no Mathlib).

- `all_seeds_gt`: if every seed's value exceeds `x`, then both the minimum and the sum do.
- `mean_gt`: the sum form, i.e. the numerator of the mean comparison.

## 4. Measured / modelled / open

**Measured:** corpus 4242; probe accuracies AR .697/.788/.727, block .848/.697/.727; mean ratio 1.027;
Lean 28 exit 0.

**Modelled:** at BPB 2.79x worse and downstream parity, the block objective trades likelihood for
representation shape; whether that is useful depends on the downstream task family, which one probe cannot
settle.

**Open:** a real-arm downstream test (the shipped intent arm) instead of a from-scratch tiny model;
more probe tasks; SelectorFirst LME-side (blocked).
