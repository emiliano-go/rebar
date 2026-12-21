# Cycle 32: downstream family classification - the block model's representations win (84.8% vs 69.7%)

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 downstream/probe queries under the six-month window: corpus **3959 -> 4102**. Semantic Scholar follow
on 2612.18111: 51 arXiv references, 31 new: corpus **4102 -> 4133**. `papers-read.md` regenerated
(4133 rows, 41 full-text).

## 2. Hypothesis: a downstream task tolerates the block model's BPB (4.1)

**Mechanism.** Train the same tiny AR and block decoders as cycle 30 (d=64, 4 layers, 1,200 steps, same
data), then probe the last-prompt hidden state with a linear 14-way classifier over the canonical tool
family, on held-out intent rows (120 rows labelled by family, 70/30 split, 400 probe steps).

**Pre-registered:** block must reach >= 80% of AR's probe accuracy to justify further block work; < 60%
kills it.

**Result: PASS, and block exceeds AR** (`probe_block_downstream.py`, exit 0):

| Arm | LM loss | 14-way probe accuracy |
|---|---|---|
| AR | 1.911 | 69.7% |
| Block | 3.184 | **84.8%** |
| Ratio (block/AR) | - | **1.22** |

The block-trained model has much worse next-byte loss (3.18 vs 1.91) yet a 15-point better linearly
probeable representation of the tool family. This is a downstream setting where BPB 4.1 is acceptable,
and it is the first result that argues *for* the block objective rather than against it. Caveats: one
seed, 36 probe-eval rows, and the AR model's last-position state may be specialized for next-byte
prediction rather than classification - the probe comparison is not a general capability comparison.

## 3. Lean validation

`research/proofs/super-transformers/27_topk.lean`: `~/.elan/bin/lean 27_topk.lean` -> **exit 0**
(core Lean, no Mathlib).

- `top1_le_topk`: top-1 accuracy is at most top-k accuracy for k > 0, so the probe's top-1 number is a
  lower bound on any top-k readout.
- `topk_mono`: top-k accuracy is monotone in k.

## 4. Measured / modelled / open

**Measured:** corpus 4133; probe accuracy AR 69.7%, block 84.8% (ratio 1.22); LM loss 1.911 vs 3.184;
Lean 27 exit 0.

**Modelled:** the block objective may act as a representation-shaping regularizer (each position must be
predictable from a bidirectional block context), which would explain better linear probes at worse BPB.
That is a hypothesis, not established.

**Open:** multi-seed replication of the probe result; a downstream task on the real arm rather than a
from-scratch tiny model; whether the block representation advantage survives at larger capacity (BPB ratio
grew with capacity in cycle 31). SelectorFirst LME-side remains blocked.
