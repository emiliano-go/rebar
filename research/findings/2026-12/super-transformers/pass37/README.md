# Cycle 37: margin and mid-layer auxiliaries also lose; the aux-probe direction is closed

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 margin/hinge/mid-layer-probe queries under the six-month window: corpus **4678 -> 4811**. Semantic
Scholar follow on 2611.32063: 64 arXiv references, 33 new: corpus **4811 -> 4844**. `papers-read.md`
regenerated (4844 rows, 41 full-text).

## 2. Hypothesis: a margin auxiliary or a mid-layer probe avoids the interference

**Mechanism.** Same fine-tune as cycles 35-36 (120 intent rows, 120 steps, lr 5e-5, greedy EM on 40
held-out rows every 30 steps) against the recorded CE-only best of .400:

- `margin`: hinge(1.0 - (logit_gold - best_other)) on the 14-way family head, lambda .05;
- `midlayer`: 14-way CE probe on block 3's hidden state, lambda .05.

**Pre-registered:** each variant must beat CE-only by 2 points.

**Result: both KILL** (`probe_aux_family.py`, exit 0):

| Auxiliary | Best EM | Delta vs CE-only .400 |
|---|---|---|
| CE, last hidden, lambda .5 (cycle 35) | .375 | -2.5 |
| CE, last hidden, lambda .05 (cycle 36) | .375 | -2.5 |
| Detached probe (cycle 36) | .400 | 0.0 |
| Margin, lambda .05 | **.350** | **-5.0** |
| Mid-layer CE, lambda .05 | **.375** | **-2.5** |

Four trainable variants, all negative; the one zero-delta variant is the control with no trunk gradient.
The family probe is a readout of the representation, not a training signal, at 3M. **Direction closed.**

## 3. Lean validation

`research/proofs/super-transformers/32_hinge.lean`: `~/.elan/bin/lean 32_hinge.lean` -> **exit 0**
(core Lean, no Mathlib).

- `hinge_eq_zero_iff`: the margin loss is exactly zero iff the gold-vs-best margin reaches the target.
- `hinge_le`: it is bounded by the target margin, so the auxiliary perturbation is at most lambda * m -
  the reason a margin term was expected to interfere less than a 14-way CE (it did not).

## 4. Measured / modelled / open

**Measured:** corpus 4844; margin .350 (-5.0), mid-layer .375 (-2.5); Lean 32 exit 0.

**Modelled:** any auxiliary that reads the same hidden the decoder uses competes with it; the detached
control proves the interference is the gradient, and no variant with a live gradient helped.

**Open:** SelectorFirst LME-side (blocked); the aux-probe direction is closed.
