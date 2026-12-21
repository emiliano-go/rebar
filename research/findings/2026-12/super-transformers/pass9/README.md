# Cycle 9: LoRA adaptation (kill), citation-graph follow, Lean LoRA rank bound

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion under the recency rule

The harvest window is now the owner's six-month rule (`submittedDate:[202606210000 TO 202612312359]`,
applied in `arxiv_harvest.py`). This cycle added 4 queries on representation adaptation (LoRA at small
scale, parameter-efficient LMs, adapters and representation, feature whitening/anisotropy): corpus
**1470 -> 1614**.

**Citation-graph follow** (`follow_citations.py`): for three recent deep-read papers, the arXiv ids in
their references were extracted from the saved full text and resolved through the API `id_list` endpoint,
then merged with a `cited:<parent>` tag. 6 + 9 + 18 = **33 cited works added**, corpus **1614 -> 1647**;
`papers-read.md` regenerated (1647 rows, 41 full-text). Older works enter only as cited background.

## 2. Hypothesis: LoRA representation adaptation

**Mechanism.** Freeze the 3M arm, wrap `qkv` and `out` of every block with rank-4 LoRA (B zero-initialized,
so the adapted model starts exactly at the base), train with listwise CE over 10-candidate hard-negative
sets (24 rows), weight decay 0.1, lr 5e-3, evaluate every 10 steps on 12 held-out rows and keep the best
checkpoint (early stop).

**Pre-registered kill:** best held-out r@1 must exceed the raw-CE selector by >= 3 points, or absence AUC
must exceed .75.

**Result: KILL** (`probe_lora.py`, exit 0, 24,576 LoRA parameters):

| Step | r@1 | r@5 | mean rank | absence AUC |
|---|---|---|---|---|
| base (no LoRA) | **1.000** | 1.0 | 1.00 | **.833** |
| 10 | .250 | .833 | 3.58 | .083 |
| 20 | .167 | .500 | 5.67 | .083 |
| 30 | .083 | .500 | 4.92 | .000 |
| 40 | .000 | .333 | 7.00 | .000 |

Adaptation monotonically destroys held-out ranking even with rank 4, low LR, weight decay and early
stopping. This is the fifth family to fail (lookahead, layer fusion, MLP head, set encoder, LoRA) and it
matches both the earlier full-model InfoNCE collapse (.90 -> .10) and 2612.30771's resource-dependence
result: at 3M with tens of training rows, gradient-based adaptation is all drift and no signal.

**Cross-reference, not duplicated:** the sibling math-researcher result on second-moment attention
(whitening keys/queries by Sigma^-1/2 plus a learned per-head temperature: -0.23 nats whitening, -0.45
(-5.2%) with row temperature, arm anisotropy 2.33-2.69) is the zero-shot form of representation
adaptation. It is the only measured positive adaptation, and it needs no gradient steps - which is exactly
what this cycle's negative result argues for.

## 3. Lean validation

`research/proofs/super-transformers/05_lora_rank.lean`: `~/.elan/bin/lean 05_lora_rank.lean` -> **exit 0**
(core Lean, no Mathlib).

- `dot_zero_left`: a zero left operand makes the rank-r dot product zero.
- `loraCol_span`: every output column of the LoRA delta is `sum_i B j i * A i k`, i.e. it lies in the span
  of the r rows of B - a rank-4 adapter can only move the model inside a 4-dimensional subspace.
- `lora_zero`: zero-initialized B gives an exactly zero delta, so the adapted model starts at the base and
  early stopping is well-posed.

## 4. Measured / modelled / open

**Measured:** corpus 1647 (33 citation-followed); LoRA r@1 1.0 -> 0.0 over 40 steps, AUC .833 -> 0; Lean 05
exit 0; five scoring/adaptation families now fail against raw CE.

**Modelled:** with the top-3 oracle at .934-.967 and every gradient-based and post-hoc scorer below raw CE,
the remaining representation levers are gradient-free ones (whitening/temperature) and data-side ones.

**Open:** whitening + learned per-head temperature on the shipped arm (owned by the math researcher, not
duplicated here); BlockDiffuse grammar repair; SelectorFirst LME-side (blocked on saved rows).
