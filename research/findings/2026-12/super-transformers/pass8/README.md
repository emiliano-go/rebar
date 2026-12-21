# Cycle 8: set-level scoring (kill), Lean permutation invariance, fresh ingestion

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh arXiv ingestion

4 queries (set transformer, listwise reranking, permutation equivariant, query conditioning): corpus
**1318 -> 1470** records; `papers-read.md` regenerated (1470 rows, 41 full-text).

## 2. Hypothesis: SetListwise scoring (not a per-candidate function)

**Mechanism.** The frozen arm supplies per-candidate features `[span-mean h, h before span, CE]`; a
permutation-equivariant set encoder (one multi-head self-attention block over the K candidates, then a
linear score) lets each candidate's score depend on the other candidates; trained with listwise
cross-entropy. This is a scoring mechanism that is not a function of one hidden state alone.

**Pre-registered:** on hard-negative sets, r@1 must beat the raw-CE selector (.8625) by >= 5 points; kill
if r@1 <= raw CE. Absence AUC target > .6375.

**Result: KILL** (`probe_setlistwise.py`, exit 0, 20 held-out rows, K=25):

| Scorer | r@1 | r@5 | mean rank | absence AUC |
|---|---|---|---|---|
| Raw CE (no training) | **.90** | 1.0 | 1.10 | (measured .6375 earlier) |
| SetListwise (set encoder, 400 steps) | .80 | 1.0 | 1.35 | .20 |

The set encoder does not beat the model's own likelihood and its absence score is inverted. This is the
fourth learned scoring family to lose to raw CE (lookahead .410, layer fusion .430, MLP head .75,
set encoder .80 vs raw .90): the frozen representation's own CE is the best post-hoc scorer measured.
The remaining lever is adapting the representation (training), not re-scoring it.

## 3. Lean validation

`research/proofs/super-transformers/04_set_invariance.lean`: `~/.elan/bin/lean 04_set_invariance.lean`
-> **exit 0** (core Lean, no Mathlib).

- `perm_sum`: summing a mapped list is invariant under permutation of the list - the DeepSets pooled
  form the set encoder relies on.
- `perm_of_sum_ne`: if the pooled sums differ the candidate multisets cannot be permutations, so a
  set-level score cannot be attributed to candidate order (the contrapositive).

## 4. Measured / modelled / open

**Measured:** corpus 1470; SetListwise r@1 .80 vs raw CE .90 (kill), absence AUC .20; Lean 04 exit 0;
four scoring families now below raw CE.

**Modelled:** with the top-3 oracle at .934-.967 and every post-hoc scorer below raw CE, the only untested
family is representation adaptation (adapter/LoRA trained with a stable objective and early stopping),
which the full-model InfoNCE collapse (.90 -> .10) and 2612.30771's resource-dependence result both
caution against.

**Open:** representation-adaptation probe (LoRA rank 4, low LR, early stop) is the next cycle's test;
BlockDiffuse grammar-repair; SelectorFirst LME-side (blocked).
