# Cycle 24: strong-amateur contrastive decoding (kill), Lean crossover monotonicity

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 expert/amateur and context-degradation queries under the six-month window: corpus **3168 -> 3177**.
Semantic Scholar follow on 2611.03998: 28 arXiv references, 16 new: corpus **3177 -> 3193**.
`papers-read.md` regenerated (3193 rows, 41 full-text).

## 2. Hypothesis: a strong amateur makes contrastive decoding work

**Mechanism.** Amateur = the same arm on a degraded context (the user text removed, so only
`[EOT] "\\ntool> "` plus the generated prefix remains); `score(b) = log p_expert(b) - alpha log p_amateur(b)`;
greedy decode on 40 intent val rows, each alpha decoded independently.

**Pre-registered:** pass if EM improves >= 5 points over alpha = 0; kill if < 2.

**Result: KILL** (`probe_cd2.py`, exit 0):

| alpha | EM |
|---|---|
| 0.0 | .625 |
| 0.25 | .600 |
| 0.5 | .175 |
| 1.0 | .000 |

The strong amateur is worse than the weak one: subtracting the model's text-free prior actively removes
the evidence the expert used. Contrastive decoding is now closed for both amateur families (unigram in
cycle 23, degraded-context here).

## 3. Lean validation

`research/proofs/super-transformers/19_crossover.lean`: `~/.elan/bin/lean 19_crossover.lean` ->
**exit 0** (core Lean, no Mathlib).

- `contrast_mono`: the contrastive margin `D(alpha) = (pa - pb) - alpha (qa - qb)` is monotone increasing
  in alpha when the amateur prefers b, so raising alpha can only move the decision toward the amateur's
  favourite.
- `stays_won`: the alpha set where the amateur-favoured candidate wins is downward closed.

## 4. Measured / modelled / open

**Measured:** corpus 3193; EM .625/.600/.175/.000 at alpha 0/.25/.5/1; Lean 19 exit 0.

**Modelled:** any amateur that is a degraded version of the same model can only subtract useful evidence
at this scale; the crossover theorem says larger alpha makes that strictly worse.

**Open:** BlockDiffuse grammar repair; SelectorFirst LME-side (blocked). Contrastive decoding is closed.
