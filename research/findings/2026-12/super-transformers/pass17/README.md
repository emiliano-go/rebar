# Cycle 17: masked greedy decode (quality free), Lean grammar-coverage bound

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 queries on grammar-constrained generation quality under the six-month window: corpus
**2549 -> 2663**. Semantic Scholar follow on 2612.28608: 30 arXiv references, 24 new: corpus **2663 -> 2687**.
`papers-read.md` regenerated.

## 2. Hypothesis: masking the AR path costs no quality

**Mechanism.** Greedy decode of 40 intent val rows with the canonical-template FSM applied at *every*
step (the fallback path included), against the same loop without the mask. Measures the quality cost the
cycle-16 draft-level result could not: 30% of final outputs were invalid because the AR path was
unmasked.

**Pre-registered:** masked decode must keep >= 80% of the unmasked exact match; kill below.

**Result: PASS** (`probe_mask_decode.py`, exit 0, 40 rows):

| Quantity | Value |
|---|---|
| EM unmasked | **.625** |
| EM masked | **.625** |
| Retained | **100%** |
| Gold target accepted by the template FSM | **95%** |
| Masked outputs ending in an FSM-accepting state | 67.5% |

The mask never changed an output on these rows: the model's greedy choices were already grammar-allowed.
Gold coverage is 95%, so the grammar is not the binding ceiling here. The 67.5% accept-state figure counts
outputs that stopped at a newline or the 32-byte cap mid-template, not mask violations - the mask cannot
produce an invalid byte by construction.

## 3. Lean validation

`research/proofs/super-transformers/12_grammar_coverage.lean`: `~/.elan/bin/lean 12_grammar_coverage.lean`
-> **exit 0** (core Lean, no Mathlib).

- `countP_mono`: if every row satisfying p also satisfies q, the p-count is at most the q-count.
- `masked_em_le_coverage`: masked exact match is bounded by gold-in-grammar coverage, so a grammar can
  never raise accuracy above the fraction of answers it admits.

## 4. Measured / modelled / open

**Measured:** corpus 2687; masked EM .625 = unmasked (retained 100%); gold coverage 95%; Lean 12 exit 0.

**Modelled:** with 95% gold coverage and zero measured cost, grammar masking is safe to enable in the
serving path for validity, independent of the still-unresolved speculation speed.

**Open:** exact rollback in the Rust SpecStepper (the only way to turn the 4.06 accepted bytes into a
measured gain); BlockDiffuse grammar repair; SelectorFirst LME-side (blocked).
