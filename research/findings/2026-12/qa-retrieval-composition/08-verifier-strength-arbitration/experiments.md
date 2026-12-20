# Experiment plan

## Purpose

Find which verifier tier actually repairs Rebar answers without breaking correct ones.

## Design

- **Data:** 200 LME-S dev cases with 4 sampled reader answers each; BFCL dev subset with 4 sampled tool calls each.
- **Conditions:** (A) majority vote; (B) self-verification by the same model; (C) deterministic validator (LME: date/number normalization and consistency with cited evidence; BFCL: JSON schema, types, enums, required args); (D) probe head on hidden states; (E) stronger external checker, free-form; (F) E with the ESV-style structured rule.
- **Metrics:** LME EM/judge and repairs vs regressions; BFCL AST/executable accuracy and per-argument accuracy; tokens per decision.
- **Controls:** identical candidate pools across selectors; disagreement gate on; cluster bootstrap; two judges for LME.
- **Leakage:** verifier prompts and probe training on synthetic/owned data; no test answers; no BFCL test functions.

## Cheap pre-check (CPU)

Run the deterministic validators over any saved BFCL predictions and LME answer strings: JSON-schema/type check, date parse, numeric tolerance, and answer-in-evidence check. These are pure functions and give an upper bound on tier-1 repairs with zero model cost.

## Falsifiable prediction

If the checker matters, E > A on both, B <= A, and F does not beat E; if validity is decidable, C captures most of E's gain on BFCL at near-zero cost.
