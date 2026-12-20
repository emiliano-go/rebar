# Experiment plan

## Purpose

Test whether fact-level verify-edit improves composed answers over answer-level judging, and whether clause bookkeeping preserves intent.

## Design

- **Data:** 150 LME-S dev cases whose gold answers are sentences (temporal, multi-session, preference), split by conversation.
- **Conditions:** (A) one-shot answer; (B) answer-level verify + regenerate; (C) atomic-fact verify with binary verdict; (D) C with 3-way verdict + re-retrieval on irrelevant; (E) D + clause-mapped editing (no full regeneration); (F) E but verification against summaries instead of source spans.
- **Metrics:** judge, EM, Attr_r/Attr_p-style source attribution, intent preservation (clause overlap with the draft), edits per answer, tokens/calls.
- **Controls:** same reader/checker; fixed evidence set; cluster bootstrap; two judges.
- **Leakage:** decomposition prompts generic; no LME answers in prompts; verifier trained on synthetic claims.

## Cheap pre-check (CPU)

Implement the clause-fact mapping and edit backtracking as deterministic text operations on 30 saved answers; measure how many edits preserve clause boundaries and how many would change unrelated content. No model needed.

## Falsifiable prediction

If fact-level verification is the lever, D/E beat B on judge by >3 points at 2x calls; if provenance is the lever, E beats F by >10 points on attribution while judge is similar.
