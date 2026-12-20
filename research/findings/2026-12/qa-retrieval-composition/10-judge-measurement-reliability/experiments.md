# Experiment plan

## Purpose

Establish the noise floor of Rebar's judge before attributing small LME deltas to an organ.

## Design

- **Data:** 150 LME-S dev answers from Rebar, stratified by category; 50 with EM=1 and judge=no, 50 with EM=0 and judge=yes, 50 agreeing.
- **Conditions:** (A) official judge prompt; (B) same judge with reversed anchors; (C) same judge, anchors averaged; (D) two independent judges; (E) deterministic proxy (gold-in-response, normalized date/number match).
- **Metrics:** agreement with human labels on the 150 (blind, one annotator); floor-normalized reversal deficit; judge-pair disagreement; correlation with EM proxy.
- **Controls:** identical answers and order; repeated pass for the floor; two anchor directions.
- **Leakage:** none - evaluation only; do not tune judge prompts on test.

## Cheap pre-check (CPU)

Run the deterministic proxy and the answer-normalization comparison on saved answers: how many pairs flip between exact match, normalized match (case/date/number/unit), and substring match. This needs no model and quantifies the judge-yes/EM-no gap's lower bound.

## Falsifiable prediction

If the judge is noisy, the reversal deficit exceeds 0.05 for the local judge and the two judges disagree on >15% of cases; the deterministic proxy will explain a substantial share of judge-yes/EM-no pairs (dates/units/paraphrase).
