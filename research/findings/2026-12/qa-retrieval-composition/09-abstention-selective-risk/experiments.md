# Experiment plan

## Purpose

Test whether process-feature abstention beats agreement/confidence baselines on Rebar's LME abstention and evidence-present-abstain cases.

## Design

- **Data:** LME-S abstention subset (30) + all 4 evidence-present abstains + 200 answerable controls. Split by conversation.
- **Conditions:** (A) always answer; (B) always abstain; (C) confidence threshold; (D) sample-agreement threshold; (E) process features (retrieval saturation, minority persistence, rationale entropy); (F) E + counter-evidence probe; (G) F with conformal threshold.
- **Metrics:** selective risk at fixed coverage (0.6, 0.8, 0.9), abstention accuracy, utility vs B, AUROC, tokens.
- **Controls:** same reader; fixed k_min context; cluster bootstrap; two judges.
- **Leakage:** calibration on a held-out category-balanced split; no test data; probe trained on synthetic unanswerable/answerable pairs.

## Cheap pre-check (CPU)

From saved multi-sample outputs, compute agreement and (if rationales are saved) rationale-entropy stats for the 4 evidence-present abstains vs matched answerable cases; this needs no new inference.

## Falsifiable prediction

If agreement is insufficient, D and C tie on the unanimous-wrong subset while E/F separate it; G keeps selective risk under its bound at 0.8 coverage.
