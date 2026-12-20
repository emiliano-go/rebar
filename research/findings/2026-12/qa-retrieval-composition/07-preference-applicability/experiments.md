# Experiment plan

## Purpose

Test whether scoped preference retrieval + standing-rules presentation raises preference-question judge scores without hurting other categories.

## Design

- **Data:** LME-S preference subset (30) plus 100 non-preference cases as control; CUPID-style instances if a local copy exists. Split by conversation.
- **Conditions:** (A) current profile retrieval; (B) raw memory top-k; (C) preferences with scope fields retrieved by applicability; (D) C + apply/restrict/omit/clarify decisions; (E) D + standing-rules block at top of context.
- **Metrics:** preference precision/recall/F1, cross-context mismatch, rubric judge, EM, judge, and control-category accuracy (to detect interference).
- **Controls:** same reader and judge; preferences rendered in fixed order; cluster bootstrap; two judges.
- **Leakage:** scope schema and prompts generic; no LME preference text used to tune the classifier; no test-time gold.

## Cheap pre-check (CPU)

Parse Rebar's stored profile entries into {statement, evidence ids, date, scope guess} with a deterministic grammar and measure how many lack scope or date; this bounds the applicability stage's input quality without model calls.

## Falsifiable prediction

If applicability is the bottleneck, (C) raises precision over (B) by >10 points while (E) raises judge by >3; if presentation is the bottleneck, (E) alone gives most of the gain (cf. 2611.22179).
