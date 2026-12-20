# Experiments - Preference belief state

## E1 (run in-house) - flat vs belief preference store

**Data:** PersonaMem-v2 (128k) and a synthetic preference stream with reversals,
scoped preferences, and neutral items.

**Conditions:**

| id | representation |
|---|---|
| A | raw turns + similarity retrieval |
| B | LLM-written profile summary |
| C | typed preference records (value, scope, status, evidence) |
| D | C + transition records |
| E | D + request-conditioned scoring (domain/entity overlap with the request) |
| F | E + personalization guard (suppress non-current / inappropriate) |

**Metrics:** overall accuracy; per-category (Track Evolution, Revisit Reasons,
Latest Prefs, Aligned Recs, New Scenario, Shared Facts, New Ideas, neutral);
over-personalization rate (personalized when the question asks for a neutral
answer); tokens.

**Controls:** no-history and 5%-text baselines (2610.14952); same reader/judge;
report two judges.

**Prediction:** E > C on implicit-preference categories; F reduces
over-personalization errors; D > C only on evolution categories.

## E2 (run in-house) - scope inference error analysis

Sample 50 preferences with context-limited scope. Classify errors as
wrong-scope-applied, right-scope-missed, or stale-applied. This tells whether the
scope organ or the status organ is the weak link.

## E3 (plan) - as_of historical preference questions

Ask "what did I prefer before X changed?" on the synthetic stream. Compare A-F.
Prediction: only systems that keep superseded beliefs (C+) answer these; summaries
(B) and overwrite systems fail.

## E4 (plan) - guard calibration

Sweep the guard threshold and plot helpfulness vs over-personalization. PersonaMem-v3
rewards holding back; find the operating point.
