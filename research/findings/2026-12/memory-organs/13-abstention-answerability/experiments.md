# Experiments - Abstention

## E1 (run in-house) - abstention audit on Rebar

On the LongMemEval-S abstention subset (and LoCoMo Cat 5 if available):

- label each answer `answered` / `abstained` / `ambiguous`;
- cross with correctness (judge + human spot check of 30);
- report the 2x2: abstained on unanswerable (good), answered on unanswerable
  (bad), abstained on answerable (over-abstain), answered on answerable.

## E2 (run in-house) - sufficiency signals ablation

For each candidate signal (unresolved conflict, uncovered requirement, missing
authority, boundary cut, missing hop), compute its individual precision for
predicting "unanswerable". Combine greedily and plot the precision-coverage
curve against the best retrieval score alone.

**Prediction (2610.24030):** structural signals beat the top score baseline
(AUPC 0.785 vs 0.736), and the combination beats any single signal.

## E3 (run in-house) - policy variants

Three policies: binary refuse; caveated answer; clarification question. Evaluate
on answerable and unanswerable items separately. Choose per-type policies from
the results, not one global rule.

## E4 (plan) - conflict-preserving vs collapsed store

Build the same history twice: (a) conflicts preserved as objects, (b)
last-write collapse. Measure accuracy, abstention safety (fraction of answers on
unanswerable items), and correction success after the user says "no, the old one
was right". StateFuse found accuracy ties but safer abstention/correction.
