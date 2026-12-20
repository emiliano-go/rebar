# Experiments - Controls

## E1 (run in-house, cheap) - equal-budget ablation table

For every new Rebar organ, produce a 2x2: {organ off, organ on} x {budget k,
budget k + delta}, where delta is the number of slots the organ consumes.

- **Metric:** EM/F1 and judge score; paired per-item deltas with a bootstrap CI.
- **Pass criterion:** organ-on at k beats organ-off at k by more than the
  organ-off at k+delta improvement (i.e. the organ is not just buying slots).
- **Why:** Proxiima's +2.28 points vanished at equal slots.

## E2 (run in-house) - aggregation audit

Recompute every Rebar LongMemEval number under micro and macro aggregation and
per question type. Report the range. Prediction from 2612.28614: 0.1-8 points.

## E3 (run in-house) - last-write resolver baseline

Implement a deterministic "newest statement per key wins" resolver over the
memory store and evaluate it on the Conflict-Resolution-style subset of Rebar's
suites. If it captures most of the score, the suite is bookkeeping, not
composition, and should be reported as such.

## E4 (run in-house) - baseline ladder

For each benchmark, run: no memory, full context (truncated to the model's
window), naive RAG over raw history, BM25-only, and Rebar. Report tokens for each.
This mirrors VERNIER's Table 1 and RAW-RAG's protocol and makes Rebar's gain
attributable.

## E5 (plan) - scale-conditioned reliability

Hold the evidence for each query fixed and add irrelevant sessions 1x, 4x, 16x.
Measure accuracy and memory calls per query. Report the "usable-scale boundary"
where reliability drops below target (protocol from 2605.07313). This is more
informative for long-horizon claims than a single fixed-snapshot score.
