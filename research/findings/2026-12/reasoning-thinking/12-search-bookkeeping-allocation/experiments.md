# Experiments for 12-search-bookkeeping-allocation

## Goal

Reduce wasted plan retries by changing what the loop counts, where it branches and how it allocates its small budget.

## Design

- Arm S0: current retry policy (retry the failed clause, max 3 attempts, stop on identical call).
- Arm S1: semantic-state dedupe - a retry count keyed on (goal, resolved slots, pending slots), shared across paraphrases.
- Arm S2: S1 + counterfactual branch choice - among failed steps, retry the one whose alternative changes the downstream answer most (measured by a short replay).
- Arm S3: S2 + dispersion allocation - if candidate calls from a state are near-identical, expand one and move the budget to another state.
- Arm S4: S3 + prefix pruning - do not execute a branch whose plan score cannot resolve the goal.

Metrics: composed-probe exact match; tool calls; duplicate retries; latency; battery and abstention suites.

## Procedure

1. Log 300 failed turns with the retried calls and the final outcome.
2. Compute the duplicate rate under the semantic key; if it is low, stop (S1 has nothing to do).
3. Implement S2-S4 behind flags and run the 133-case probe with >=3 seeds.
4. Paired comparisons against S0, with calls reported.

## Controls and leakage

- Same case set and same retry cap; report both accuracy and calls.
- Counterfactual probes count against the retry budget (or are reported separately).
- Semantic keys must not include the gold answer.
- Held-out cases for any threshold.
- Battery and abstention regression gates.

## Cheap CPU pre-check

Cluster logged retried calls by normalized argument text and count how many retries are exact or near duplicates. This is a pure log analysis and decides whether dedupe is worth implementing.

## Expected outcome

If duplicate retries are common, S1-S3 should cut calls with flat accuracy. If they are rare, the retry budget is already well spent and the next lever is the plan's initial call quality, not the search.
