# Experiments

## Executed simulation: agreement-gate crossover

**Purpose.** Derive and check the condition under which a second opinion improves on the best single view.

**Model.** Two binary views with error rates p1, p2 and bivariate-probit error correlation rho. The gate answers when the views agree. Agreement error is `P(both wrong) / (P(both wrong) + P(both right))`.

**Command.** `python3 sim.py` (numpy + stdlib).

**Results.**

| p1 | p2 | rho | Agreement error | Best single | Helps |
|---|---|---|---|---|---|
| .3 | .3 | 0 | .155 | .300 | yes |
| .3 | .3 | .3 | .195 | .300 | yes |
| .3 | .5 | 0 | .300 | .300 | no (tie) |
| .3 | .6 | 0 | .391 | .300 | no |
| .4 | .7 | 0 | .609 | .400 | no |

**Crossover.** Under independence p2* = .495 for every p1 tested (the analytic `p2 < .5`). At rho = .3, p2* = .435 (p1=.2), .455 (p1=.3), .480 (p1=.4).

**Reading.** A second view must be better than chance, and positive error correlation tightens that. "More views" is not a monotone improvement; a weak view is worse than none.

**Limits.** Bivariate normal idealization; binary errors; no partial credit; no cost term.

## Prototype: SPLIT-style view budgeting on saved rows

**Purpose.** Choose how to spend Rebar's per-question budget across views and repair, using measured error rates rather than rules of thumb.

**Design.**

1. On a pilot of 100 cases, measure each view's error rate and the matrix of joint errors (pairwise and three-way).
2. Fit the SPLIT formula (accept/reject and top-score selection) to predict submit-correct probability for each allocation: (k1 samples from view A, k2 from view B, verifier calls v).
3. Allocate a fixed budget by predicted probability; evaluate on held-out cases.
4. Compare against fixed rules: always one view; always two; always the cheap judge.

**Metrics.** Accuracy at fixed cost; regret vs hindsight best allocation; how often the planner chooses a single view.

**Controls.** Shuffled pilot, uniform allocation.

**Falsifiable prediction.** The planner beats every fixed rule by >= 1 point on held-out cases, and it chooses a single view for at least a third of questions (those where the second view's measured p2 is near .5). If it never chooses one view, the measured error rates are too optimistic.
