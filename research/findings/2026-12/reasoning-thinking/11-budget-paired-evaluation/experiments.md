# Experiments for 11-budget-paired-evaluation

## Goal

Cut Rebar's reasoning latency without losing accuracy or monitorability, and prove which part of the gain is the budget versus the stop rule.

## Design

- Arm B0: full trace to a hard cap.
- Arm B1: cap at 50% of the mean length (a pure budget cut).
- Arm B2: stop head (finding 08) at the same mean length as B1.
- Arm B3: logit suppression of filler/transition bytes after answer agreement.
- Arm B4: path-level pruning of redundant plan steps.

Metrics: exact match on the composed probe; decoder steps and wall time; battery recall/precision; monitorability (hint-mention rate under hint injection); fraction of traces where the answer changed after the stop point.

## Procedure

1. For each pair of samples of the same question, fork at the proposed stop, grade stop vs continue, and swap the proposals. Report the paired difference (the Kerf statistic).
2. Match B1/B2/B3 on mean steps and compare accuracy.
3. Run hint injection with and without each compression to measure monitorability.
4. Report every arm at the same average budget, plus the full-trace reference.

## Controls and leakage

- Same questions, same grader, same checkpoint across arms.
- Budget-matched comparisons only; an arm that uses fewer steps must also be reported at the matched budget.
- Hint-injection cases paired with clean twins.
- Held-out cases for any threshold.
- Report the answer-limit rate (how often the cap is hit), as Kerf does.

## Cheap CPU pre-check

From existing logged traces, compute the distribution of "steps after the answer first becomes stable" - the redundancy available to a stop rule with an oracle. If it is small, no stop head can save much and the cap is already tight.

## Expected outcome

B3 and B4 should keep accuracy at fewer steps; B1 may lose a couple of answers; B2 should land between. The swap statistic will likely show that the stop rule's assignment is weak, so the honest recommendation is a structural cap plus filler suppression, not a learned detector.
