# 03 - Certainty-gated memory with decision-critical abstention (CertGate)

## Claim

A memory answer has an epistemic status - certain, undetermined, or withheld -
and the right response to uncertainty depends on whether that uncertainty can
change the next action. Gate on decision-criticality: answer when the
undetermined candidates agree on the action, spend budget on active evidence
acquisition when they do not, and abstain or ask only when the decision is
critical and the budget is exhausted. This turns `Undetermined` from a dead end
into a control signal.

## Novelty claim vs prior work

| Closest prior work | What it does | What it does not do |
|---|---|---|
| CertMem, 2612.24625 | Returns a certain answer or "not determined and why" | The reader decides what to do with the status; no decision model |
| DC-Bench / DC-Ledger, 2612.01503 | Defines decision-critical information; measures L1 recovery (57.5%) vs L2 decision use (27.9%); a training-free ledger reaches 37.5% | Measures the gap; does not build an abstention/acquisition policy on it |
| VAM, 2612.29081 | Values memory by query-conditioned marginal contribution to task utility, with a reliability assessment | Valuation, not gating; no answer-status interface |
| MemCtrl, 2612.16892 | Users want incognito/forget/withhold; systems fail 39.4-64.7% | Control, not uncertainty handling |
| Hybrid-search abstention, 2612.08363 | Abstains from retrieval when the best item is below a similarity threshold | Abstains on retrieval, not on answer uncertainty; no criticality |
| Selective-risk abstention (sibling finding `qa-retrieval-composition/09`) | Conformal calibration over process features | No decision-criticality signal, no active acquisition |

**New combination:** answer status (from certain answers) x decision criticality
(does the candidate set change the action) x budget (certified retrieval cost).
The abstention decision is `P(wrong | status, criticality) * loss > cost(abstain)`,
and the acquisition decision is the operation with the largest expected
reduction in decision loss per token. No paper crosses these three.

## Mechanism

1. **Status.** `Certain(v) | Undetermined { candidates, reason } | Withheld`
   from the support-typed memory (candidate 02).
2. **Criticality.** Given the query and the candidate set, decide whether the
   candidates induce different next actions. Cheap deterministic proxies:
   normalized-answer equality; demand-slot agreement (if every candidate fills
   the asked slot identically, not critical); tool-argument equality for BFCL.
   A learned head can replace the proxy when labels exist.
3. **Policy.**
   - Certain -> answer.
   - Undetermined, not critical -> answer the agreed projection, with the
     uncertainty recorded in the trace, not the prompt.
   - Undetermined, critical, budget left -> acquire: pick the retrieval or
     reread operation with maximum expected decision-loss reduction per token.
   - Undetermined, critical, no budget -> abstain or ask the user; withheld ->
     never answer, offer release.
4. **Calibration.** On held-out rows, fit `P(wrong | status bucket,
   criticality bucket)` and abstain when the expected loss exceeds the cost of
   abstaining. This is standard selective risk with a new feature: criticality.

## Falsifiable predictions

1. On DC-Bench-style paired trajectories, L2 paired accuracy rises from the
   best reported 27.9% to above 40% at equal L1 (57.5%), because non-critical
   uncertainty stops being answered as if it were critical.
2. Abstention rate on non-critical undetermined queries falls to near zero
   while wrong answers do not rise.
3. On LME, the abstention slice's precision rises 5-10 points and KU gains 1-3
   EM; overall EM +1 to +3.
4. Active acquisition reduces the candidate-set size per token by 1.5-3x versus
   top-k retrieval at equal token spend.
5. Falsified if the criticality signal at 3.08M parameters is at chance (no
   gain over a confidence threshold), or if the gate over-abstains and loses
   more EM than it saves in wrong answers.

## Expected effect on Rebar

- **LME:** abstention precision up, KU and temporal up; overall +1 to +3 EM.
- **BFCL:** tool-argument criticality reduces wrong-argument calls; +1 to +2.
- **Measurement:** needs a wrong-answer/abstention breakdown by status and
  criticality; EM alone cannot show it.

## Risks

- Criticality is a decision-level label and needs either a model of the next
  action or supervision. At 3.08M parameters the proxy may be the only option.
- Calibration data on the abstention slice is small; conformal guarantees are
  marginal, not per-query.
- The policy can degenerate to a confidence threshold if criticality correlates
  with status; the ablation must compare against exactly that baseline.
- No local model run was possible, so all effects are predictions.

## Evidence

Design only; no prototype. Grounded in 2612.01503, 2612.24625, 2612.29081,
2612.16892, 2612.08363 and sibling finding `qa-retrieval-composition/09`.

## Composes with

Candidate 02 supplies the status; candidate 01 supplies the cost model for
acquisition; candidate 04 supplies the adjudication tuple that makes
"misapplied" and "ignored" detectable.
