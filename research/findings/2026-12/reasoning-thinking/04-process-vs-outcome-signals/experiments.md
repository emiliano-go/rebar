# Experiments for 04-process-vs-outcome-signals

## Goal

Measure whether Rebar's exact step checks improve *repair* decisions and low-budget selection, and whether they
add anything to final-answer selection once the outcome is known.

## Design

Six arms on the composed probe (133 cases) and the BFCL subset:

- O: outcome only (accept the final tool result).
- P-plan: plan-compiler score only.
- P-step: calculator/facts/echo checks only.
- P-both: conjunction and a weighted sum (weights on dev).
- P-both + repair: when a step fails, re-bind the same clause with the failed step in context (the checked policy).
- Oracle step: a human/automated label of the first wrong step (upper bound).

Metrics: final exact match; first-error localization (does the flagged step equal the true first error?); repair
success rate; steps/tool turns spent; accepted-wrong rate. Report position-only and source-only baselines for the
localization metric.

## Procedure

1. On a dev split, fit the fusion weight and the repair threshold.
2. On test, run all arms on the same prompts and the same tool budget.
3. For the hindsight question, replay each verified trace and mark a step as necessary if removing it changes the
   final answer; compare that label with the prefix-only plan score.
4. Report paired McNemar for each arm against O, with BH correction.

## Controls and leakage

- Same prompts and tool budget across arms.
- Step labels never derived from the final answer of the test case in a way that leaks it into the prompt.
- Position-only baseline: score steps by index alone; if it matches the plan score, the score is a position artifact.
- Repair arms must not have more attempts than the control; equalize the call budget or report cost.
- Held-out BFCL questions and no trace-training overlap.

## Cheap CPU pre-check

Compute, on existing logged traces, the correlation between the plan resolved-fraction and (a) final success and
(b) first-error position. This is a few lines over JSONL logs and decides whether the plan score carries any
signal before any new run.

## Expected outcome

P-both + repair should beat O on the dependent slice and tie on single turns; P-plan and P-step should be
complementary (errors on different cases), as in 2612.19505. If the oracle step does not beat O, the traces are
too short for process feedback to matter and the repair budget should go elsewhere.
