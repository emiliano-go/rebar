# Experiments - 06 process-level evaluation

## E1 (CPU-only, run now): failure funnel on existing logs
Already run (`/tmp/tcscan/exp_funnel.py`, see finding 03): across 7 local BFCL official runs, route is pinned at 97.0%, action at 69.0%, args at 19.5-23.2%, irrelevance at 95.4%. The ladder is stable: wrong_args ~184-198, right_route_no_action 57, right_route_wrong_action 55, no_route 7, wrong_route 5.

Implication: any intervention that does not touch argument binding or the 112 non-routed/action failures cannot move the headline much. This is exactly the attribution a process-level evaluator exists to provide.

## E2 (CPU-only, feasible now): effect declarations and destructive-call counter for Rebar's tools
Annotate Rebar's 33 registry tools with `{read|write, idempotent, destructive, footprint}` by reading their handlers, then scan any saved call logs for unrequested destructive calls and duplicate writes. Metric: destructive calls per 100 tasks, duplicate writes, redundant reads. Pure log analysis, no model.

## E3 (harness): prefix executability on BFCL v3 multi-turn
Implement the PEC metrics from 2610.40444 over Rebar's multi-turn runs: for each predicted call sequence, check each prefix for schema validity, state preconditions and argument sources. Report PEC curve, FED, TER, AUC-PEC, RR per category.
Controls: same cases across arms; task-level confidence intervals; compare against the official multi-turn score to show where they diverge.
Prediction: Rebar's multi-turn failures will be dominated by early-prefix errors (missing precondition or unbound argument), so FED will be low even when final-state success is non-zero.

## E4 (harness): format-instruction suite
Build 100 IFEval-FC-style cases for Rebar's parameter descriptions (ISO dates, no punctuation, quotes, enum casing) and score algorithmically. Baseline expectation: Rebar's rules layer handles typed fields well; the byte model's free-form arguments will be the weak point. Report per-constraint accuracy.

## E5 (analysis): replay fidelity checklist
For each saved run, record seed, model checkpoint hash, registry hash, environment fingerprint and decoder settings. Re-run 20 cases twice and report exact-match rate of the final verdicts. Pass criterion: >=95% identical. Without this, A/B deltas of 1-3 pp are not trustworthy.
