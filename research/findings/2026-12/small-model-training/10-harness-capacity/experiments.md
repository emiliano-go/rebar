# Experiments for 10-harness-capacity

## Goal
Measure the marginal value of each deterministic harness layer in Rebar, at fixed model, to decide where the next unit of engineering goes.

## Design
- Factor: harness layer `H in {none, typed_intents, +grounding, +coverage_contract, +acceptance_check, +budgeted_control}` added cumulatively (the Keel ablation shape).
- Fixed: the 3.08M decoder and organ, the evaluation items, decoding.
- Primary: LME EM/F1 (official), BFCL v3 overall.
- Secondary: hallucination rate (asserted values not in evidence), abstention rate, latency.

## Procedure
1. Evaluate the current system as H0 (baseline).
2. Add one layer at a time, re-evaluating the same 118+ items at each step (use a larger held-out set if available).
3. Report accuracy and hallucination per layer, with item-bootstrap intervals.
4. Reverse the order (leave-one-layer-out) to check that the ranking is not an order artifact.

## Controls and leakage checks
- Same model weights for all conditions; only the harness changes.
- Items never used to design the layer.
- Acceptance checker must be model-free (no LLM judge) to count as deterministic.
- Report unanswerable items separately: a harness that raises accuracy by guessing is worse.

## Cheap CPU pre-check (feasible now)
The acceptance-check layer is testable without a model: take 200 recorded answers with their execution
traces and count how many asserted values fail a copy gate against the trace. This measures the
hallucination rate the checker would catch, in minutes, with no model call. (Not run here: needs the
recorded traces from Rebar's journal.)

## Expected outcome
Typed intents and grounding should give the largest gains at 3M (the 2612.27703 pattern: the smaller the model, the bigger the harness gain). Acceptance checks should mainly reduce hallucination, not raise EM. A null for a layer means it is already covered by the rules router.
