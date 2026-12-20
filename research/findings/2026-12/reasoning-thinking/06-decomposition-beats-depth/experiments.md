# Experiments for 06-decomposition-beats-depth

## Goal

Measure whether Rebar's composition ceiling is set by decomposition quality or by model depth, and which plan-layer change buys the most.

## Design

- Arm D0: current plan loop (checked policy).
- Arm D1: D0 + required-call set derived from the registry (plan completeness check).
- Arm D2: D1 + typed slot dependencies (step 2 may bind step 1's value by name).
- Arm D3: D2 + per-clause decode/split with a same-tool guard.
- Arm D4: D3 + re-grounding: every observation is parsed into typed state and an empty/numberless result fails the step.
- Depth control: the same arms on the 3M decoder with damped recurrence on/off (finding 05), to show decomposition is not a proxy for depth.

Metrics: composed-probe exact match overall and by slice (compound, dependent, negation, single); steps and tool calls; false answers; battery recall/precision; BFCL overall.

## Procedure

1. Implement each arm behind a flag; no behavior change when off.
2. Run the 133-case probe and the 400-case BFCL subset with >=3 fresh seeds of the probe generator.
3. Attribute: compare each arm with its immediate predecessor (paired McNemar, BH over four comparisons).
4. Run the depth control on the dependent slice, where composition matters most.

## Controls and leakage

- Same cases and same tool budget across arms; report calls when they differ.
- Fresh-seed probe generation disjoint from any trace-training data.
- The dependent slice is scored by exact expected values, not by the model's own rationale.
- Battery and abstention suites as regression gates.
- If a change increases calls, report accuracy at matched calls as well.

## Cheap CPU pre-check

Run the rules-only pipeline on the 133 cases with each split policy (never split, split when tools differ, hybrid) and compare. This needs no model and shows how much of the gain is available from decomposition alone - the frozen-plain row in `research/THINK.md` suggests roughly 35/133 without traces, 37 with the split.

## Expected outcome

D4 should beat D0 on compound and dependent slices; the depth control should show no interaction (recurrence on/off does not change the ordering). If D3 does not beat D1, the bottleneck is decode quality rather than plan structure, and effort should go to verified compound data.
