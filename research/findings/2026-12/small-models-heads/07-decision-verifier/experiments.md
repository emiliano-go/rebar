# Experiments for 07-decision-verifier

## Goal
Measure how much tool-call harm a deterministic verifier removes in Rebar, and whether a small
probabilistic head adds anything over it.

## Design
- Arm A: base tool policy.
- Arm B: A + deterministic plan checker (types, tool existence, data-flow, safe/danger, state preconditions).
- Arm C: B + learned confidence head with fixed threshold.
- Arm D: C + SkipStop-style "answer unchanged" stop rule.
- Metrics: BFCL overall, harm rate (invalid/dangerous calls executed), help:harm, tool recall, reviewer calls/turn, tokens/turn.

## Procedure
1. Log Rebar's tool calls on BFCL practice tasks; classify failures into type errors, unknown tools,
   bad data refs, wrong tool, unsafe call. Measure the ceiling of deterministic checks first.
2. Implement the checker as a pure Rust function with unit tests for each rule.
3. Train C's head on the same logs with labels from execution outcomes (no gold plan).
4. Evaluate D separately: fraction of turns where the answer distribution is unchanged after thinking.

## Controls and leakage checks
- Checker must not see gold answers or BFCL checker state; only the plan and the environment state.
- Evaluate harm with the same definition as the paper (invalid calls executed), and report per category.
- Multi-seed for C; deterministic checks need no seeds but need a rule-fire audit.
- Verify no rule fires only on eval-specific patterns (over-fitting the checker to BFCL).

## Cheap CPU pre-check (feasible now)
Type-check a sample of logged tool calls offline: parse JSON calls, validate against a tool schema,
count how many are invalid and of which kind. Command sketch:
`python3 check_calls.py --calls logs/calls.jsonl --schema tools.json --report by_kind`.
This gives the deterministic ceiling before any training.

## Expected outcome
B should remove most invalid-call harm with no relevance loss. C should add a little on ambiguous calls but may be noise at 3.08M. D should cut tokens with a small accuracy risk.
