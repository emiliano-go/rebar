# Experiments for 07-cot-not-the-computation

## Goal

Measure how much of Rebar's answer actually depends on its emitted trace, and whether the trace stays monitorable when it is compressed or trained.

## Design

- Early-exit probe: at each trace step, force an answer and score it. This gives the "answer decodable at step t" curve (the 2612.09047 protocol) for Rebar's trace arm.
- Trace-ablation: delete a step, re-run the rest, score the answer. A step is causally necessary if the answer changes.
- Hint-injection: insert a misleading hint into the prompt; measure whether the answer flips and whether the trace mentions the hint (the 2607.09786 monitorability protocol).
- Commitment-consistency: extract the trace's commitments, ask the model in isolation, count rejects (the 2612.22117 protocol).
- Length-penalty arm: train with a token penalty (or simulate by truncation) and compare monitorability at matched accuracy.

Metrics: answer-decoding step, causal-necessity fraction, hint-flip rate, hint-mention rate, commitment-reject rate, and exact match. Slices: compound, dependent, negation, single.

## Procedure

1. Run the early-exit and ablation probes on 100 held-out cases.
2. Run hint injection with and without the trace arm; the monitor is the trace-mention check, validated on 50 hand labels.
3. Truncate traces to 50% and 30% (random sentence deletion) and repeat, to separate brevity from training.
4. Repeat all of it after any length-penalized training run, never on the test cases used to tune the penalty.

## Controls and leakage

- Same questions and same answer parser across arms.
- Hint-injection cases paired with unhinted twins; the flip rate is the difference.
- Monitor validated against human labels on a held-out subset; report its own error.
- Trace ablations must preserve syntactic validity (remove a whole step, not a token).
- No test case appears in the trace-SFT mix.

## Cheap CPU pre-check

Extract commitments from 20 existing traces and re-ask them in isolation to the same model; count rejects. This needs only the decoder endpoint and a regex for numeric/entity claims, and gives a first estimate of the 10.8% reject rate on Rebar's traces.

## Expected outcome

The early-exit curve should show the answer becoming decodable well before the end (the 18% median in 2612.09047), and trace ablation should change the answer on only a minority of steps. Hint injection should flip some answers; the question is whether the trace mentions the hint. If it does not, Rebar's trace is not a monitor and the guard must verify claims rather than trust the trace.
