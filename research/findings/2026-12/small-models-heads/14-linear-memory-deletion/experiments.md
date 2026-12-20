# Experiments for 14-linear-memory-deletion

## Goal
Decide whether Rebar needs a deletion primitive for its memory organ, or whether rebuild-from-archive is enough.

## Design
- Arm A: archive-only memory (delete = drop the note; state rebuilt per query).
- Arm B: state cache + Unwrite-style low-rank deletion.
- Arm C: state cache + full rebuild on deletion.
- Metrics: answer accuracy after k deletions, latency per deletion, memory overhead, drift on unrelated questions.

## Procedure
1. Write a set of facts into memory; ask questions until all are answered.
2. Delete facts one at a time (k = 1, 5, 20) and re-ask.
3. Measure residual influence: does the model still answer with the deleted fact when asked directly and indirectly?
4. Compare latency and accuracy.

## Controls and leakage checks
- The deleted fact must not be recoverable from any other archive entry (insert unique facts).
- Ask indirect questions (paraphrase, multi-hop) to catch residual influence.
- Verify the deletion is exact for A (store-level) and measure the error for B.

## Cheap CPU pre-check (feasible now)
Simulate a linear-associative memory with numpy: write N key-value pairs, delete one with (a) naive subtraction, (b) the record-free difference, (c) rebuild; measure residual leakage on the deleted key and interference on the others. Command sketch:
`python3 unwrite_toy.py --pairs 32 --dim 64 --deletions 5`.
This quantifies how much naive subtraction leaks versus the maintained difference state.

## Expected outcome
For Rebar, A is likely sufficient and cheapest unless deletions are frequent during generation. B matters only if the state cannot be rebuilt within the latency budget.
