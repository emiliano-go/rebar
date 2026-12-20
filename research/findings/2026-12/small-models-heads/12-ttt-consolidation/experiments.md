# Experiments for 12-ttt-consolidation

## Goal
Test a continual-consolidation organ on Rebar: fit a tiny adapter from verified trajectories, keep it only if a held-out probe improves.

## Design
- Arm A: no learning from experience (frozen).
- Arm B: retrieval of past trajectories as in-context examples (memory without consolidation).
- Arm C: consolidator that fits rank-4 LoRA on verified successes.
- Arm D: C but trained on mixed success/failure trajectories.
- Arm E: C with query-conditioned write gating (only consolidate when the current query matches stored experience).
- Metrics: BFCL overall, LME EM, probe accuracy after each consolidation round, wall-clock per consolidation, drift (performance on old tasks after new consolidations).

## Procedure
1. Collect a stream of tasks with verifiable outcomes (BFCL checker is ideal).
2. After every K successes, run M optimizer steps on the stored trajectories; validate on a fixed probe; commit or roll back.
3. Measure the gain curve vs K and vs adapter rank.
4. Compare B and C at equal inference cost to separate "better examples" from "weights".

## Controls and leakage checks
- Probe set is disjoint from the consolidation stream and never used for the update.
- Rollback on probe regression (prevents drift).
- Verify no eval task appears in the trajectory store.
- Report per-seed spread and the number of committed vs rejected adapters.

## Cheap CPU pre-check (feasible now)
A ridge-regression analogue of consolidation: store many (x, y) task examples, fit a low-rank correction to a frozen linear model, and compare to in-context k-NN at matched inference cost. Command sketch:
`python3 consolidate_toy.py --tasks 200 --rank 4 --probe 50`.
This measures whether weight consolidation beats example retrieval when the number of stored tasks grows.

## Expected outcome
If the papers transfer, C should beat B once the trajectory count is large, D should be more robust than C, and E should reduce wasted consolidations. If B always wins, the retrieval organ (finding 02) is sufficient and no continual learning is needed.
