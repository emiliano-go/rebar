# 02 - SSR: speculative state replay with transactional batch commit

**Status:** Rust prototype `research/prototypes/tool/ssr` (5 tests, deterministic
benchmark); Lean invariant/termination proofs in `research/proofs/tool/Ledger.lean`
and `Rollback.lean`.

## Claim

A multi-turn tool turn should execute as a transaction. Simulate the whole
batch on a copy of the world, commit atomically only if every call succeeds, and
otherwise roll back and re-plan with the failure as evidence. Autocommit per
call is what turns one bad call into a corrupted session.

## Novelty vs prior work

- **TwinCheck** (prior scan, 2609.26911) repairs a *single* implausible call at
  the execution boundary with a negative twin. SSR decides at the granularity of
  a whole batch and commits or discards the batch as a unit.
- **StateForge [2611.38108]** uses state-change targets for synthesis and RL
  rewards; it does not gate runtime commits.
- **I-PTC [2611.01446]** keeps notebook-cell state across programmatic tool
  calls, but state is whatever the code did; there is no verified commit or
  rollback.
- **CORA [2612.07560]** learns a separate repair agent; SSR is a runtime
  protocol that any planner/repairer can feed.
- **CGAP [2610.41040]** deterministically rejects calls that break the abstract
  plan, one call at a time; SSR wraps the turn in a rollback boundary and
  accounts for the budget.
- **EffectWorld [2610.35981]** verifies effect safety of a trace by replay; SSR
  uses simulation to decide *commit*, not only to score.

The novel combination: speculative replay + all-or-nothing commit + bounded
rollback + re-planning from the discarded branch, with a proved invariant that a
rollback never changes committed state.

## Mechanism

World is a value (`records`, `balances`, `next_id`); a call is atomic and can
fail on a precondition. Calls may consume an id produced earlier in the same
batch (`IdArg::Prev(j)`), which is exactly the multi-call dependency BFCL
multi-turn exposes.

`execute_transactional`:

1. `sim = simulate(world, plan)` on a clone. `sim` records per-call
   observations, the first failure index, and the would-be final world.
2. If `sim.failure = Some((i, e))`: return `RolledBack {at: i}` and leave
   `world` untouched; the failure `(i, e, observations[0..i])` becomes context
   for the next plan.
3. Else `world <- sim.final_world`; return `Committed`.

The baseline `execute_eager` runs each call against the live world and keeps
the successful effects. A later failure therefore leaves a partial batch
committed.

The rollback budget bounds re-planning: at most `B` simulations/turn, each
simulation costs at most `k` steps, so work is `O(B*k)` calls and space is one
world copy (`O(state)`).

## Falsifiable predictions

| # | Prediction | Measurement |
|---|---|---|
| P1 | No failed batch ever changes committed state | invariant checked on every rollback; Lean `rollback_preserves` |
| P2 | Success within a fixed plan budget improves by >= 10 pp over eager | simulated tasks, paired seeds |
| P3 | Orphan records and balance drift are at least halved | final-state diff against the goal |
| P4 | B=2 rollbacks recover >= 90% of recoverable failures | sweep B in {1,2,4} |

P1 and the `O(B*k)` bound are proved; P2-P4 are measured only in the
synthetic prototype below, not on BFCL.

## Expected BFCL / LME effects

Multi-turn is one third of the official BFCL v3 score. If transactional commit
plus re-planning raises multi-turn success by 5-10 pp over a state-replay-only
harness (prior finding 02), that is **+1.7 to +3.3 pp overall** on top of the
replay gain. Live APIs with flaky/partial failures should benefit most. LME:
the hash-chained session ledger could reduce cross-session corruption; +0.3 to
+1.0 EM, unmeasured.

## Risks

- Simulation fidelity: if the world model is wrong, a "verified" batch commits a
  wrong state (the misspecified-verifier failure [2609.40027]). The prototype's
  simulator is the same code as the executor, so this risk is hidden, not
  removed.
- Rejecting a whole batch loses verified prefix work; committing prefixes is a
  design option only when the prefix is a declared subgoal.
- Simulation cost doubles CPU work per turn; at a 3M model this is cheap
  relative to inference, but for large state spaces a world copy per call is
  not.
- The model must consume the failure evidence; a 3M model may not.

## Prototype result (deterministic, seed 7)

1,000 tasks x 12 candidate plans, same pool per arm:

| metric | eager autocommit | transactional |
|---|---|---|
| task successes | 265 | **416** |
| calls executed | 37,940 | 32,223 |
| failed calls | 10,158 | 5,406 |
| orphan records left | 9,549 | **2,150** |
| dirty end states | 735 | **584** |
| batches that failed and leaked | 6,983 | **0** |
| balance drift | 88,200 | **69,420** |
| rollbacks | 0 | 5,406 |

Success 26.5% -> 41.6%, with zero failed batches leaking state. The benchmark is
synthetic and is not a BFCL score; it measures the commit policy, not model
quality.

## Proved

`StateReplay.lean`: `replay_deterministic`, `replay_append` (prefix
composition), `rollback_preserves` (a failed batch is identity on committed
state), `failed_tail_rolls_back` (no partial commit), `budget_preserves` and
`budgetWork_le`. All compile with exit 0 and no `sorry`; axiom audit in
`research/proofs/tool/VERIFY.md`.

## Reproduce

```
cd research/prototypes/tool/ssr
cargo test --offline
cargo run --release --offline --bin ssr-bench
```
