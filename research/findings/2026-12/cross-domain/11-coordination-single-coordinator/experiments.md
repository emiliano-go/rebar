# Experiments

## Hypothesis
For Rebar's multi-step tasks, one coordinator with typed specialist returns
outperforms the same organs arranged as peer agents, and an isolated critic
improves repair without increasing answer drift.

## Test plan on Rebar
- Datasets: BFCL v3 multi-turn; AppWorld-style tasks if available; a synthetic
  shared-resource task (two goals competing for one budget).
- Arms: (a) coordinator only; (b) peer agents with communication; (c) peer agents
  without; (d) coordinator + isolated critic; (e) coordinator + critic with full
  history.
- Metrics: task success, group welfare (both goals satisfied), tool calls,
  override/fabrication counts (from traces), latency.
- Controls: same total tool budget and same underlying model for all arms; same
  prompts except the coordination structure.
- Leakage: none (tasks are generated), but the critic must not see the gold answer.
- Expected: (a) >= (b) on success, (d) > (e) on repair quality.

## Executed CPU experiments
None. The synthetic shared-resource task can be implemented as a deterministic
Rust/Python environment and run with any local model, including a 3M model - it is
cheap enough to repeat 100 times per arm.
