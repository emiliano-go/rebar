# Experiments - 03 argument provenance and state ledger

## E1 (CPU-only, run now): funnel analysis of Rebar's local BFCL official runs
Script (`/tmp/tcscan/exp_funnel.py`) reads the local result JSONs and prints the route -> action -> args funnel and failure ladder.

```
python3 /tmp/tcscan/exp_funnel.py
```

Result (2026-12-19), stable across 7 files:

```
bfcl-official-w04-base.json  n=400 route=97.0 action=69.0 args=23.0 irrel=95.4
  cond[a|r]=71.1 cond[args|a]=33.3
  ladder: wrong_args=184, right_route_no_action=57, right_route_wrong_action=55, no_route=7, wrong_route=5
```

Conclusion: argument binding is ~60% of failures. A state ledger that lifts args|action from 33% to 55% would move args from 23% to ~38% on this subset, with larger expected gains in multi-turn where the baseline is 0%.

## E2 (CPU-only, feasible now): provenance ledger unit tests
Write a pure-Python reference of the ledger (append, supersede on mutation, staleness check) and property-test it with Hypothesis-style random sequences:

1. never bind an argument to a superseded entry;
2. every accepted call has all required args bound and fresh;
3. an unbound required arg always yields exactly one of `ask` / `retrieve` / `decline` with a named reason.

Metrics: violation count (must be 0), ledger size per 100 turns, lookup cost. This validates the rule before any Rust implementation.

## E3 (harness, needs Rebar model): BFCL multi-turn A/B
Arms: (a) baseline Rebar, (b) ledger only (provenance enforced, no ask gate), (c) ledger + pre-call gate, (d) ledger + gate + destructive confirmation.
Datasets: BFCL v3 multi-turn (base, miss_func, miss_param, long_context) and the local official 400-case subset.
Metrics: official multi-turn accuracy per category, plus effect-aware metrics (unrequested destructive calls, duplicate writes, surplus steps) computed with the CAREFUL-style replay described in 06.
Controls: identical cases and decoding; paired bootstrap over tasks; report official and effect-aware scores side by side because the official checker does not reward confirmation.
Prediction: (c) gains most on miss_param; (b) gains on base; (d) may lose official points but should sharply cut destructive calls.

## E4 (harness): staleness stress test
Construct 50 scripted dialogues where a value is read, then the entity is mutated, then the old value is requested. Measure the share of calls that reuse the stale value. Baseline vs ledger arms. Pass criterion: 0 stale reuse in the ledger arm.
