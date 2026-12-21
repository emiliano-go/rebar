# 21 - Prefix predictability is the gate for idle-time prefill: ~15% on BFCL queries

**Cycle 6. Measurement that qualifies finding 20. Expected effect on 20: not promising for single-turn tool traffic, still promising for append-only agent sessions.**

## Claim
Idle-time prefix speculation (20) assumes a large fraction of the next prompt is predictable before it arrives. On real user queries the *incremental* part is not: across the 400 BFCL queries used by the grammar test, the longest common prefix with any other query has mean 15.1% (p50 12.8%, p90 25.8%), and the previous query shares only 2.9% on average. The boilerplate (system prompt, tool schema) is predictable, but ordinary prefix caching already retains it.

## Cross-domain evidence
- Premix (2612.17776): agent traces have 96.4% reusable prompt tokens, but that reuse is *history*, which a prefix cache already captures.
- Mark Now, Sweep Later (2612.28038): retained context is priced; speculative retention must beat its memory cost.
- super-decode 05 and 09: prefix capacity is a prefill lever, and validity-tagged pages are the admission unit.
- super-decode 20: the simulation's q=0.85 was an assumption, not a measurement; at q~0.15 the TTFT gain shrinks toward the noise of one step.

## Novelty vs prior work
Predictability of the *next request* is usually assumed from trace reuse statistics. This separates the already-cached stable prefix from the genuinely new bytes and measures the latter on a public tool-calling query set: an oracle nearest-neighbour bound of 15% is low enough to change the verdict.

## Mechanism
LCP over all query pairs (oracle nearest neighbour), over arrival-adjacent pairs, and over the trie of shorter prompts. Script: `prototypes/super-decode/idle-prefill/prefix_predictability.py`.

| predictor | p10 | p50 | p90 | mean |
|---|---|---|---|---|
| previous query | 0.000 | 0.000 | 0.112 | 0.029 |
| nearest other query (oracle) | 0.024 | 0.128 | 0.258 | 0.151 |
| trie of shorter queries | 0.031 | 0.127 | 0.229 | 0.137 |

## Expected effects
- Single-turn tool traffic: q~0.15, so the p50 TTFT gain falls from the simulated 3-4x to roughly 1.1-1.3x. Not worth the memory.
- Append-only agent sessions: the next prompt starts with the previous prompt, so q is the history fraction (high by construction). Finding 20 survives only there, and that case is already served by prefix caching when the previous prompt is still resident.
- The marginal case for 20 is a *cold* session resuming after eviction: the history must be re-prefilled, and idle-time speculation could restore it before the call.

## Falsifiable predictions
1. On multi-turn agent traces, the reuse fraction of the next prompt against the previous one is >=0.8; on single-turn query sets it is <=0.2 (measured here: 0.029).
2. Idle-time speculation beats plain prefix caching only when the previous prefix was evicted (cold resume); when it is resident, the gain is zero.
3. A template/plan predictor cannot exceed the oracle nearest-neighbour bound by much: 15% on BFCL queries.

## Implementation sketch and risks
Before any speculative prefill, measure per-trace: next-prefix reuse vs previous prompt, cache residency at arrival, and eviction rate. Gate the mechanism on the cold-resume fraction. Risks: overfitting to a trace where history happens to be resident; memory held by predictions that never arrive; the BFCL query set is not an agent session trace.

## Update: multi-turn sessions (cycle 42)

On 1,707 DSH sessions / 314,617 calls, next-prefix reuse is 98.03% aggregate (p50 99.86%), versus 15.1% oracle on 400 single-turn BFCL queries. The workload distinction in this finding is confirmed: predictability is high for append-only multi-turn sessions and low for independent single-turn queries. It did not rescue finding 20, because plain prefix caching captures the same reuse more cheaply (see 20's final status).
