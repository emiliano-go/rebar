# Multi-turn is state replay: over half the items cannot be solved without seeing tool results

**Claim.** The 0/800 multi-turn score is at least half a harness gap. The local
official driver documents that it "does not feed tool results back because
Rebar's surface has no place for them". Measured on the official v3 data, 54%
of multi-turn items contain at least one turn whose gold argument is literally a
value produced by an earlier tool call, and 25.7% of scored turns are like that.
That is a lower bound from exact string matching; the true share is higher
because state also changes without appearing verbatim in arguments.

## Mechanism

BFCL multi-turn gives the model a scripted user dialogue and a per-turn function
catalogue. The official checker executes the model's calls against a simulator
initialized from `initial_config`, then after every turn compares the simulator
state and the returned responses to a ground-truth execution of the gold calls.
The model is expected to see what its calls returned - that is the only way to
know a directory was created, a record id, or the output of `grep`.

Rebar's driver runs one Rebar step per user turn, adds holdout functions at
their turn as the official loop does, but never shows the observation. Each
later turn is therefore a fresh single-turn problem whose state is hidden.

## Evidence

Measured from `BFCL_v3_multi_turn_*.json` plus `possible_answer/`, executing
gold calls through the official simulator (`/tmp/bfcl_scan/dep2.py`):

| Category | Scored turns | Turns with observation-derived arg | Items with >= 1 such turn |
|---|---|---|---|
| base | 742 | 191 (25.7%) | 108/200 (54.0%) |
| miss_func | 742 | 190 (25.6%) | 108/200 (54.0%) |
| miss_param | 742 | 188 (25.3%) | 107/200 (53.5%) |
| long_context | 742 | 194 (26.1%) | 110/200 (55.0%) |

Across all gold arguments, 12.1-13.4% are literally copied from a prior
observation, 52-53% are literally present in the user utterance, and 34.5% are
neither (computed or reformatted values - the dependency is underestimated).

Structure: 3.7 turns/item in base and long_context, 4.7 in miss_func/miss_param;
1.2-1.6 calls/turn on average, up to 34; 28-36% of turns need more than one call.

Related paper results:

- StateForge uses state-change supervision for synthesis, SFT filtering and RL
  rewards, and reaches 27.25 BFCL-v3 multi-turn at 4B [2611.38108].
- StateAlign builds an explicit task state and trains state-contrastive
  decisions; Qwen3-8B multi-turn moves 45.5 -> 55.2 and tool hallucination
  drops [2611.16304].
- TwinCheck repairs a single implausible call at the execution boundary using a
  negative twin; +13.2 pp on 159 BFCL v4 multi-turn tasks [2609.26911].
- Prefix executability shows terminal success can hide invalid intermediate
  calls, and that plan-conditioned executors look better on success but worse
  on prefix reliability [2610.40444].
- CORA learns a separate repair agent from counterfactual rollouts instead of
  retraining the executor [2612.07560].

## Why it matters for Rebar

The harness already executes model calls to check them; it just discards the
returned strings. Feeding them back is the single largest available point gain
because multi-turn is a full third of the score and is currently zero. A
realistic ladder:

- Feed observations, keep everything else: the 46% of items with no literally
  observation-derived argument become winnable on the binding axis (state
  tracking may still be needed).
- Add a state ledger (entities created/renamed/deleted, ids, last outputs) and
  a per-turn "what changed" summary: covers the argument values that are
  reformatted rather than copied.
- Add the ask-turn rule (finding 03) and holdout-function injection from the
  official catalogue.

Even a modest multi-turn score of 25 is +8.3 overall; 40 is +13.3.

## What transfers to 3M Rebar+rules, what does not

- Transfers: observation replay, a deterministic state ledger, typed
  observation formatting, and prefix validation (does this call make sense
  given the state?).
- Transfers: treating the gold state diff as a verifier for development data.
- Does not transfer: state-contrastive RL, 4B-scale SFT, negative-twin
  verifiers that need a generative model. At 3M the state machine must live in
  rules; the model can only fill slots from the text it is shown.

**Confidence:** high for the harness gap and the lower bound; medium for how
much score replay recovers. **Effort:** M.
