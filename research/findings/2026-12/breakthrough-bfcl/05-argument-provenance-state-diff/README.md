# Argument provenance plus state-diff verification is the transferable core of the strong-model results

**Claim.** Across synthesis, RL and repair papers the mechanism that keeps
recurring is not "more reasoning": it is tracking where every argument value
comes from and verifying the state change a call produces. This is exactly the
part of the literature that can be implemented as rules in a 3M harness, and it
targets Rebar's dominant failure (arguments 19.5-23.2%, about 60% of failures
classified wrong_args).

## Mechanism

For each call, each argument gets one source label:

- `UTTERANCE` - a literal span of the current or earlier user text.
- `OBSERVATION` - a value returned by an earlier tool call.
- `DEFAULT` - declared by the schema.
- `COMPUTED` - derived by a deterministic rule (path join, index, count).
- `UNRESOLVED` - none of the above.

Emit only if every required argument is resolved. After execution, record the
state delta (entities created/renamed/deleted, ids, counters) and re-check the
next call against it. A validator that can fail is what changes behavior; a
registry that merely lists tools does not.

## Evidence

- ToolWeave [2605.12521]: a planning stage that explicitly tracks parameter
  provenance reduces hallucinated parameters and tool names; Llama-3.1-70B
  fine-tuned on it reaches 39.75 on BFCL-v3 multi-turn versus 23.50 on ToolFlow
  data, with 45% more multi-step interactions.
- StateForge [2611.38108]: state-change targets make task/target consistency
  checkable; exact state matching filters SFT trajectories and shapes RL
  rewards; 4B reaches 27.25 BFCL-v3 multi-turn.
- StateAlign [2611.16304]: explicit task state plus state-contrastive rewards
  raise Qwen3-8B BFCL v4 multi-turn 45.5 -> 55.2 and lower tool
  hallucination.
- TwinCheck [2609.26911]: a trace-grounded negative twin, accepted only when
  the pairwise verifier prefers it in both orders, repairs one call at a time;
  +13.2 pp on 159 BFCL v4 multi-turn tasks across 37 rescues.
- CORA [2612.07560]: repair as an independent capability, learned from
  counterfactual rollouts with paired terminal outcomes.
- Prior scan finding 03 (`tool-calling/03-argument-provenance-state-ledger`)
  reached the same conclusion from SAP/StateForge/StateAlign/CAREFUL.

Local context: the full schema for a simple or parallel item is 500-1400
characters with 2-3 parameters per function. Context is not the constraint;
binding is.

## Why it matters for Rebar

The rules layer can own source tracking without any model change:

1. Parse the user turn into spans (quoted strings, numbers, dates, entities).
2. For each required parameter, try schema name match, then unit/type match,
   then prior observation, then default.
3. Refuse to emit when required arguments are unresolved (finding 03).
4. Validate type/enum/format and, where the environment is executable,
   existence and id membership before emitting.
5. On validator failure, repair once using the validator message.

This converts silent wrong arguments into either a correct binding or a
suppressed call, and suppression is cheaper than a wrong state change in
multi-turn.

## What transfers to 3M Rebar+rules, what does not

- Transfers: source labels, unresolved gates, schema/type validation,
  state-delta ledger, one-shot repair from validator errors.
- Partially transfers: state-diff verification needs an executable
  environment; BFCL's official simulator provides one, so a development-time
  verifier is available even if the product surface is not.
- Does not transfer: RL rewards over state changes, learned critics, negative
  twins that require a generative verifier. At 3M these become deterministic
  checks or nothing.

**Confidence:** high. **Effort:** M.
