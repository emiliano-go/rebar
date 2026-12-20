# 14 - Reasoning-organ blueprint for Rebar (synthesis)

**Confidence:** medium (a composition of findings 01-13; each component has its own evidence, the combination is untested)
**Promise for Rebar:** very high - this is the concrete candidate organ, heads and planner

## Claim

The reasoning organ Rebar should build is not a bigger or deeper model. It is a **verified step controller** around
the existing 3.08M byte arm and deterministic tools:

1. a typed **step ledger** (goal, required slots, resolved slots with provenance, pending slots, step index,
   observation type);
2. a **verifier bus** of exact checks (arithmetic, facts path, plan resolved-fraction, echo/provenance, observation
   contract) that can refute a step and can never be talked out of it;
3. three small **heads** on the frozen decoder - accept, repair-action and stop - trained by imitation from logged
   turns and reference step counts, not by outcome RL;
4. a **bounded planner** that decomposes the request, dedupes by semantic state, prioritizes retries by
   counterfactual influence, and refuses at a hard cap;
5. a **training order** that respects what the evidence says works at this scale: rules and verifiers first,
   verified-trace SFT second, byte-clock distillation third, LoRA/OPD only if needed, and no RL before pass@k shows
   a reachable ceiling.

## Cross-paper evidence for each component

**The verifier bus (the ceiling).** 2611.38395 shows four verified samples beat 64-sample voting and self-checking
loses 2-3 points; 2612.10167 shows a biased verifier installs susceptibility that survives repair; 2612.29403 shows
step scores can be position/corpus artifacts. Rebar's checks are exact and are its main asset (finding 03).

**The step ledger and decomposition.** 2612.13022 separates recall from composition and shows late shared layers
recover the gap; 2612.11363 ties RL responsiveness to coordination structure; 2612.02167 shows plan reliability and
step correctness are different signals. Rebar's own composed probe went 26/133 (rules) to 87/133 (gated trace arm)
through decomposition and binding (finding 06).

**The heads.** 2612.21468 finds imitation produces the *split* that learns when to revise while outcome RL mostly
shifts the rate; 2612.00480 and 2612.12575 cut reasoning length with a decision-token head and a d+1 stop probe on a
frozen backbone; 2612.21529 validates the small-navigator pattern (finding 08).

**The planner.** 2611.22301 (semantic counts), 2610.22858 (dispersion allocation) and 2612.21581 (counterfactual
influence) all beat wider search at lower cost (finding 12).

**The training order.** 2612.19439, 2612.18022 and 2609.01274 say RL mostly sharpens or internalizes search; 2612.11691
says it cannot repair what is never sampled; 2612.11854 says single-turn RLVR is a no-op for tool agents and the loop
must be in the rollout; 2612.10488 says distillation gains may be format; 2611.39489 gives the byte-clock recipe for a
byte-level student; 2612.21617 says teacher targets must be filtered by student capability (findings 02, 10).

## The blueprint in detail

### Step ledger (data, not weights)

```
StepState = {
  goal: str,                 # the user's request, normalized
  plan: [Step],              # ordered, each with tool + required fields
  step: int,
  resolved: {slot: (value, source)},   # source = user_span | record:<id> | obs:<step> | fact:<id>
  pending: [slot],
  last_obs: {kind: ok|empty|malformed|error|inconsistent, text, typed_fields},
  attempts: {call_key: count},         # call_key = (tool, normalized args)
}
```

Rules: a slot without a source is never filled by the decoder; an empty or numberless observation never satisfies a step; a repeated call key stops the step; the ledger is rendered into the next prompt as a compact block.

### Verifier bus (deterministic, ordered, refutation-only)

| check | what it proves | failure action |
|---|---|---|
| exact arithmetic (`exact_value`) | the computed number is exact | refuse or recompute |
| facts path (`reason_chain`) | each hop exists and the last hop answers the asked relation | return the hops read, abstain |
| plan resolved-fraction | how much of the goal the completed steps cover | replan or ask |
| echo/provenance | every field value came from the user or an observation | reject the trace |
| observation contract | result is non-empty and of the expected type | retry a different reading |

The bus returns a typed verdict `{pass, refuted(check, detail), unknown}`; only `pass` lets a step commit.

### Heads (all optional, frozen backbone, behind flags)

- `accept_head`: logistic on [hidden state; ledger features] -> P(step complete and verified). Trained on turns where
  the next step's outcome showed the step was done.
- `repair_head`: softmax over {rebind, different-tool-same-contract, replan, stop-and-ask}, trained on the four
  outcome labels (correct stop, repair success, false stop, missed stop).
- `stop_head`: d+1 logistic probe on the decoder hidden state for "the answer is final"; gated by the verifier.
- `route_head`: answerable-without-tool vs needs-tool, from the input hidden state (2612.18312), only if the rules
  layer cannot decide it.

All four are <= a few thousand parameters and can be trained on CPU in minutes from logged turns.

### Planner

Bounded best-first over tool calls:
- node key = semantic state (goal, resolved slots, pending slots), so paraphrases share a count;
- priority = counterfactual influence (does replacing this step change the answer distribution) x expected resolved-slot gain / cost;
- expand at most 2 candidates per state, at most 3 executed steps, and refuse at the cap with the completed prefix named;
- no node may repeat a call key.

### Training order

1. **Rules + verifier** (no training): the checked policy and the ledger. Measure first - the 5/12 -> 11/12 plan result came from this alone.
2. **Verified-trace SFT** with pre-call reasoning, dependent bindings, negations, and recovery turns. This is the arm that produced 87-91/133.
3. **Byte-clock distillation** from an available subword teacher (top-64 PCA, INT4, UTF-8 boundaries) if BPB is the binding constraint (2611.39489).
4. **LoRA/OPD** only if the SFT arm is below the multi-turn competence floor (2612.28037).
5. **RLVR** only after stage 0 shows mixed groups and pass@16 >> pass@1 (2612.11691, 2612.19439).

## Expected gain / risk

- Gain: the largest measured Rebar reasoning gains came from stages 1-2 (plan policy 5/12 -> 11/12; composed probe 26 -> 87-91/133), and the blueprint extends them with heads that are cheap and auditable. BFCL arguments is the largest untouched funnel loss.
- Risk: the heads may have no linear signal at 3M (LiTe is 1B+); the null is cheap to measure.
- Risk: over-decomposition breaks dependent confirms (measured); keep the same-tool guard.
- Risk: distillation can transfer format instead of capability; run the invariance checks.
- Risk: too many flags and components; ship each behind a gate with a paired benchmark, and delete the ones that do not clear it.

## Open questions

- Which component produces the first measurable gain: the ledger, the verifier bus, or the heads? Run them one at a time.
- Does the plan score at 3M carry any signal beyond position?
- Is the argument-binding bottleneck a data problem (value variety) or a state problem (provenance)?
