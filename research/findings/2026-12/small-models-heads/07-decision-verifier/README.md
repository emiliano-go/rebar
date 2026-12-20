# 07 - A small decision-only verifier with a fixed threshold beats a big LLM reviewer

**Confidence:** medium-high (one BFCL/TaskBench/tau2-bench study + one self-supervision result + one KD stability result)
**Promise for Rebar:** high - a verifier organ is cheap in Rust and directly targets tool-call harm.

## Claim

Tool-call verification does not need a large generative reviewer. A decision-only head that outputs
label probabilities, applied with a fixed threshold and fed a typed intermediate representation,
matches a large reviewer's relevance while cutting reviewer calls, harm and cost by large factors.
The verifier's value comes from (i) typed, checkable structure and (ii) a calibrated threshold, both
of which a deterministic organ can supply.

## Cross-paper evidence

- **Typed Plans, Lightweight Judges (2612.17231)** - a Qwen3-4B planner writes a typed IR (explicit
  data references, return types, safe/danger tag); JEV, a decision-only verifier returning label
  probabilities, screens the plan before execution and each step after it; a 27B editor/judge runs
  only when JEV flags a problem. On BFCL Non-Live: 91.2 relevance vs 91.8 for Reinforced Agent
  (GPT-4o + o3-mini reviewer) and above GPT-4o alone (90.9), with 9.5x fewer reviewer calls, 19x less
  harm (0.6% vs 11.7%) and help:harm 9.1:1 vs 3.1:1. LoRA tuning raises relevance to 94.9. Typed IR
  is broken less by the reviewer than a graph plan (9.1:1 vs 3.7:1). Similar on TaskBench and tau2-bench.
- **SkipStop (2612.25461)** - the model can decide *when to stop* without any verifier: a frozen copy
  of the model compares the answer distribution before and after thinking; if unchanged, more
  thinking cannot change expected accuracy. This saves 40% of tokens at nearly equal accuracy, and
  >20% on multi-turn code/tool use within 3 points. This is a verifier that costs one extra forward
  pass and needs no labels.
- **Below the Noise Floor (2608.27729)** - a caution about verifier-like gains in small models:
  per-seed standard deviation is 2.8-48.7 pp on a 740-instance routing task with a 1.5B student;
  three of seven KD variants show bimodal collapse (at least one in 3-5 seeds below 55%). Any verifier
  improvement below ~5 points must be multi-seed.

## Synthesis

The reviewer's job decomposes into (a) structural checks - do the plan's data references type-check,
does the tool exist, are arguments valid - and (b) judgment about intent. A Rust organ can do (a)
exactly and for free; a small probabilistic head does (b). The paper's numbers support that split:
the heavy reviewer spends most of its calls on plans that a cheap check already accepts, and its
errors (harm) come from hallucinating approvals.

## Applicability to Rebar

- Add a `verify_plan` organ: parse the typed call, check tool existence and signature, check argument
  types and data-flow references, check safe/danger, check preconditions on state. Return
  `{ok, reason}` deterministically. This alone should cut invalid calls.
- Add a small `confidence` head over the typed plan for the judgment part, calibrated on held-out
  data, with a fixed threshold that can be tuned per category.
- Use the SkipStop trick as a second, label-free signal: run the think step, compare answer
  distributions, stop if unchanged. In Rebar this could be a deterministic check on logit delta.

## Expected gain / risk

- Gain: harm reduction (the paper: 19x) is achievable largely with deterministic checks; relevance
  should not drop if the verifier only vetoes structurally invalid plans.
- Risk: a verifier that vetoes too often lowers tool recall; the threshold must be tuned on BFCL-like data.
- Risk: typed IR requires the model to emit structured calls reliably - at 3.08M this may itself be the bottleneck.
- Risk: the paper's 4B planner is 1000x Rebar; the cost/harm ratio may not transfer, but the structural-check idea is scale-free.

## Open questions
- How many of Rebar's invalid calls would a pure type/state check catch? (Measure first.)
- Does a learned confidence head beat a deterministic score at 3.08M, or is it noise?
