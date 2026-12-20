# Tool-use data synthesis is verification-bound, and its product transfers as evaluation data before training data

**Claim.** The 2026 synthesis pipelines that improve tool use all add a verifier
that can reject a trajectory - an executable environment, a state diff, or
parameter provenance. Volume alone (TOUCAN-style) produces plausible dialogues
with hallucinated arguments. For a 3M model that cannot be trained here, the
transferable product is verified multi-turn *evaluation* data with state diffs,
not training data.

## Mechanism

- Ground trajectories in real tools (TOUCAN: 1.5M trajectories from live MCP
  servers; TOUMAII turns them into 4.5M preference pairs).
- Filter or reward by execution: StateForge keeps only trajectories whose
  state-change target is reached; Davinci-Tool stores restorable states,
  execution traces, outcomes and verifiers; COVERT preserves the oracle call
  while adding distractors, ambiguity and noisy outputs.
- Track argument provenance during planning (ToolWeave), which directly
  attacks parameter hallucination.

## Evidence

- [2611.26722] TOUMAII: 4.5M validated preference pairs derived from
  Agent-Ark/Toucan-1.5M, covering single/multi-turn and parallel/sequential
  calls; the generator is source-agnostic. DPO on these pairs is evaluated on
  BFCL v4 and τ2-bench.
- [2605.12521] ToolWeave: provenance-aware planning yields 45% more multi-step
  interactions and fewer hallucinated parameters/names; Llama-3.1-70B reaches
  39.75 BFCL-v3 multi-turn versus 23.50 on ToolFlow data.
- [2611.38108] StateForge: 544 environments, 1,697 tasks, 69 tool calls/task;
  exact state-change matching filters SFT data and shapes RL rewards; 4B
  reaches 27.25 BFCL-v3 multi-turn.
- [2610.16867] Davinci-ToolData: 30,395 verified trajectories over 2,260 tool
  names; 30B model goes 30.4 -> 62.8 on BFCL v4 multi-turn.
- [2604.09813] COVERT: oracle-preserving augmentation (distractors, ambiguous
  queries, noisy outputs) for RL; Qwen2.5-14B BFCL v3 overall 56.5 -> 59.9,
  62.1 stacked on TOUCAN SFT.
- [2612.28037] Small-model caution: even with perfect feedback, models that
  cannot already solve multi-turn learn little from practice data.

## Why it matters for Rebar

Rebar's harness already has the official BFCL data and simulator, which is a
verified environment. That is enough to build:

- a multi-turn development set with recorded observations and state diffs;
- oracle-preserving stress variants (distractor functions, noisy tool output,
  missing parameters) to test rules;
- a provenance-labelled subset for argument binding.

This is CPU-only and stays inside the no-product-code constraint (scripts in a
research folder). It does not require TOUCAN or any external dataset.

## What transfers to 3M Rebar+rules, what does not

- Transfers: verification-first synthesis, state-diff labels, provenance labels,
  distractor and ambiguity augmentation for evaluation.
- Does not transfer: DPO on 4.5M pairs, 30B-scale SFT, RL on synthesized
  environments. Those require training and a model with existing competence.

**Confidence:** high for the verification pattern; medium for the value of
evaluation-only synthesis. **Effort:** M.
