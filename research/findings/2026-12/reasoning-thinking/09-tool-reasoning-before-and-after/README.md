# 09 - Tool use is a reasoning interface: reason before the call, recover after it, train the whole loop

**Confidence:** high (registry-scale studies, a controlled RL null, an interruption taxonomy)
**Promise for Rebar:** very high for BFCL - it points at argument binding and loop-level reward

## Claim

Calling a tool is not the skill. What separates good tool-using agents is (a) deciding *whether* and *what* to call before calling, (b) binding arguments to grounded values, and (c) using - or recovering from - the observation that comes back. Tool frequency is not a proxy for any of these: over-calling can turn correct answers into incorrect ones, and SFT that teaches many calls can make tool use collapse under later RL. Training and rewarding the whole multi-turn loop, with an explicit recovery curriculum for bad tool responses, is what moves the number.

## Cross-paper evidence

- **Adaptive-TIR (2612.18312)** - on QA queries, models call tools even when parametric knowledge suffices in 75.1% (Qwen3-8B) and 99.8% (Llama-3.1-8B) of cases, and up to 33.8% of queries answered correctly tool-free become incorrect under tool use. A linear probe on the final input hidden state estimates answerability; a three-band router sends confident cases tool-free, others to TIR, and gives a bounded 80-token draft to the uncertain band. Across two 8B backbones, eight datasets and two tool types it matches or beats TIR in 13 of 16 settings while routing 19.5-95.4% fewer queries to TIR, cutting the harmful-call rate from 16.6% to 6.6% and latency by up to 31%.
- **PRIOR (2611.33648)** - matched-token SFT sets differing only in tool-call depth lead to opposite RL dynamics: tool initiation rises in Low, falls in Medium and collapses in High under the same outcome-only RL. High-depth trajectories contain much less *pre-call reasoning*. Filtering High by average pre-call reasoning length under a matched token budget improves post-RL accuracy on all five benchmarks (25% variant) or four of five (50%), raises tool-conditioned final-answer success, and does not consistently increase tool initiation.
- **TRIAL (2612.23508)** - organizes tool-response interruptions into runtime execution, response integrity and content consistency; constructs recovery rollouts by injecting controlled interruptions into clean successful trajectories and optimizes recovery continuations jointly with clean GRPO. Across three model scales and five benchmarks it beats base and GRPO on average performance, recovers more often from perturbations at lower interaction cost, and retains general performance on seven OOD benchmarks.
- **When the Loop Closes (2612.11854)** - single-turn RLVR is blind to the multi-turn failures that dominate evaluation (redundant reload loops that exhaust the turn budget). Executing the tool loop during rollout lifts structural completion from 4.3% to 58.7% and grounded finals from 3.7% to 56.0% for a 2B anchor, matching a 4B SFT sibling; per-turn versus trajectory credit is secondary (p=.086).
- **How Much Can SLMs Learn on the Job? (2612.28037)** - six 0.8-1.7B models practising 1,200 multi-turn BFCL-tool tasks. A competence floor decides the route: models that could not solve any multi-turn task learned almost nothing from notes or retrieved examples, while continual LoRA lifted two of them by about ten points on BFCL. After LoRA on expert answers, every model called tools when none fit, and expert targets cost a reasoning model other skills while learning from its own successes did not.

## Synthesis

The same three-part structure appears in every paper: a *pre-call* decision (is a tool needed? which one? with what arguments?), an *observation contract* (what does this result mean?), and a *loop policy* (retry, recover, stop). Supervision that covers only the call - the dominant SFT format - teaches the middle and skips the ends, which is why tool depth in SFT does not predict tool competence after RL. The strongest controlled results are on the loop: multi-turn rollouts and interruption recovery.

## Applicability to Rebar

Rebar's local BFCL funnel is route 97.0%, action 69.0%, arguments 19.5-23.2%, irrelevance 95.4%, with wrong arguments about 60% of all failures. That is exactly the pre-call reasoning and binding problem: the model usually picks the right tool and then fails to fill its fields. The registry is a lookup, not a memory - putting more tool descriptions in context will not fix it; a validator that can fail will.

Concrete leverage, in order:
1. Argument provenance and a per-argument source ledger: every argument value must come from the user's words, a fetched record or a prior observation, with the source recorded. Ask/decline when it cannot.
2. Pre-call reasoning in the SFT traces: a short "what do I need and where will each value come from" before the call, filtered for length (2611.33648).
3. Recovery data: synthesize every interruption class (timeout, malformed, empty, inconsistent) by perturbing deterministic tool responses, and train the continuation (2612.23508).
4. Multi-turn rollouts for any RL or evaluation: single-call reward is blind to the loop (2612.11854).
5. An answerability gate for tool use (2612.18312): at 3M a probe is cheap, but the rules layer may already decide this.

## Expected gain / risk

- Gain: high on BFCL argument and multi-turn categories; the local funnel says arguments are the largest single loss.
- Risk: over-calling after tool-focused SFT; monitor irrelevance and abstention suites.
- Risk: recovery training on synthetic interruptions can teach the model to expect them; keep clean trajectories in the mixture.
- Risk: at 3M the competence floor may be below multi-turn tool use entirely; LoRA/OPD is then the route, with the side effects above.

## Open questions

- How many of Rebar's BFCL argument failures are missing values versus wrong values versus hallucinated values?
- Can the required-call set be derived from the registry without a model call?
- Does a recovery curriculum transfer to the official BFCL multi-turn categories, or only to the synthetic perturbations?
