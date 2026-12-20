# 06 - Agent memory needs credit assignment and scoped abstractions, not more storage

**Claim.** Accumulating agent experience into memory can make an agent *worse*: a wrong trajectory or a plausible-but-flawed abstraction is retrieved on later tasks and reproduces the error. The papers that measure this converge on a different target than "how much can it remember": assign credit before writing, keep raw records durable but scope abstractions to the task that synthesized them, and evaluate memory by downstream transfer rather than recall.

## Cross-paper evidence

- **More Memory, Worse Agents (2610.27406, 2026-10).** Errors stored in memory recur: a flawed trajectory or inferred rule is retrieved and reused, so more memory propagates more error. Anti-Persistence keeps observed interaction records but synthesizes abstractions only for the current task. Held-out success at K=10 averaged over settings: **anti-persistence 59.9% vs trajectory memory 53.5%, abstraction memory 49.0%, joint memory 49.3%**. ALFWorld 97.3% / WebShop 53.3%. Against five baselines in nine settings it wins all nine; against Reflexion and joint memory it wins eight, by **+6.4 to +19.2 pp**. Ablations: filtering abstractions lifts 38.7% -> 46.0%, but adding a frozen layer to anti-persistence drops 56.0% -> 44.0%.
- **CHIME (2609.02074, 2026-09).** Separate planning and execution memory banks; before memorising, attribute each outcome to plan, execution, both or neither, and update only the responsible bank. Four long-horizon benchmarks, two backbones: **+2.96 / +3.68 eval average** over the strongest baseline (35.02 / 38.00). Ablations: remove planning memory -3.26, execution memory -4.81, both -3.13, collapse to a shared bank -3.60, remove attribution gate -2.44, remove value reranking -2.04, remove credit-aware evolution -3.04. High-value planning memories lift accuracy **21.7 -> 50.8 (+29.1)** versus **23.7 -> 35.4 (+11.7)** for execution memories.
- **The Epistemics of Agent Memory (2609.33013, 2026-09).** Consolidation policy learned under a token budget: **+22.7% relative task success** (paired CI [+1.89, +11.34] pp) with **7.17x compression**, but a degenerate-forgetting failure: forgetting precision is 0.319 against a junk base rate of 0.333, the policy destroys **74% of load-bearing clusters** at least once, and **75% of a -15.0 pp transfer regression** traces to `budget-pressure forget -> premature re-promotion -> wrong artifact -> transfer poisoning`. Production retrieval systems retain (oracle-normalised 0.53/0.49) but score zero on cross-level transfer. The final external check is a resolved negative: the quality score does **not** predict real transfer accuracy (**pooled Spearman -0.24**, n=12, CI spanning zero).
- **AMA-Bench / AMA-Agent (2602.22769, 2026-02).** Agent memory is trajectories (states, actions, observations, tool outputs), not dialogue. Existing memory systems often underperform the long-context baseline; compression tuned for natural language loses dense state and causal information (**-41.3%**); similarity retrieval is unreliable (HippoRAG2 drops **43.2%** end-to-end). AMA-Agent (causality graph + tool-augmented retrieval) reaches **57.22% vs strongest baseline +11.16%** (HippoRAG2 0.4480, MemoRAG 0.4606, EMem 0.4610); GPT-5.2 reaches 72.26%. Scaling the memory model 8B -> 32B gives +0.038 average, while architecture changes span 0.45.

## Recurring pattern

1. **Write-time credit assignment beats write volume.** CHIME's attribution gate and anti-persistence both decide *what* to store, not *how much*.
2. **Abstractions are the pollution vector.** Trajectory records are relatively safe; inferred rules are reused far beyond their evidence. Keep records, expire rules.
3. **Retrieval must follow causality, not similarity.** AMA-Bench's similarity failures and causality-graph gains; CHIME's value-based reranking.
4. **Benchmarks do not transfer for free.** The Epistemics negative result and MemoryArena's finding that LoCoMo-saturated agents fail agentic multi-session tasks are warnings against optimising a recall metric.

## Contradictions and failure modes

- **Long context is a strong baseline.** AMA-Bench and MemoryArena both find memory systems often losing to simply keeping the history. A memory organ must beat that baseline, not a strawman.
- **The metrics can be internally valid and externally wrong.** Epistemics: discriminant, non-circular, and uncorrelated with real transfer. Evaluate on the task, never on the memory score alone.
- **Forgetting can look precise.** High precision earned by near-total inaction is a failure, not a success; report coverage alongside precision.
- **Anti-persistence can still leak.** Its own limitation: temporary guidance influences later synthesis through newly stored trajectories.

## Applicability to Rebar

Rebar already has a persistent store (Totem) and a plan ledger; the finding says what to write:

1. **Two stores, two policies.** Facts (verified, with provenance, durable) versus strategies/abstractions (task-scoped, expire at task end). Never promote an abstraction to a fact.
2. **Credit before write.** Attribute an outcome to plan vs execution vs environment before updating. In Rebar this is checkable: a failure with a violated precondition is a plan error; a failure with a valid plan and a tool error is execution; an environment error is neither.
3. **Verification gate.** Only a deterministic organ check (or an explicit user confirmation) admits a fact. A model's opinion that it succeeded is not evidence.
4. **Causal retrieval.** Index records by the entities, tool calls and dependencies they touch, plus exact keys; use similarity only as a fallback. This matches AMA-Agent's causality graph result and Rebar's exact-match organs.
5. **Evaluate by transfer.** After a memory change, run the downstream LME/BFCL suite, not a recall probe. Include a "memory off" and "full context" arm.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| LME | ~24.9 EM | +0.5 EM | +2.0 EM | verified facts, causal retrieval |
| LME (multi-session subset) | low | +1 EM | +4 EM | scoped abstractions |
| BFCL multi-turn | 0% | +2 pp | +6 pp | plan/execution split |
| Overall BFCL v3 | ~24.5% | +0.5 pp | +2 pp | small |

## Risk

- **Under-storing.** Anti-persistence can discard a genuinely reusable lesson; keep the raw record and re-derive, do not delete it.
- **Verification bottleneck.** If few facts can be verified deterministically, the fact store stays small; that is honest, not a reason to lower the gate.
- **Store growth.** Records are durable; archive by task and keep a bounded working set.
