# 03 - Decide retrieve-vs-think per step; do not retrieve by default

**Claim.** Retrieval is an action with a cost and a failure rate, not a default preprocessing step. Across this cluster, always-on or static retrieval is worse than plain reasoning, while a policy that decides *when* to retrieve improves accuracy at lower cost. Two details recur: the decision should distinguish *knowledge insufficiency* (retrieve) from *ambiguity or conflict* (reason more, or ask), and retrieval quality must be credited separately from the reasoning policy, otherwise a retriever error is charged to the model.

## Cross-paper evidence

- **Adaptive Retrieval for Reasoning (2602.07213, 2026-02).** On GSM8K/MATH-500, static retrieval is worse than CoT (GSM8K 75.8 vs 82.1; MATH-500 42.4 vs 44.2), but letting the model decide when to query gives **83.2 and 50.6 (+1.1 pp / +6.4 pp over CoT)**. The retrieval rate rises with difficulty, **14.0% at Level 1 to 60.4% at Level 5**. The most informative result is conditional: when CoT was already correct, retrieval helped in **5.3%** of cases and hurt in **1.5%**; when CoT was wrong, retrieval corrected only **2.5%**. Trajectories *without* retrieval score **84.2% GSM8K / 63.7% MATH-500**, +2.1 / +19.5 over CoT. The decision to retrieve is a metacognitive signal, and "not retrieving" is often the correct action.
- **Interpretable Uncertainty for Adaptive Retrieval (2607.07380, 2026-07).** Regression probes on hidden states estimate two different quantities: knowledge insufficiency and knowledge ambiguity/conflict. Retrieval is triggered by insufficiency, extra reasoning by ambiguity. This beats the LLM-only baseline by **+5.9% (SE) / +4.7% (WEPR)** and always-on RAG by **+3.3% / +2.1%** (McNemar significant). The mechanism claim is that the two uncertainties need different actions; a single "uncertainty" score cannot choose between them.
- **Disc (2612.20834, 2026-12).** Separates a retrieval policy (adapts to the retriever's interaction patterns) from a knowledge policy (decides whether accumulated evidence is sufficient). The knowledge policy's confidence gain shapes the retrieval policy during RL. On four multi-hop QA benchmarks it outperforms recent agentic retrieval systems, and the knowledge critic doubles as a knowledge-state estimator for **more reliable refusal**. Motivation: a knowledge-optimal subquery plan can fail to retrieve, while a retrieval-optimal trajectory may use seemingly tangential subqueries.
- **BRIDGE (2609.36505, 2026-09).** The information-credit gap: when a rollout fails because retrieved evidence was missing or misleading, standard agentic RL penalises the LLM's actions instead of the retriever. Retriever and LLM optimisation are **order-sensitive**: adapting the retriever first gives larger gains. Across seven QA benchmarks, multi-hop average EM improves by **+9.6 (3B) / +3.4 (7B)** over the strongest baseline; overall average EM +7.1 / +2.3. With the same backbone and rollout group size, BRIDGE reaches **31.3 multi-hop / 40.3 overall EM vs 23.8 / 35.9** for RAG-then-RL. Peak retriever-update memory is 49.7% lower than the two-state estimator.

## Recurring pattern

Three separable quantities: (1) **Do I need external evidence?** (2) **Can my evidence satisfy the need?** (3) **Who gets credit when it does not?** Papers that collapse (1) into a prompt or (2) into a single reward lose to papers that keep them separate. The best policies are selective, and their selectivity is where most of the gain comes from.

## Contradictions and failure modes

- **The gain is smaller than it looks.** Adaptive retrieval's +1.1 pp on GSM8K is within noise for a single run; most of the reported benefit on MATH-500 comes from problems where the agent chose not to retrieve. A "retrieve more" reading of this literature is backwards.
- **Retrieval can be net harmful when reasoning is already sufficient.** The 5.3% help / 1.5% harm split on already-correct CoT is the cleanest statement of that.
- **Unified policies entangle two objectives.** Disc's own ablation shows a unified policy can weaken faithful use of retrieved evidence; a single policy that both writes queries and consumes evidence trades one off against the other.
- **Retriever quality is a binding constraint.** BRIDGE's gains come partly from fixing the retriever, not the reasoner; a better reasoning policy cannot compensate for evidence it never sees.

## Applicability to Rebar

Rebar's retrieval organs (exact search, memory, tools) are deterministic, so the retrieve-vs-think decision is cheap to instrument and the retrieval outcome is observable. The design:

1. **Typed boundary action.** Add to the step vocabulary: `THINK` (continue internal), `RETRIEVE(organ, query_spec)`, `CALL(tool, args)`, `VERIFY(claim, source_ref)`, `STOP(answer | refuse)`. The 3.08M model chooses among a few tagged options, not free-form "search or not".
2. **Two-signal gate, computed outside the model.** A Rust organ estimates (a) whether the current evidence set contains an answer (coverage/insufficiency) and (b) whether evidence conflicts (ambiguity). Insufficiency -> retrieve; conflict -> verify or ask; both low -> think. This mirrors 2607.07380 without needing hidden-state probes.
3. **Credit the organ.** When a retrieval returns nothing useful, log it as a retrieval failure, not a model failure; the retriever's query policy is a separate tunable (BRIDGE). This keeps BFCL/LME error attribution honest.
4. **Refuse when the knowledge critic is unsure.** Disc's refusal result maps to Rebar's abstention: if the evidence state is insufficient after k retrievals, answer `unknown` rather than hallucinate.
5. **Think-first is conditional.** The toy analysis below gives the exact condition: think before retrieving only when the think step's own success probability exceeds the cost ratio `c_think / c_retrieve`. For Rebar, a local organ call is cheap relative to the network's reasoning, so the threshold is low and a short think-first policy is usually right; for an expensive multi-hop search, retrieve first.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| LME (multi-hop) | ~24.9 EM | +0.5 EM | +1.8 EM | less wasted retrieval, better evidence tracking |
| BFCL (live/multi-turn) | low | +1 pp | +4 pp | fewer irrelevant tool calls |
| Overall BFCL v3 | ~24.5% | +0.5 pp | +1.5 pp | small, mostly irrelevance |
| Cost | - | -10% calls | -25% calls | static retrieval is the expensive arm |

The accuracy effect is modest; the cost effect and the error-attribution benefit are the main reasons to build it.

## Risk

- **Under-retrieval.** A gate tuned to save calls can starve the answer; keep a hard cap on consecutive THINK steps.
- **Probe quality.** The two signals are only as good as the organ's coverage/conflict estimates; log both with every decision so the gate can be audited.
- **Threshold churn.** Calibrate on a validation set with a risk target (see finding 10 on conformal stopping), not by hand.
