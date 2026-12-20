# 07 - Coordination structure beats agent count

**Claim.** Adding agents does not add intelligence by itself. Controlled studies find that the coordination *medium* (who can read what, how results are addressed, how failures are isolated) determines whether a group beats a single agent, and that real deployments mostly run workflows or one agent with a fan-out, not cooperating peers. Two structures have the best evidence: a single coordinator with typed returns, and a shared substrate with bounded reads. Unstructured concurrency is the worst of both.

## Cross-paper evidence

- **ScaleMAS (2610.16120, 2026-10).** Substrate-centric coordination: agents publish messages (optionally referencing earlier ones), search by content (top-k, ranked by relevance and citation count) and visit by address; messages persist after their producer leaves. At roughly 20M tokens per example on BrowseComp-Plus with Qwen3.5-9B, **8 substrate agents reach 60.0% while 16 blackboard agents reach 26.0%**; on SWE-bench Verified **4 substrate agents match 8 ReAct agents at 80.0% with about half the tokens (15.3M vs 28.3M)**. It scales to 128 agents. Under random agent dropout at p=0.8, 8 agents still solve **22.0%** of FATE-M vs **2.0%** for a single agent, while a **single-coordinator system loses more than half its score already at p=0.2**. Removing citation weighting drops BrowseComp-Plus at N=8 from 60.0% to 40.8%.
- **Theory of Scene (2609.32939, 2026-09).** Homogeneous agents that act concurrently without communication fall into a *symmetry trap*: they collide on targets that must be split and diverge on targets that must be shared. Theory of Mind cannot fix it because every agent predicts the same thing. Theory of Scene reads the public role (the only difference) plus the shared task context, and is training-free. ToM -> ToS: **DivvyBench 71.1% -> 99.6%, GovSim total gain 207 -> 400, Overcooked throughput 1.41 -> 1.67**, beating six baselines on every benchmark. Equal information is not equal coordination: giving only roles or only task context can be *worse* than classic ToM (cooperative 68.7 vs 86.7).
- **Dynamic concurrency (2610.10263, 2026-10).** Codex, Claude Code and Kimi Code, 354 tasks, four long-horizon benchmarks plus one bounded, **2,124 executions, $20,780**. Enabling dynamic concurrency changes resolution by **-11.9 to +2.3 pp** while token use is **1.41-3.31x** sequential. It helps on the longest-horizon LoopsBench (+14.3 pp for Codex and Claude Code, Kimi unchanged), but Claude Code loses **24.0 pp on SWE-bench Verified**; overall declines are significant for Claude Code (p=5.08e-7) and Kimi (p=0.0132), while Codex's gain is not (p=0.229). Codex uses **24.12M tokens per solved task vs 7.69M** sequential. From 1,062 trajectories (kappa 0.77): 4 categories, 13 subcategories, 28 patterns; shared-state/merge problems 33.2% (concurrent writes 26.5%, deliverable overwrite 14.9%), execution governance 29.0% (wrong start/join/result timing 20.6%, failure propagation 5.2%), task orchestration 28.5% (load imbalance 20.6%, fan-out budget exhaustion 19.2%, early sub-agent termination 15.9%).
- **Are They Really Multi-Agent? (2612.05071, 2026-12).** 443 open-source LangGraph systems with deployment artifacts: **67.3% are fixed workflows or single-agent applications**; **40.7%** of systems that make architectural claims overstate their agent multiplicity; two-thirds of fixed-roster multi-agent systems hide agents beyond the outer graph; only **3** systems give an agent role its own container. Multi-agent/runtime-roster systems execute model-generated code **7-8x more often** than workflows (45%/50% vs 6%), often without isolation. MCP is integrated in 42.0% of systems vs 3.6% for an agent-to-agent protocol; of 145 multi-agent/runtime-roster systems, at most 14 (9.7%) call an agent deployed elsewhere.

## Recurring pattern

- **Reads must be bounded.** All-to-all debate is O(N^2) reads per step; a coordinator is O(N); a substrate with top-k is O(k) regardless of group size.
- **The coordination medium is the architecture.** Shared, addressable, persistent messages outperform peer chat and fixed workflows at matched compute.
- **Failure isolation is a first-class property.** Substrate survives dropout; a single coordinator does not.
- **Roles need grounding.** Homogeneous agents with the same view need an explicit public role and task coupling to divide labour.
- **Real "multi-agent" is mostly a workflow.** Claims overstate; evaluate the implemented graph.

## Contradictions and failure modes

- **The coordinator is more token-efficient.** ScaleMAS wins at matched compute and under dropout, but a coordinator routes every result through one context and is cheaper per step; for short tasks the coordinator is the right choice.
- **Concurrency can hurt**: significant SWE-bench losses for Claude Code and Kimi, plus merge conflicts and overwritten deliverables. Enable selectively, for independent read-only or complementary subtasks, with an explicit merge owner.
- **Substrate growth.** Persistent messages need curation; citation ranking helps but is not a complete answer.
- **Homogeneity is not solved by "more agents".** Without role/scene grounding, adding identical agents reproduces the symmetry trap.

## Applicability to Rebar

Rebar is already a single coordinator with specialist organs, which the evidence says is a good default. The improvements are about the *medium*:

1. **Keep one coordinator.** Do not instantiate multiple copies of the 3.08M model to "debate". The specialist layer is the Rust organs.
2. **Typed specialist returns.** Organs return records (value, confidence, provenance, span), not prose. This is the coordinator-friendly form of ScaleMAS's addressable messages.
3. **Shared fact substrate for parallel work.** If two subtasks run in parallel, they write to a shared ledger keyed by entity, with references, rather than messaging each other. The merge owner is the coordinator.
4. **Isolated critic.** A verifier context with no conversation history (only the artifact and the execution feedback) avoids the echo chamber that single-agent reflection shows (see finding 12).
5. **Concurrency only for independent, reversible, read-mostly subtasks.** The failure taxonomy says writes are the danger: one writer per artifact, or a lock.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn | 0% | +3 pp | +8 pp | typed returns + merge ownership |
| BFCL non-live | ~39.5% | 0 | +2 pp | short tasks favour the coordinator |
| LME | ~24.9 EM | 0 | +0.5 EM | parallel read-only retrieval |
| Cost | - | -10% | -25% | bounded reads vs full history |

## Risk

- **Premature concurrency.** The measured token multiplier is 1.4-3.3x for an unreliable accuracy gain; default to sequential.
- **Substrate spam.** Without ranking and expiry, the shared store becomes another context to get lost in.
- **Coordinator bottleneck.** A single coordinator with a 3.08M model is the capacity limit; keep its context small and its inputs typed.
