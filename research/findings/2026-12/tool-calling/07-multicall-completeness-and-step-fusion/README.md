# 07 - Multi-call turns: compute the required call set, emit all of it, and fuse only observation-independent steps

**Claim.** Multi-call and parallel tool use fail in three distinct ways: the agent emits *fewer* calls than required, it emits calls whose arguments depend on observations it has not seen yet, or it keeps looping redundantly. The recurring mechanisms are (a) an explicit required-call set derived from the request, (b) a completeness check before ending the turn, (c) an observation-dependency rule that decides which operations may share a step, and (d) a hard step/call budget with loop detection. Rebar currently scores 0 on parallel, parallel_multiple and multi-turn, so this is the largest single category opportunity.

## Cross-paper evidence

- **ODFuse (2612.28010, 2026-12-17).** A prompt-only step-construction rule for CodeAct: fuse operations whose arguments are already resolved, defer those whose next use requires an unseen observation. On AppWorld and MCP-Universe with four backbones (Gemini-2.5-Pro, GPT-5, Gemma-4-31B, Qwen3.6-27B): **27-78% fewer steps** than vanilla CodeAct, per-task cost **down up to 50%** in most settings "at a limited loss of accuracy", and **86% fewer over-fusions** on average than an agent told to fuse as far as it can, on the benchmark where that agent errs most.
- **StateAlign (2611.16304, 2026-11-12).** Among multi-call turns, StateAlign fails after issuing fewer calls than required in **6.8%** of cases vs **9.9%** GRPO and **9.2%** LoopTool, and it leads turn success on two-call and three-or-more-call BFCL turns. The remaining failure is a completeness problem, not a selection problem.
- **ParaRecover (2609.12345, 2026-09-11).** A process-level benchmark for parallel tool use with a **14-error taxonomy** (planning dependencies, tool selection, argument matching), **10,626 instances**, two difficulty levels and an SDE rubric (structural integrity, diagnostic reasoning, evolutionary strategy). Models' Pass@1 is above 89% because later rounds can still complete the task, which is exactly why process-level recovery metrics matter: final success hides the intermediate failure.
- **SecondChance (2611.31586, 2026-11-23).** Recovery from natural errors is rare (best **16%** unaided, **27%** with guidance), and models often "correct" without recovering. A multi-call agent needs an explicit error-repair step, not just an error message.
- **Loop-budget evidence (2612.11854, 2026-12-07).** The 2B SFT anchor completes only **4.3%** of evaluation trajectories; **87/100** exhaust the turn budget and **70.9%** of skill invocations are redundant reloads of already-active skills.
- **Resource amplification (2601.10955, 2026-01-16).** A tool-calling-chain attack drives trajectories over **60K tokens**, per-query cost up to **658x**, energy **100-560x**, and KV-cache occupancy **35-74%** across six LLMs on ToolBench and BFCL, while preserving task success. Unbounded multi-call loops are a cost/DoS surface, not just an accuracy issue.
- **GAP (2510.25320, 2025-10-29).** Graph-based parallel tool planning reduces interaction turns by up to **33.4%** and response length by **24.9%**, with a **0.9%** average gain on multi-hop reasoning across seven QA benchmarks - parallel planning helps efficiency more reliably than accuracy.

## Contradictions and failure modes

- **Fusion without dependency analysis is worse.** Fuse-all saves steps but executes on unobserved evidence; ODFuse's advantage is specifically in over-fusion, not raw step count.
- **Parallelism is not automatically better for accuracy.** GAP's accuracy gain is small (0.9%) while its turn reduction is large; the enterprise study (2612.15536) similarly finds parallel tool calling "mainly improves efficiency".
- **Final success hides parallel failures.** ParaRecover's high Pass@1 with a process rubric shows that plans often complete later despite early branch errors.

## Applicability to Rebar

1. **`required_calls` (Rust rule).** From the parsed intent, derive a multiset of required (tool, action) pairs: a conjunction yields one per conjunct, a comparison yields two queries, a compound record edit yields one call per field group. After each turn, diff emitted vs required; do not allow the turn to end while required is non-empty (unless the missing call is impossible, in which case emit a named reason).
2. **`observation_dependency` (Rust rule over the state ledger).** An operation is *dependent* if any of its arguments will bind to a value produced by an earlier operation in the same step and the choice of operation/argument needs that value (inspect); it is *independent* if the value can be passed blind (pipe). Fuse independent operations into one step; defer dependent ones. The ledger from finding 03 makes this decidable.
3. **`loop_guard` (Rust rule).** Detect repeated (tool, args) or repeated read of an unchanged entity; on the third repeat, stop and return `loop_detected` with the last useful observation. Enforce a per-task call and token budget.
4. **`repair_step` (rule).** On a tool error, classify it (schema, precondition, missing value, permission) and choose retry-with-fix, re-retrieve, ask, or decline; never re-issue the identical call.

## Expected effect (BFCL v3)

| Category | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| parallel | 0% | +25 pp | +55 pp | completeness + fusion |
| parallel_multiple | 0% | +15 pp | +40 pp | required-set + fusion |
| multi_turn (4) | 0% | +8 pp | +20 pp | repair + loop guard |
| live_parallel* | low | +5 pp | +15 pp | same, live names |
| **overall** | **23.96%** | **+4 to +8 pp** | **+9 to +14 pp** | sections |

Moving parallel and parallel_multiple from 0 to 40 each adds (40+40)/6 = +13.3 pp to the non-live section, i.e. **+4.4 pp overall**. Multi-turn 0 -> 15 adds **+5 pp overall**. Together that is roughly +9.4 pp.

## Risk

- Emitting extra calls to satisfy completeness can hurt AST strictness (BFCL penalizes unexpected calls). The required set must be justified by the grammar, not by a heuristic that adds calls.
- Fusion can silently skip a needed observation; the dependency classifier must default to *dependent* when unsure.
- Loop guards can cut off legitimate long tasks; use a generous budget and a named reason.
