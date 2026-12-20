# 01 - Decompose along capability boundaries, not into "smaller steps"

**Claim.** Recursive decomposition is the most consistently positive structural change in the long-horizon agent literature, but the gains come from three specifics, not from "planning more": (i) each subtask boundary is aligned with a capability the executor actually has (a tool, an organ, a verified action), (ii) the plan is an explicit tree with dependencies and control flow rather than prose, and (iii) results propagate upward so later decomposition is conditioned on what was actually achieved. Implemented this way, hierarchy roughly doubles success on several long-horizon suites; implemented as a flat "think of subtasks" prompt, it mostly adds calls and latency.

## Cross-paper evidence

- **ReAcTree (2511.02424, 2025-11; v2 2026-02).** A dynamically built agent tree in *subgoal* space, with sequence/fallback/parallel control-flow nodes and two memories (episodic per subgoal, working memory shared across nodes). On WAH-NL with Qwen 2.5 72B it reaches **61% goal success vs ReAct's 31%** (nearly double), and a 7B ReAcTree reaches 37%, beating several 70B flat baselines. Removing memory still leaves 72B ReAcTree at **31.0% vs 13.0%** for 72B ReAct, so the hierarchy itself, not memory, carries a large part of the effect. Control-flow ablation: all flows > sequence+fallback > sequence-only. Cost: more decision steps and longer runtime than ReAct at the same model size, in exchange for +25 pp GSR.
- **TaReD (2610.11268, 2026-10).** Tools are organised into a capability hierarchy; the agent discovers tools on demand and recursively decomposes a task into a subtask tree whose levels align with the capabilities required at each stage. On AppWorld Test-C: **TGC 69.3% vs ReAct 51.3%, Plan-and-Solve 29.3%, ADAPT 46.7%**; SGC 48% vs 26/16/22%; ATVS 80.28 vs 66.81/60.60/66.01. The decisive ablation is tool awareness: full tool injection 52.0 TGC, predictor subset 51.3, expandable subset 58.7, **hierarchical tool awareness 69.3**. A flat selector hid a necessary tool in **12% of tasks, accounting for 24.3% of all failed cases**.
- **HTN-Orchestrate (2610.22195, 2026-10).** Two layers: an HTN Planner that keeps the subtask hierarchy and precedence dependencies and defers decomposition until prerequisite results exist, and local Orchestrators that schedule workers for leaf subtasks; results propagate under AND semantics and the task network is rebuilt when the current decomposition cannot resolve the task. With the same backbone (DeepSeek-V4.1-Flash) it gets **89.73% on BrowseComp (ReAct +15.80 pp, Agent Team +2.45 pp)**, 73.44% on SUPERChem (+4.69), 46.00 rubric on PRL-Bench (+10.19 over Agent Team), 79.00% on FSO. On 200 BrowseComp questions, worker concurrency is 2.47 vs 1.70 for Agent Team, and among the 165 questions both solve it finishes faster on 112 (median time ratio 0.699). Rebuild rate is **50.0% on questions it gets wrong vs 14.7% on correct ones**, i.e. the rebuild mechanism is a failure detector as much as a planner.
- **PseudoAct (2602.23668, 2026-02).** Instead of a tree, a synthesized pseudocode plan encodes sequence, conditionals, loops and parallel composition, executed by a control-flow executor. FEVER: **accuracy 88.24 / F1 83.35, +20.93 accuracy and +19.19 F1 over the strongest baseline (DFSDT)**; HotpotQA 82.14% accuracy. The mechanism is explicit termination conditions and data dependencies, which remove infinite loops and redundant exploration that a growing ReAct history invites.

## Recurring pattern

Across the four, the effective unit of decomposition is the *capability boundary* (a tool group, an organ, an executable action), not an arbitrary semantic split. ReAcTree expands a subgoal when the node is too complex; TaReD splits where tool capabilities change; HTN defers splitting until prerequisite outputs exist; PseudoAct encodes the control structure that the executor can actually follow. All four keep the plan outside the executing step, and all four report that flat ReAct degrades as history grows.

## Contradictions and failure modes

- **Hierarchy is capacity-dependent.** ReAcTree's own analysis: smaller models can struggle to exploit the extra structure, while the 72B model gains most; the 7B result is good but not uniformly better than every baseline on every split. Do not assume a 3M-parameter model can run a tree policy without external scaffolding.
- **Decomposition overhead is real.** TaReD names the extra model calls and execution time of navigating capability levels as a remaining limitation; ReAcTree needs more steps and runtime; HTN caps depth at 2 and rebuilds once per epoch to bound cost.
- **Decomposition can hide the needed tool.** TaReD's 12% blocking-omission rate is the clearest warning: a plan that looks reasonable can exclude the one capability required, and the failure surfaces late.
- **More rebuilds can mean worse planning, not better.** HTN rebuilds twice as often on failures; a rebuild trigger based on model uncertainty alone would fire constantly. Gate rebuilds on *verified* contradictions, not on the planner's discomfort.
- **Plan errors are global.** PseudoAct's plan is a single object; a wrong branch or termination condition invalidates the whole execution, unlike a local ReAct mistake.

## Applicability to Rebar

Rebar is unusually well positioned for capability-aligned decomposition because its capabilities are already discrete Rust organs with typed contracts. The natural design is a **plan-ledger organ**, not a bigger prompt:

1. **Typed subtask nodes.** Each node: `goal`, `owner` (organ/tool), `preconditions`, `postconditions`, `status` (pending/active/done/failed/blocked), `evidence` (typed returns), `parent`, `children`, `depends_on`. This is a Rust data structure; the 3.08M network only proposes the next node or fills its arguments.
2. **Capability index = tool hierarchy.** Reuse TaReD's idea directly: index the organ registry by capability, expose the level that matches the current subtask, and expand only on demand. With Rebar's small registry this is cheap; it becomes essential as integrations grow.
3. **AND/OR propagation.** HTN's AND semantics fit deterministic organs: a parent is done only when all required children have verified postconditions. Rebar's deterministic tools can *verify* postconditions, which most LLM agents cannot.
4. **Rebuild from contradictions only.** When a postcondition fails and no pending node can explain it, rebuild the subtree from the verified facts (EDGAR/ProSPECT style). Do not rebuild on low confidence alone.
5. **Depth cap 2-3, breadth cap small.** Rebar's competence is local; a deep tree without a capable planner is a way to lose the thread. Prefer "decompose one level, execute, verify, then decompose the next" over a full upfront tree.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn (TGC/SGC) | 0% today | +8 pp | +20 pp | ReAcTree, TaReD, HTN (multi-turn is where structure pays) |
| BFCL non-live (multiple) | ~39.5% | +2 pp | +6 pp | TaReD tool-awareness ablation, smaller registry |
| LME (multi-hop subset) | ~24.9 EM | +0.5 EM | +1.5 EM | plan ledger keeps evidence linked |
| Overall BFCL v3 | ~24.5% | +2 pp | +6 pp | section means |

These are hypotheses from other models' results, not measurements at 3.08M parameters.

## Risk

- Over-decomposition: a 3.08M planner will happily split a one-step task into five. Gate on "can a single organ satisfy the postcondition?" before splitting.
- Context growth: the ledger must be rendered compactly (typed records, not prose) or it defeats its own purpose.
- Unverifiable postconditions: if the organ cannot check the postcondition deterministically, the tree cannot propagate status honestly; mark the node `unknown` rather than `done`.
