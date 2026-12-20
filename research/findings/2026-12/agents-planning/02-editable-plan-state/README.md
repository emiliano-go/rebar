# 02 - Keep the plan as editable state, not an append-only transcript

**Claim.** Long-horizon agents fail less when the plan is an external state object that can be *rewritten* as evidence arrives, and the transcript is treated as a log rather than the source of truth. Every paper in this cluster that compares the two representations finds the same direction: editable/structured state beats append-only history at equal or lower token cost, and the gain concentrates exactly where later evidence invalidates earlier decisions. The corollary is that "just keep the whole history" is a strategy that wins only while the budget is large.

## Cross-paper evidence

- **DiffuPlan (2610.24717, 2026-10).** A diffusion-LM search agent keeps one editable planning state and reconstructs only the affected steps when later evidence resolves an entity or changes the route. In a matched 2x2 ({editable, append-only} x {diffusion, AR source model}) with identical data and training, editable state improves the diffusion agent by **+2.44 F1** (47.80 -> 50.24) and cuts generated tokens **411 -> 338 (-18%)**, while the AR source model gains only **+0.47**. The gain is mechanism-aligned: **+0.20 F1 when no edit is requested, +4.63 with multiple updates, +7.12 when replanning is required**. EPM (marginalising equivalent expansion paths) lifts validation EM 31.64 -> 42.19, F1 43.46 -> 53.12 and format validity 73.83% -> 93.75%.
- **RE-TRAC (2602.02486, 2026-02).** After each trajectory the agent writes a structured state (evidence, uncertainties, failures, future plans) and the next trajectory is conditioned on it instead of on the raw history. BrowseComp improves **15-23% over ReAct** with frontier models; on o3 training-free, BrowseComp300 **69.8 vs ReSum 51.9 and IterResearch 62.7**, BrowseComp-ZH 64.6 vs 59.3/60.5, GAIA 75.0 vs 70.5/73.8. Tool calls and tokens fall monotonically across rounds. A 4B model: standard SFT 15.7 -> inference-only Re-TRAC 16.2 -> trained on Re-TRAC trajectories **30.0**. The authors also report the failure mode: the model can over-rely on the summary and get stuck in the previous search path.
- **Stateless Language Agents (2610.07625, 2026-10).** The harness owns the research state (candidate solutions and measured outcomes); no agent carries its conversation across invocations, and a fresh role-specific context is reconstructed each time. On SWE, kernel optimisation and algorithm design at budgets up to one billion tokens, SLA gets the best final result on every task and matches the strongest kernel baseline with **over 84% fewer tokens** (93.1% fewer on the Anthropic kernel task: 67.9M vs 986.3M). The Advisor that reads harness-summarised evidence uses **0.24-0.51% of tokens** and 1.2-2.3% of cost, versus 8.4-10.7% / 6.1-7.4% for a baseline's Shepherd. Evaluation lesson: SLA trails at 25% of the budget and leads at 100%, so short horizons misjudge state designs.
- **Context as a Tool (2512.22087, 2025-12).** Context maintenance becomes a callable tool: a structured workspace of stable task semantics, condensed long-term memory and high-fidelity recent steps; the agent decides when to fold history into an actionable summary. SWE-Compressor reaches **57.6% solved on SWE-Bench Verified** at 32B and **+8.3%** over ReAct at long turn limits, staying stable under a bounded context budget.

## Recurring pattern

The useful distinction is **authoritative state vs evidence log**. The state is small, typed, and rewritten; the log is large, immutable, and searched. Systems that conflate them either grow without bound (append-only) or lose evidence (naive summarisation). The successful designs keep both: a compact current state plus a searchable raw store (RE-TRAC's structured state, CAT's workspace, SLA's harness-owned state).

## Contradictions and failure modes

- **Summaries can capture the agent.** RE-TRAC explicitly reports that the model may over-rely on the previous summary and fail to explore other branches. The state must be advisory to the *policy* but authoritative only for *facts*; keep an escape hatch to the raw log.
- **A rewrite can be wrong.** DiffuPlan needs EPM precisely because a revision has many equivalent expansion paths; without marginalisation the supervision is arbitrary. A Rebar ledger needs an audit trail of superseded values, not destructive overwrite.
- **It is not free at large budgets.** In the toy below, append-only catches up to editable state once the context cap is several times the state size. The claim is about the tight-budget regime, which is the regime Rebar is in.
- **Statelessness shifts cost to reconstruction.** SLA needs an Advisor and explicit assignment to make fresh contexts work; without that, stateless agents duplicate work.

## Applicability to Rebar

Rebar already has the right substrate: a deterministic runtime that can own state outside the 3.08M network. The design is a **plan ledger with revision**:

1. **Authoritative ledger.** A Rust structure holding the current plan: nodes with `goal`, `owner`, `status`, `value` (latest verified result), `superseded` (audit trail), `evidence_refs`. The network never sees superseded values unless it asks.
2. **Render a working set, not the ledger.** Each turn, render only: the active node, its pre/postconditions, the current values of its dependencies, and the last k raw observations. The full ledger stays addressable by the organ.
3. **Revision as an explicit operation.** When a tool result contradicts a ledger value, the ledger does a typed `revise(node, new_value, reason, evidence)`; the old value moves to `superseded`. This is exactly DiffuPlan's edit, but implemented deterministically in Rust.
4. **Structured round summaries.** At the end of a subtask, write a compact state (what was established, what is uncertain, what failed, what to try next) and start the next subtask from it, RE-TRAC style.
5. **Do not let the model diff.** A 3.08M byte model should not be asked to compute what changed; the organ computes the diff and shows only the affected span.

This fits the existing `plan_ledger`-style tests in `tool_system/` and needs no model change.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn | 0% | +6 pp | +15 pp | state tracking is the prerequisite for dependent calls |
| BFCL non-live (multiple) | ~39.5% | +2 pp | +5 pp | fewer repeated/stale calls |
| LME multi-hop | ~24.9 EM | +0.5 EM | +1.5 EM | evidence-linked state |
| Overall BFCL v3 | ~24.5% | +2 pp | +5 pp | section means |

## Risk

- **State drift.** If the ledger accepts an unverified value, every later node inherits it. Only verified postconditions may write.
- **Audit cost.** Keeping superseded values grows the store; cap by subtask and archive on completion.
- **Over-rendering.** Showing the whole ledger each turn recreates the append-only problem. The working-set renderer is part of the design, not an optimisation.
- **The model may ignore the state.** If the network does not condition on the rendered ledger, the organ is decoration; measure with a read-only vs editable ablation (see experiments).
