# 06 - Score the trajectory, not just the final state: prefix executability, effects, and stage decomposition

**Claim.** Final-state and final-answer scores hide the failures that matter for agents: unexecutable intermediate calls, unrequested destructive writes, redundant steps, registry violations and format-instruction misses. A process-level evaluator that replays every prefix and decomposes failure by stage changes which methods look best and gives actionable attribution. For Rebar, whose whole selling point is that every claim is enforced by a gate that can fail, this is the most natural organ to build and the one that makes the other 12 findings measurable.

## Cross-paper evidence

- **Prefix Executability (2610.40444, 2026-10-29).** Defines executable prefixes under tool schemas, state preconditions and data dependencies; metrics PEC (prefix survival curve), First-Error Depth, Trajectory Executability Rate, AUC-PEC and Recovery Rate. On BFCL v3 multi-turn, ToolSandbox (200-example stratified samples) and all 164 Airline/Retail base tasks of tau3-bench: outcome-only and prefix-level rankings **diverge**; unverified plan conditioning can improve final success while sharply reducing executability, whereas pre-execution validation consistently improves TER, AUC-PEC and early PEC across three LLM conditions.
- **Effect-aware BFCL audit (2611.02978, 2026-11-02).** The official multi-turn checker grades only final state, so extra calls are free and confirmation is penalized: **322 of 734** base-category reference turns act destructively without confirmation. A judge-free replay scorer reproduces BFCL on all **800** reference trajectories and adds unrequested destructive calls, duplicate writes, redundant reads, surplus steps and their token cost. On 11 open models ranking is preserved (rho=0.98) but the leader loses **14.5 points** to unrequested destructive calls and surplus steps are **2-28%** of input tokens.
- **RGFC / TAAG (2611.18622, 2026-09-17).** Registry-scaled benchmark from BFCL, Glaive v2 and Tool-Call-Data with registries of **5 to 3,000 functions**; a deterministic stage-decomposed evaluator checks registry conformance, structural completeness and argument grounding separately. Across six sub-4B models, registry scale dominates: single-pass TAAG pass rate falls **0.626 -> 0.091** on BFCL, **0.654 -> 0.244** on Glaive, **0.649 -> 0.133** on Tool-Call-Data when moving from small to large registries. Repeated feedback improves some intrinsic grounding metrics but not end-to-end F1 consistently, at substantially higher token cost.
- **IFEval-FC (2509.18420, 2025-09-22).** 750 function-calling cases with verifiable format instructions embedded in parameter descriptions (quotes, ISO dates, no punctuation, etc.), scored fully algorithmically. **No evaluated model surpassed 80% accuracy**, despite these constraints being trivial for humans - argument *format* compliance is a separate axis from argument correctness that BFCL's AST checker does not test.
- **Rebar's own harness (local).** `tool_system/bfcl_official.py` already implements the official v3 aggregation (`overall = mean(non_live, live, multi_turn)`; non-live and multi-turn unweighted, live count-weighted) and a route/action/args funnel. The local 400-case run shows why the funnel matters: args 23.0% vs action 69.0% vs route 97.0%, with wrong_args = 184 of 400 cases.

## Contradictions and failure modes

- **Official scores can rank unsafe agents higher.** The BFCL checker rewards completing the final state, regardless of how many destructive calls it took (2611.02978).
- **Point success and executability can move in opposite directions** (2610.40444). Optimizing the headline can make the trajectory worse.
- **More feedback is not more signal.** Repeated evaluator feedback raised intrinsic metrics but not end-to-end F1 in RGFC, at real token cost.
- **Evaluator strictness cuts both ways.** AST strictness rewards exact structure; IFEval-FC shows format instructions are missed even when structure is right.

## Applicability to Rebar

Build an **evaluator organ** rather than a product feature - it does not need the model to change:

1. **`trace_replay` (Rust/Python analysis).** For every logged run, replay calls against the simulator and compute per-prefix executability (schema valid, preconditions, argument sources), first-error depth, and recovery. Output a PEC curve per category.
2. **Effect declarations.** Attach to every Rebar tool a declaration `{read|write, idempotent, destructive, footprint}` and report unrequested destructive calls, duplicate writes and redundant reads next to the official score. This is the CAREFUL layer and it can be applied to existing BFCL logs without touching product code.
3. **Stage decomposition in the harness.** Report route / action / args / irrelevance as a funnel with conditional rates (already partly present), plus a registry-conformance stage and an argument-grounding stage.
4. **Format-instruction suite.** Add an IFEval-FC-style check to Rebar's own tests: parameter descriptions with verifiable formats, scored algorithmically.

## Expected effect (BFCL v3)

Direct: **0 pp** - this is measurement. Indirect: high, because it determines whether findings 01-05 and 07-13 are real. The local funnel already reorders priorities (argument binding first, routing second). The effect-aware view could show 2-28% token waste and 14.5-point safety gaps that the official score does not record.

## Risk

- New metrics can fragment attention; keep the official number as the headline and the process metrics as diagnostics.
- Effect declarations are annotations and can be wrong; derive them by executing tools in the simulator and diffing state where possible, and adjudicate destructive labels.
- Replay fidelity: agent evaluations are sensitive to randomness and hidden state; a replay must pin seeds and record environment fingerprints.
