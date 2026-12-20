# 05 - Route recovery by diagnosed failure type; restore state before reflecting

**Claim.** Agents recover poorly not because they cannot retry but because they apply one fixed recovery strategy to every failure. The literature that measures this separates two decisions: *diagnose* what kind of failure occurred (invalid action, missing procedure, bad plan, missing evidence, tool fault, unrecoverable), then *choose* an action from a small typed set (repair locally, retry, replan, retrieve more, fix the tool, escalate). It also shows that restoring a known-good state is a different and often stronger action than reflecting in place. The honest effect size is modest for routing alone, large when diagnosis prunes a mismatched intervention set.

## Cross-paper evidence

- **Trace Triage (2612.09291, 2026-12).** Six-action recovery taxonomy over 1,212 labelled failed traces. A TF-IDF random forest predicts the recovery action at **0.500 macro-F1 vs 0.292 for domain-only routing** and 0.130 majority; the tested few-shot LLM classifiers reach 0.41. Offline recovery rises from **41.8% (domain-only policy) to 43.6%**; human-label routing 45.1%, oracle over evaluated actions 54.9%. Fixed policies: always-retry 24.9%, always-replan 27.2%, always-local-repair 32.9%. The oracle ceiling is only **3.3 pp above domain-only**, so routing is real but not where the big wins are.
- **DARC (2608.11772, 2026-08).** Diagnose the task family's failure modes on a dev set, *prune mismatched interventions* from a shared library, and freeze a verifier-selected success-cost policy before deployment. ALFWorld valid-unseen: base 39.55%, ACE 54.48%, **DARC 90.30%**. Finance macro accuracy 94.50% vs 80.50% (ACE) and 74.00% (MIPROv2). AppWorld: correct diagnosis **70.24% TGC vs 61.90% generic and 64.88% mismatched** recovery, with fewer steps (SGC 36.60 vs 42.97). Giving the base agent the same parsed metadata only moves it 39.55 -> 43.28%, so the gain is the policy restriction, not information access.
- **EDGAR (2612.05065, 2026-12).** Frozen-LM recovery with an execution dependency graph (revision candidates and relevant history), a persistent fact ledger, and a learned controller over {guided continuation, rollback, restart, reflective restart} using remaining budget and prior outcomes. Highest average success across six benchmarks at matched per-episode budgets; memories and controller transfer to a different backbone (Gemma-4-31B). Largest margins on ALFWorld and ToolMaze.
- **Lost in Recovery (2610.27954, 2026-10).** Computer-use agents, formalised as Transition-Consistent Recovery: identical downstream actions from the recovered and target states must yield identical outcomes. Explicit model-based recovery beats implicit recovery by **17.86% on average** across Linux and Windows, and improves Qwen3.5-9B over no-recovery in every setting (**+2.12% end-to-end** average). Even the strongest agents (Claude-Sonnet-4.6, GPT-5.4-CUA) recover prior states poorly, and for most agents recovery success *falls* as the maximum recovery-step budget rises.

## Recurring pattern

- **Diagnosis before action.** DARC's matched-metadata control and Trace Triage's class-specific results both say the value is in *selecting* the intervention, not in having more interventions.
- **Pruning is a first-class operation.** Removing actions that cannot help is often worth more than adding a better action.
- **Restoration is not reflection.** Rollback/restart is a distinct action with a much higher fix probability (see the toy below) and should be preferred when a checkpoint exists.
- **Persist facts across recovery.** EDGAR's ledger exists because a restart otherwise re-derives everything; recovery without memory is expensive and repetitive.

## Contradictions and failure modes

- **Routing alone is a small lever.** Trace Triage: +1.8 pp over domain-only, with an oracle only 3.3 pp higher. Do not expect a recovery router to rescue an agent.
- **Advice can be worse than nothing.** See finding 04; AgentFaultBench's -8.33 pp and Llama's stop behaviour.
- **DARC's results are single-seed in several settings.** Treat the 90.30% as a strong signal, not a stable estimate.
- **More recovery steps can hurt.** Lost in Recovery finds recovery success decreasing with the maximum step budget for most agents: a recovery loop that cannot restore state just burns the budget.

## Applicability to Rebar

Rebar is the best case for this because a Rust runtime can checkpoint and restore exactly, and organs produce typed failures.

1. **Typed recovery action set.** `Retry`, `RepairArgs`, `RereadSchema`, `RetrieveMore`, `ReplanSubtree`, `RestoreCheckpoint`, `FixTool`, `Escalate`. The 3.08M model may choose among at most 2-3 admissible actions that the organ offers; the organ filters.
2. **Diagnosis table, not a model.** Key on `ToolError.kind` + postcondition status (`satisfied`, `violated`, `unknown`) + progress delta. E.g. violated postcondition + same-tool retry available -> `RepairArgs`; repeated identical failure -> `RestoreCheckpoint`; unknown evidence -> `RetrieveMore`.
3. **Checkpoint every few steps.** The toy below puts the optimum near 3 steps when a rollback fixes 90% and in-place reflection 30%; the plan ledger's node boundaries are natural checkpoints.
4. **Fact ledger survives restart.** Keep verified facts and their evidence refs outside the restored state so a restart does not redo retrieval.
5. **Budget-aware stopping.** Every recovery attempt spends the remaining budget; the controller must compare expected gain against the budget (EDGAR's controller input).

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn | 0% | +5 pp | +14 pp | typed recovery + checkpoint restore |
| BFCL non-live | ~39.5% | +1 pp | +4 pp | fewer invalid retries |
| Overall BFCL v3 | ~24.5% | +1.5 pp | +4.5 pp | section means |
| LME | ~24.9 EM | 0 | +0.4 EM | only if a wrong fact is restored |

## Risk

- **Misdiagnosis.** A wrong recovery action can be worse than a retry; keep `Escalate` and cap consecutive recovery attempts.
- **Checkpoint memory.** Diffs, not full snapshots, for every step; full snapshots only at node boundaries.
- **State restoration may be impossible in real environments.** Rebar's tools are largely deterministic, but any external side effect (file write, HTTP POST) is not restorable; mark such actions irreversible before execution and require confirmation.
