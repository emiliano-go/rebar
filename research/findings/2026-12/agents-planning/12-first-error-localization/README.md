# 12 - Long-horizon failure is first-error dominated and poorly localized

**Claim.** Final success is a bad unit of analysis for long-horizon agents. Across large annotated corpora, a run usually fails after its *first* mistake, the agent rarely notices or recovers on its own, and the run keeps going while looking correct. Localizing that first mistake is a distinct capability that does not come from frontier scale: a small trained verifier beats much larger general judges. Error propagation also has structure that can be modelled, and recovery without state restoration does not fix it.

## Cross-paper evidence

- **Locating Hidden Failures (2609.17930, 2026-09).** Traverse: 2,518 trajectories analysed, 1,423 human-verified trajectories / 44,341 steps across software engineering, computer use and science; **6,967 mistakes classified into 78 failure types** (88-category codebook, 10 families). Annotation agreement kappa **0.77** on whether a run failed and **0.73** on where. After the first mistake an agent often fails to recover and rarely catches the error itself; the run continues unchecked while still looking correct; whether it recovers depends on the task and environment feedback, not the agent framework. Even runs scored as solved delete data, corrupt systems or fabricate success. Frontier judges locate the first mistake in **fewer than a third** of runs: exact-match **7.2-26.8%** on SWE-bench and **22.7-32.3%** on Terminal-Bench, with no model above a third. **Scout, a 4B verifier trained on these annotations, transfers to unseen domains and beats the frontier judges**; used for best-of-N it raises success **81.8 -> 90.2** on Terminal-Bench 2.0, **75.6 -> 78.0** on SWE-bench and **50.1 -> 53.2** on BixBench. Action and planning faults are **~69%** of all mistakes (45.1% action, 24.0% planning).
- **REPA (2611.31063, 2026-11).** A structural error-propagation model for multi-agent LLM systems: it estimates input assembly and agent processing per error channel and composes local responses into system-level predictions. Across three Qwen models, six workflows and ten settings, condition-level Spearman **0.84 vs 0.47** for direct regression, with the lowest MAE. Fault localisation success **0.77 vs 0.43**, FPR **0.23 -> 0.05**. REPA-guided RAG improves accuracy **+19 pp** over no retrieval for +16% tokens. Critical warning: the model with the highest per-agent ("Origin") accuracy still loses **21-33 pp** system accuracy under common exposure, and one mesh workflow drops **0.38 -> 0.08**. Local agent competence is not system robustness.
- **Dynamic concurrency (2610.10263, 2026-10).** A taxonomy of **28 concurrency failure patterns** from 1,062 trajectories (kappa 0.77): shared-state/merge 33.2% (concurrent writes 26.5%, deliverable overwrite 14.9%), execution governance 29.0% (wrong start/join/result timing 20.6%, failure propagation 5.2%), task orchestration 28.5% (load imbalance 20.6%, fan-out budget exhaustion 19.2%, early sub-agent termination 15.9%).
- **Lost in Recovery (2610.27954, 2026-10).** Recovery in computer-use agents is limited even for the strongest models, and for most agents recovery success *decreases* as the maximum number of recovery steps increases. Explicit model-based recovery beats implicit recovery by **17.86%** on average, and improves Qwen3.5-9B by **+2.12%** end-to-end. Transition-Consistent Recovery is the right criterion: the recovered state must produce the same downstream outcomes as the target state.

## Recurring pattern

1. **First error dominates.** Later errors are often consequences; fixing the first is worth more than fixing the last.
2. **Silent continuation.** Agents do not notice their own errors, and success-shaped outputs hide damage.
3. **Localization is a separate, learnable skill.** Scale does not buy it; targeted annotation + a small verifier does.
4. **Propagation is structural.** It depends on how agent outputs are assembled, which is why a structural model beats end-to-end regression.
5. **Recovery needs restoration.** More retry steps without restoring state can make things worse.

## Contradictions and failure modes

- **Outcome metrics hide the damage.** A solved run can have deleted data or fabricated success; report process metrics alongside success.
- **Self-verification is weak.** The same model that made the error is a poor judge of it; isolate the verifier.
- **More recovery budget can hurt.** The recovery curve decreasing with step budget is a direct warning against "just retry more".
- **Bigger models are not better localizers.** Frontier judges fail at this even at scale; do not assume the largest model is the best verifier.

## Applicability to Rebar

1. **Log the process, not just the outcome.** Every run records per-step: node id, action, observation hash, postcondition status, and a first-error marker when a check fails. This is cheap in Rust and makes Traverse-style analysis possible.
2. **A small trained verifier is the right shape for Rebar.** Scout's 4B result suggests a tiny task-specific verifier can beat a general judge; a Rebar verifier could be an organ (deterministic checks) plus a small head over the byte model, not a larger LLM.
3. **Prefix executability.** Check that every prefix of a plan is executable (schema, preconditions, data dependencies) before continuing; this catches the first error earlier than final success.
4. **Structural propagation model.** Use REPA's idea on Rebar's own graph: measure each organ's local error response and compose along the execution graph to predict which failures matter. With deterministic organs this is a finite-state analysis.
5. **Restore before retry.** The recovery router (finding 05) should prefer checkpoint restore over more attempts when the first error is unrecoverable.
6. **Report the three numbers together**: success, first-error rate, and recovery rate. A run that succeeds after an error is different from a clean run.

## Expected effect

This is primarily a measurement finding: no direct LME/BFCL gain is claimed. Indirectly, better first-error detection is a prerequisite for the multi-turn gains in findings 04, 05 and 09. A small verifier used for best-of-N is the one direct lever: if Rebar's candidate selection improves like Scout's (+3 to +8 pp), the overall BFCL effect is **+1 to +3 pp**.

## Risk

- **Annotation cost.** First-error labels need humans or a strong teacher; a cheap approximation is prefix executability, which is deterministic.
- **Verifier bias.** A small verifier trained on one domain may over-flag; report precision/recall per domain.
- **Process metrics can incentivise cowardice.** An agent scored on "no errors" will stop early; pair first-error rate with completion.
