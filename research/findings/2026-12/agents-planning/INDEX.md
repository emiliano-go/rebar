# Index - agents / planning / test-time compute scan (2026-12-19)

Scope: arXiv 2025-12-19 to 2026-12-19, prioritising 2026-09..2026-12 plus foundational late-2025 work. Discovery: 13 OpenAlex queries over the 12-month window produced 804 unique arXiv candidates; the top-ranked 86 were downloaded and 71 papers were read (abstract plus results, ablation and limitation sections) via PDF text extraction. 14 cross-paper findings.

Access notes for this run: the arXiv search API and HTML search returned HTTP 429 under load, so discovery used OpenAlex and full texts were fetched from arxiv.org/pdf; no GPU or local model server was used, so every experiment here is stdlib/numpy CPU arithmetic or simulation. No product code was edited.

## Ranked by promise x confidence for Rebar

| Rank | Finding | Mechanism | Est. effect | Confidence | Effort | Evidence |
|---|---|---|---|---|---|---|
| 1 | [04 Error delivery and mandatory verification](04-error-delivery-verification/README.md) | typed ToolError + retained failure + forced postcondition check | BFCL multi-turn +7 to +18 pp | High | S-M | Same Error Different Recovery, When Tools Lie, AgentFaultBench, ProSPECT |
| 2 | [05 Recovery routing and state restore](05-recovery-routing-and-restore/README.md) | diagnose failure type, then repair/rollback/escalate | BFCL multi-turn +5 to +14 pp | High | M | Trace Triage, DARC, EDGAR, Lost in Recovery |
| 3 | [01 Hierarchical capability decomposition](01-hierarchical-capability-decomposition/README.md) | subtask tree aligned to organ capabilities, AND propagation | multi-turn +8 to +20 pp | High | M | ReAcTree, TaReD, HTN-Orchestrate, PseudoAct |
| 4 | [02 Editable plan state](02-editable-plan-state/README.md) | authoritative ledger + revision, render working set only | multi-turn +6 to +15 pp | High | S-M | DiffuPlan, RE-TRAC, Stateless Agents, Context as Tool |
| 5 | [06 Memory credit and pollution](06-memory-credit-and-pollution/README.md) | credit before write; records durable, abstractions task-scoped | LME +0.5 to +2.0 EM | Medium-high | M | More Memory Worse Agents, CHIME, Epistemics, AMA-Bench |
| 6 | [03 Retrieve-vs-think boundary](03-retrieve-vs-think-boundary/README.md) | per-step typed decision; insufficiency vs conflict | LME +0.5 to +1.8 EM | Medium-high | S-M | Adaptive Retrieval, Interpretable Uncertainty, Disc, BRIDGE |
| 7 | [14 Small-model agent competence](14-small-model-agent-competence/README.md) | procedures + code actions + outcome credit, not self-diagnosis | BFCL +2 to +6 pp | High | M-L | PinPatch, Youtu-LLM, RS-Claw, MagicAgent |
| 8 | [12 First-error localization](12-first-error-localization/README.md) | process metrics + small trained verifier | best-of-N +1 to +3 pp | High | M | Locating Hidden Failures, REPA, dynamic concurrency, Lost in Recovery |
| 9 | [09 Verifier-guided search calibration](09-verifier-guided-search-calibration/README.md) | verifier hierarchy, stochastic selection, matched granularity | BFCL +0.5 to +2 pp | Medium-high | M | CF-Beam, VGSC, GRACE, GAR, When to Trust |
| 10 | [11 Reflection prospective and trained](11-reflection-prospective-and-trained/README.md) | reflect before irreversible actions; train the Reflect action | BFCL +1 to +3 pp | Medium | M | MAR, PreFlect, Agent-Reflex, Failure makes stronger, Agentic OPD |
| 11 | [10 Budget as signal and confound](10-budget-as-signal-and-confound/README.md) | train/eval across budgets; risk-controlled stopping | measurement; cost -10 to -25% | High | S | Budget Internalization, Budget Boundary, Conformal Thinking, It's the Problem |
| 12 | [13 World models for agent planning](13-world-models-for-agent-planning/README.md) | model decision effects; calibrate before search; selective imagination | BFCL +2 to +6 pp | Medium | M-L | Agent-Editing WM, CALICO, WorldEvolver, Tiresias |
| 13 | [08 Scoped, gated test-time adaptation](08-scoped-gated-test-time-adaptation/README.md) | adapt one small surface, gate on shift, frozen fallback | LME +0.3 to +1.2 EM | Medium | M | JEPA-TTT, Agentic-TTT, Harness Learning, P-TTT |
| 14 | [07 Coordination structure over agent count](07-coordination-structure-over-agent-count/README.md) | one coordinator + typed returns; shared bounded substrate | BFCL +0 to +8 pp | Medium | S-M | ScaleMAS, Theory of Scene, dynamic concurrency, LangGraph study |

"Est. effect" is a hypothesis transferred from other models' results, not a Rebar measurement. The BFCL column assumes the official v3 aggregation (`overall = mean(non_live, live, multi_turn)`), so a +10 pp move in one section is +3.33 pp overall.

## Key insights across the corpus

1. **Structure beats scale for agentic control.** Explicit plan state, typed errors, capability-aligned subtasks and executable procedures recur in every cluster. Small models gain most from moving work into the harness (01, 02, 14); large models gain from better coordination (07) and better verifiers (09).
2. **The first unrecovered error is the unit of failure.** Agents recover in only 30.5% of runs after their first mistake and never notice it in 38.5%; frontier judges locate it in under a third of runs, while a 4B trained verifier beats them (12). Recovery, not initial planning, is the bottleneck.
3. **Verification must be mandatory, granularity-matched and calibrated.** Optional checks are skipped (100% -> 80% recovery), step-level checks compound noise with horizon, and deterministic checks are the only reliable step-level signal (04, 09).
4. **Budgets are learned constraints and evaluation confounds.** Fixed-cap training buys in-budget accuracy by destroying beyond-budget scaling (+34.8 pp at 4K, -30.2 pp at 64K); report cap, realised cost, candidates, stopping rule and selector together (10).
5. **Memory's danger is abstraction reuse, not storage.** A wrong rule retrieved across tasks does more damage than a wrong record; keep records, expire rules, assign credit before writing (06).
6. **More agents usually costs more than it adds.** Shared substrate or one coordinator beat unstructured teams; dynamic concurrency spans -11.9 to +2.3 pp at 1.4-3.3x tokens; most "multi-agent" systems are workflows (07).
7. **Adaptation and world modelling must be scoped and calibrated.** Adapt the predictor, not the representation; model decision effects, not observations; point-estimate search is overconfident (08, 13).

## Residual questions

- **Scale transfer.** Every result is from roughly 1B-70B models. Rebar is 3.08M; effect sizes are upper bounds, and capacity cliffs (verifier calibration, ledger conditioning) will arrive earlier.
- **Does the byte-level model condition on a structured ledger at all?** Finding 02 needs a read-only vs editable ablation to avoid building a decorative organ.
- **Which failure type dominates Rebar's multi-turn runs?** The decomposition/execution/verification split (E3 in 01) is unmeasured and decides whether the next organ is a planner or a verifier.
- **Multi-turn is still 0.** Is that a capability gap, a harness gap, or both? Prefix-executability instrumentation (12) would answer it.
- **No calibrated local verifier.** Finding 09's tier assignment depends on measuring AUC/ECE of Rebar's own scores, which has not been done.
- **Retrieval coverage/conflict signals.** Finding 03 assumes the organ can estimate them; no local evidence yet.
- **Training levers are untested at this scale.** Agentic mid-training and masked failure-aware SFT are the best-evidenced options (14), but none has been run on a 3M byte model here.

## What is in each folder

Each finding has `README.md` (claim, cross-paper evidence, contradictions, applicability to Rebar, expected effect, risk), `sources.md` (arXiv IDs, dates, URLs, verbatim quotes) and `experiments.md` (CPU-feasible experiment or plan, harness ablation, analysis). `papers-read.md` lists the 71 papers read and the method used.
