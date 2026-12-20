# 03 - A state ledger with argument provenance, and an explicit ask/decline decision

**Claim.** In multi-turn tool use, most remaining failures are not wrong-tool failures but wrong-argument failures: a value is fabricated, stale, or copied from the wrong turn, or the agent executes when it should ask for a missing value or decline. The recurring fix is a **per-turn state ledger** that records where every argument value came from (user words, a tool result, a document span), plus a **pre-call gate** with four outcomes: execute / ask / retrieve / decline. Papers across synthesis, RL and evaluation converge on this, and Rebar's own BFCL artefact shows argument binding as its largest failure bucket.

## Cross-paper evidence

- **SAP (2609.06124, 2026-09-05).** "Even when a model selects the correct tool, task execution may still fail because the model fills tool arguments with fabricated, stale, or weakly grounded values." SAP carries per-argument provenance tags on finite-state-machine edges, samples state-transition trajectories, and validates at each turn; SAP-4B is competitive on BFCL v4 multi-turn and tau2 Retail/Airline with much larger models. It also reports argument-dependency statistics showing how many turns a value must survive before consumption - the quantity Rebar's ledger would track.
- **StateForge (2611.38108, 2026-11-27).** Synthesizes trajectories under a *shared state-change target*: a candidate passes only if its realized state diff equals the reference diff (`Diff(S0, S_tau) == Delta`) plus protocol/replay validity. A 4B model reaches **91.17% macro tau2-Bench**, **43.33% DeepPlanning Shopping**, **27.25% BFCL-v3 Multi-Turn**. The lesson is the verification unit: grade the state change, not the text.
- **StateAlign (2611.16304, 2026-11-12).** Agents "sometimes execute when they should ask for information, retrieve it, or decline an infeasible request, even when reasoning identifies missing information": **95% of responses identify the missing value in reasoning, but only 65% ask the user for it**. After state-contrastive training, proposing execution with an unprovided value or missing argument falls to **6.4%** (ToolRL 10.5%, LoopTool 10.2%); BFCL v4 multi-turn **45.5% -> 55.2%** on Qwen3-8B; no-tool hallucination **62.2% -> 56.1%**; 14B BFCL 54.8% vs AWM 55.5%; When2Call improves at all three sizes.
- **Effect-aware BFCL audit (2611.02978, 2026-11-02).** The official multi-turn checker "checks only the final state of a simulated service, never the calls that produced it. Extra calls cost nothing, no function doc says what a function does, and the scripted user never answers a proposal, so a model that asks before deleting or paying fails the turn; **322 of the 734 reference turns in the base category act destructively without confirmation**." On 11 open models the effect-aware score preserves ranking (rho=0.98) but the leader loses **14.5 points** to unrequested destructive calls, and surplus steps are **2-28%** of input tokens.
- **Small agents should know what their tools do (2610.35981, 2026-10-26).** Effect-aware SFT raises Qwen3-4B task success **53% -> 99%** in distribution and **52% -> 81%** on a held-out split with unseen task kinds and distractor tools; BFCL multi-turn **21.9 -> 26.6**.
- **SecondChance (2611.31586, 2026-11-23).** Across natural errors from tau2-bench, BFCL and AppWorld, recovery is rare: the best model completes only **16%** of recoveries unaided and **27%** with repair guidance; correcting is not recovering (Llama-3.3-70B corrects 26% of tau2 errors but completes none).
- **Rebar's own BFCL official subset (local, 400 cases, `bfcl-official-w04-base.json`).** route 97.0%, action 69.0%, args 23.0%, irrelevance 95.4%; ladder: **wrong_args=184 (46% of all cases)**, right_route_no_action=57, right_route_wrong_action=55, no_route=7, wrong_route=5. Conditional args|action is only 33.3%. The dominant bucket is argument binding, not tool selection.

## Contradictions and failure modes

- **The official checker rewards the wrong behavior.** Because only the final state is checked, extra and destructive calls are free, and asking for confirmation is penalized (2611.02978). A Rebar gate that asks before destructive actions could *lose* official points while being safer; this is a measurement conflict to resolve explicitly.
- **State can be right in reasoning and wrong in action.** 95% vs 65% in StateAlign is the clearest statement: internal knowledge of the missing value does not become a question without a decision-level gate.
- **Provenance does not guarantee validity.** A value can be correctly copied from a stale tool result; the ledger must timestamp entries and mark superseded values.

## Applicability to Rebar

Rebar already enforces the core invariant - "a value is written only when that value appears in your own words" - but the local BFCL funnel shows argument errors still dominate, because the current system has no explicit per-argument source ledger across turns.

1. **`state_ledger` (Rust organ).** Append-only entries `{turn, key, value, source_kind: user|tool_result|doc_span|default, source_ref, valid_from, superseded_by}`. Every argument must bind to an entry; unbound arguments are a hard error with reason `no_value`.
2. **`pre_call_gate` (Rust rule).** Four outcomes with named reasons: `execute` (all required args bound and fresh), `ask` (a required arg is missing but user-suppliable; emit one targeted question), `retrieve` (missing but available from a tool/doc; emit the retrieval call), `decline` (the request is infeasible with the current registry; reason `access_denied` / `tool_ambiguous` / `no_tool_fits`).
3. **Staleness rule.** A ledger value derived from a tool result is invalidated when a later call mutates the same entity; the gate must re-retrieve or ask.
4. **Destructive-action confirmation.** Mark tools with write/destructive effects and require an explicit user confirmation before the call; keep it as a separate trace flag so the official run and the safe run can both be reported.

## Expected effect (BFCL v3)

| Category | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| simple | 50% | +2 pp | +6 pp | fewer unbound args |
| multiple | 39.5% | +4 pp | +10 pp | args|action 33% |
| multi_turn (4 cats) | 0% | +10 pp | +25 pp | StateAlign/StateForge |
| live_* | low | +2 pp | +6 pp | state freshness |
| **overall** | **23.96%** | **+4 to +8 pp** | **+10 to +15 pp** | sections |

If multi-turn rises from 0 to 25 pp, that alone is +8.3 pp overall under `overall = mean(non_live, live, multi_turn)`.

## Risk

- Asking questions can lower the official multi-turn score (the checker's user simulator does not answer proposals). Report both official and effect-aware scores.
- Over-strict provenance can block legitimate defaults or inferred values; allow a `default` source kind with an explicit trace entry.
- Ledger growth: bound entries per session and expire superseded ones.
