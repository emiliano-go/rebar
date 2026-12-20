# Index - tool calling / agentic tool use scan (2026-12-19)

Scope: arXiv 2025-09-01 to 2026-12-19, prioritizing 2026-09..2026-12 plus foundational late-2025 work. 1,671 candidates from 40 API queries, 78 metadata records pulled for the reading list, 54 papers read (abstract plus results/ablation sections), 13 cross-paper findings.

**How to read the expected effects.** Rebar's harness uses the official BFCL v3 aggregation (`tool_system/bfcl_official.py`): `overall = mean(non_live, live, multi_turn)`; non-live and multi-turn are unweighted means of their categories, live is count-weighted. Every "+X pp overall" below is an estimate under that formula, not a measured result. At n=400 a 2 pp effect is not detectable (see 08/experiments E1), so treat all small numbers as hypotheses.

## Ranked by promise x confidence for Rebar

| Rank | Finding | Mechanism | Est. overall | Confidence | Effort | Evidence |
|---|---|---|---|---|---|---|
| 1 | [03 Argument provenance and state ledger](03-argument-provenance-state-ledger/README.md) | per-arg source ledger + ask/retrieve/decline gate | +4 to +15 pp | High | M | local funnel (wrong_args 60%) + SAP/StateForge/StateAlign/CAREFUL |
| 2 | [01 Registry-bounded action space](01-registry-bounded-action-space/README.md) | deterministic shortlist before inference; plan-then-retrieve for multi-intent | +2 to +12 pp | High | M | AgentWeave, adaptive depth, Tool-Prune, Toollery, enterprise |
| 3 | [07 Multi-call completeness and step fusion](07-multicall-completeness-and-step-fusion/README.md) | required-call set, completeness check, observation-dependent fusion, loop guard | +4 to +14 pp | High | M | StateAlign, ODFuse, ParaRecover, SecondChance, GAP |
| 4 | [02 Schema surface engineering](02-schema-surface-engineering/README.md) | compile schema to compact text; align names to the model | +1 to +7 pp | Medium-High | S | PA-Tool, TSCG, Notation Matters |
| 5 | [11 Tool-effect knowledge](11-tool-effect-knowledge/README.md) | effect lines, footprint legality, near-miss negatives | +1.5 to +9 pp | Medium-High | M | 2610.35981, CAREFUL, 2612.15508 |
| 6 | [04 Withholding and irrelevance gates](04-withholding-irrelevance-gates/README.md) | applicability-based withholding; hard registry lookup | +1 to +6 pp | Medium-High | S-M | T-Lens, list-not-lookup, orthogonal scaling |
| 7 | [06 Process-level evaluation](06-process-level-evaluation/README.md) | prefix executability, effect-aware replay, stage decomposition | 0 direct; high decision value | High | M | Prefix Executability, CAREFUL, RGFC, IFEval-FC |
| 8 | [10 Small-model competence floor](10-small-model-competence-floor/README.md) | externalize structure into rules; distill before RL | 0 direct | High | S | 2612.28037, 2612.11854, Nanbeige OPD, sub-2B CPU |
| 9 | [05 Tool memory as a soft prior](05-tool-memory-soft-prior/README.md) | insight memory + probeable env facts, no next-tool prescription | +0.5 to +5 pp | Medium | M | tool-graph negative result, ToolGraph Q, env probing |
| 10 | [12 Inference-time reviewer](12-inference-time-reviewer/README.md) | deterministic verifier first, typed model reviewer only when ambiguous | +1 to +5 pp | Medium | M | Reinforced Agent, Typed Plans |
| 11 | [09 Verified data synthesis](09-verified-data-synthesis/README.md) | backward-from-outcome synthesis, grounding, refusal lint | 0 now; +2 to +6 if training | Medium | L | Firefly, Turnstile, ToolLoop, SAP, MidTool, PROVE |
| 12 | [08 Credit assignment for multi-turn RL](08-credit-assignment-multiturn-rl/README.md) | segment-locked advantage, critical states, multi-turn rollouts | 0 now; conditional | Medium | L | Coverage-not-targeting, Critical-State, SLCA-GRPO, null RLVR |
| 13 | [13 Structured decoding trade-offs](13-structured-decoding-tradeoffs/README.md) | grammar-forced drafts; never parallel-fill dependent slots | 0 accuracy; latency | Medium | M | SchemaFill, Grammar-as-a-Drafter, ToolSpec |

## Key insights across the corpus

1. **Argument binding is the bottleneck, not tool choice.** Rebar's local BFCL runs: route 97.0%, action 69.0%, args 19.5-23.2%, irrelevance 95.4%; wrong_args is ~60% of all failures. The literature agrees: SAP, StateAlign and CAREFUL all converge on provenance and state.
2. **The registry is a lookup, not a memory.** Putting tools in context fixes over-refusal but not fabrication (2612.15508); a validator that can fail is what changes behavior.
3. **Pre-inference routing is the cheapest capacity substitute for small models.** AgentWeave's 12.5% vs 0/48 is the cleanest controlled result in the scan, and adaptive depth matches 50-tool coverage with 7 tools.
4. **Prescriptive memory loses to soft memory.** Tool graph memory does not beat baselines at 2.72x calls; insight memory and environment probing do.
5. **The official BFCL checker is not the whole objective.** It ignores destructive calls and penalizes confirmation (CAREFUL); report both scores.
6. **Training is not where a 3M model should start.** The competence-floor and null-RLVR results argue for rules/organs first; OPD is the best-evidenced training lever if one is needed.
7. **Beware contamination by refusal data.** Refusal templates in public corpora cut BFCL non-live 88.0 -> 31.4; the abstention regression suite is mandatory before any fine-tune.

## Residual questions

- Which BFCL v3 categories does Rebar's local 400-case subset actually represent? The funnel is stable, but the subset's alignment with the full official split is unverified.
- Would an applicability direction exist in a 3.08M byte-level model's hidden states? T-Lens is untested at this scale.
- Can the required-call set be derived from Rebar's grammar without extra calls? This is the main implementation unknown for finding 07.
- Multi-turn is 0 today: is that a capability gap, a harness gap, or both? The prefix-executability protocol (06) would answer it.
