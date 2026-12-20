# Index - BFCL v3 breakthrough scan (2026-12-20)

Scope: arXiv 2025-12-20 to 2026-12-20, focused on function/tool calling,
multi-turn and stateful tool use, parallel/multi-call, live APIs, schema
adaptation, tool-use data synthesis (TOUCAN lineage), small-model RLVR with
multi-turn rollouts, tool-call planning and arguments, harness/environment
execution, evaluator behavior, MCP/tool agents, and BFCL-specific methods.
Method: 16 arXiv API queries produced 966 unique candidates; 34 papers were
downloaded and read (abstract plus targeted results/ablation sections; 8 read
more deeply). Local measurements were run on the official BFCL v3 data and
`bfcl_eval` 2025.6.11. Prior scan reused: `../tool-calling/INDEX.md`.

**How to read the estimates.** Rebar's harness uses the official BFCL v3
aggregation: `overall = mean(non_live, live, multi_turn)`; non-live and
multi-turn are unweighted means; live is count-weighted. Every "+X pp overall"
below is an estimate under that formula, not a measured model result. Measured
quantities are marked in each finding.

## Ranked by promise x confidence for Rebar

| Rank | Finding | Mechanism | Est. overall | Confidence | Effort | Evidence |
|---|---|---|---|---|---|---|
| 1 | [02 Multi-turn state replay](02-multi-turn-state-replay/README.md) | Feed tool observations + state ledger; holdout injection | +8 to +13 (MT 25-40) | High | M | local dependency measurement, StateForge, StateAlign, TwinCheck |
| 2 | [01 Point budget](01-point-budget/README.md) | Rank work by official weights; multi-turn is one third | 0 direct, high decision value | High | S | official aggregation code + counts |
| 3 | [06 Interface fidelity](06-interface-fidelity-repair/README.md) | Parse audit, canonical schema, validate/retry, candidate pruning | +2 to +10 | High | S-M | 0.00 -> 0.96 adapter effect; 0.580 -> 0.805 repair |
| 4 | [04 Parallel call completeness](04-parallel-call-completeness/README.md) | Required-call multiset plan; count check before emit | +2 to +5 | High | M | k>=2 always; count check first; 100% duplicate names |
| 5 | [03 Ask turns](03-ask-turns-earn-nothing/README.md) | Suppress unresolved calls; never optimize asking | +1 to +5 | High | S | 21.5% empty-gold turns; checker skips them |
| 6 | [05 Argument provenance](05-argument-provenance-state-diff/README.md) | Per-arg source labels, unresolved gate, state-diff verifier | +3 to +8 | High | M | ToolWeave, StateForge, StateAlign, TwinCheck |
| 7 | [09 Live APIs and MCP](09-live-apis-and-mcp-reality/README.md) | Lexical pruning, relevance gate, compact schemas | +2 to +6 | Medium-High | S-M | live_multiple 1.56 pp/+10; top-3 recall 96.8% |
| 8 | [07 Harness search and noise](07-harness-search-measurement-noise/README.md) | Paired evaluation, decision-preserving early stopping | +2 to +8 (shared with 06) | High | S | PRISM +14.2 BFCL; perturbation SD 11-58x |
| 9 | [10 Data synthesis](10-tool-use-data-synthesis/README.md) | Verified multi-turn dev data with state diffs | 0 now; enables 02/05 | Medium | M | TOUCAN/TOUMAII, ToolWeave, StateForge, Davinci |
| 10 | [08 Small-model ceiling and RLVR](08-small-model-ceiling-rlvr-transfer/README.md) | Rules before training; distillation if training ever | 0 direct, high decision value | High | S | 4B MT 27.25; notes/retrieval don't teach MT |

## Cross-paper patterns

1. **The score is three equal thirds, and one third is zero.** With multi-turn
   at 0 the ceiling is 66.7; reaching 80 needs roughly 70 multi-turn points at
   realistic section scores. Even a 4B SFT+RL model reaches 27.25, so 80% is a
   harness-class or model-class decision, not prompt tuning.
2. **Arguments are the bottleneck, not tool choice.** Rebar routes 97% but
   binds 19.5-23.2% of arguments. SAP, StateAlign, ToolWeave, StateForge and
   TwinCheck all converge on provenance and state.
3. **Parallel is an exact-count multiset.** Every item needs >=2 calls, the
   checker enforces count first, and in `parallel` all calls share one function
   name. A one-call policy scores zero by construction.
4. **The evaluator has holes.** Ask turns are unscored (irrelevance checker
   disabled), destructive confirmation is penalized, and the official ranking
   can move 13.5-23.5 points from one action-biased prompt line without a
   better ask/act decision.
5. **Interface fidelity can dominate capability.** Changing only the serving
   adapter moved BFCL simple 0.00 -> 0.96 and multi-turn base 0.00 -> 0.19 with
   fixed weights; template and parser must change together.
6. **Small BFCL deltas are noise.** Semantics-preserving prompt perturbations
   produce 11-58x the rerun SD. At n=400 the 95% half-width is 4.9 pp; 2 pp
   needs ~2400 items. Use paired tests or don't believe the delta.
7. **Small models do not learn multi-turn from notes or retrieval.** Only
   fine-tuning did, and its benchmark gains shrank sharply. RLVR needs a model
   that already succeeds sometimes; 3M does not.

## Blueprint (ordered)

1. Parse-fail audit on every category (S). Any non-zero rate blocks other work.
2. Point-budget dashboard in the harness output (S). Rank by overall pp.
3. Multi-turn observation replay plus state ledger (M). Largest single gain.
4. Unresolved-argument suppression on empty-gold-equivalent turns (S).
5. Parallel call-set planner with a completeness check (M).
6. Canonical schema + validate/retry + candidate pruning (M).
7. Paired evaluation ledger with McNemar and early stopping (S).
8. Verified multi-turn development set with state diffs (M) to measure 3-7.

## Residual questions

- How much multi-turn can rules actually recover once observations are
  replayed? The 54% item-dependence bound is a lower bound; the realized score
  needs a run.
- Can a 3M byte-level model consume observation text at all, or does replay
  only help the rules layer? This is a single measurable experiment (02/E4).
- Does the 400-case local subset represent the full official split? Unverified.
- Is the relevance gate learnable from structure (action verb + entity type) at
  the operating point that keeps should-call recall >=99%?
- Are Java/JS typed values rules-solvable, or do they need a type-aware model?
- If observations are replayed, does the official checker's state comparison
  reward exact replication or allow benign alternative paths? Prefix
  executability suggests alternatives exist.

