# Super-memory - index

Scan date 2026-12-20. Window 2025-12-01 to 2026-12-20 plus foundational work.
**591 papers recorded, 38 read in depth, 10 new cross-paper conclusions,
7 candidate methods, 4 CPU simulations.** Full synthesis:
[README.md](README.md). Paper table: [papers-read.md](papers-read.md).
Simulation tables: [simulations.md](simulations.md).

Ranked by expected value for Rebar (promise x confidence at 3.08M parameters),
not by paper prestige.

| # | Candidate | One-line claim | Targets | Promise | Confidence |
|---|---|---|---|---|---|
| 1 | [ASC](README.md#32-asc---aspectshape-preserving-consolidation) | Consolidation may compress structure but must not rewrite aspect, order or provenance; summary nodes compute counts/intervals/change points, values stay in leaves | temporal, multi-session | High | High |
| 2 | [CAG](README.md#34-cag---commit-time-admissibility-gate-with-coverage-ledger) | Admissibility is query- and consumer-conditioned; gate at commit and report the coverage you paid | KU, temporal, MS, preference | High | Medium-high |
| 3 | [TCEA](README.md#31-tcea---three-clock-evidence-algebra) | Event, ingest and consumer time are different clocks; every operator declares which one it reads, and aspect is a first-class field | temporal, MS, KU | High | Medium-high |
| 4 | [PCR](README.md#33-pcr---plan-compiled-retrieval-over-a-governed-index) | Compile the question into a validated plan over the memory schema; execute deterministically; return an insufficiency certificate | MS, temporal, preference, KU | High | Medium |
| 5 | [AAP](README.md#35-aap---answer-act-policy-with-qualified-answers) | Answer, update, qualify or abstain by precondition; irreducible conflict gets a structured qualified answer, not a forced value | preference, MS, KU, abstention | Medium-high | Medium |
| 6 | [VSR](README.md#37-vsr---version-scoped-retrieval-for-historical-queries) | For "what was true before X", retrieve from a version-scoped snapshot and audit leakage from later versions | temporal, KU | Medium | Medium |
| 7 | [OCM](README.md#36-ocm---outcome-credited-memory-with-counterfactual-gating) | Credit memories by leave-one-out contribution to correct answers, confidence-gated, instead of access count or similarity | utilization, multi-hop | Medium | Low-medium |

## New conclusions at a glance

1. **C1 Five-gate admission.** Relevance, sufficiency, admissibility, authority and currency fail independently; order the hard gates before ranking and sufficiency after assembly.
2. **C2 Three clocks.** Aggregation reads event time, supersession reads ingest time, admission/commit reads consumer time; aspect is lost even when timestamps survive.
3. **C3 Shape before values.** Consolidation destroys intervals, aspect and order before it gets a value wrong.
4. **C4 Answer formation is a governed act.** Answer/update/qualify/abstain has preconditions; some conflicts have no truth to recover.
5. **C5 Structure is scale-conditional.** Explicit state substitutes for reader capacity at small scale; at large scale retrieval dominates.
6. **C6 Pool units are typed.** Session recall is not operator recall: event, interval, transition, aggregate, preference and absence units are different candidates.
7. **C7 Intrinsic and extrinsic memory diverge.** A correct answer does not prove correct memory, and correct memory does not produce a correct answer.
8. **C8 Authority is scoped and uncertain.** Domain-scoped, uncertainty-penalized, decaying authority trades coverage for precision; report both.
9. **C9 Retrieval is a plan.** Validate a plan against the index and return a typed insufficiency instead of a low similarity score.
10. **C10 Conflict needs a commitment policy.** Score calibration, faithfulness and commitment appropriateness, not just exact match.

## Artifacts

- Findings: [README.md](README.md), [papers-read.md](papers-read.md), [simulations.md](simulations.md), `scan.json`, `simulation-results.json`.
- Prototypes: `research/prototypes/super-memory/` (`scan_arxiv.py`, `fetch_deep.py`, `sim_memory.py`, per-paper full-text digests in `deep/`).
- Proof obligations: `research/proofs/super-memory/README.md` (no Lean toolchain available; nothing was compiled).

## Residual

- No Rebar model was run; all LME effects are predictions with falsifiers, not measurements.
- Targeted arXiv queries for temporal/preference/conflict/benchmarks were rate-limited after six broad queries; the 591-record set is broad but not exhaustive.
- 38 deep reads are focused digests, not every appendix.
- Simulations are toy generative models with assumed noise and utility; they test orderings and crossovers, not effect sizes.
- The judge dependence is real: C4 and C10 can change sign between exact match and a rubric judge.
