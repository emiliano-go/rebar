# Super-memory - index

Scan date 2026-12-20. Window 2025-12-01 to 2026-12-20 plus foundational work.
**591 papers recorded, 38 read in depth, 10 new cross-paper conclusions,
7 candidate methods, 4 CPU simulations. Second pass: 5 more cross-domain
candidates (08-12), 12 total. Third pass: 4 findings (13-16), 2 more candidates
and 1 rejection, 14 candidates total.** Full synthesis:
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

---

# Second pass - cross-domain synthesis (08-12)

Date 2026-12-20. Inputs: this scan's first-pass findings, `super-decode/` (7 findings
and its index), and the earlier `novel-memory-systems`, `novel-reasoning-systems`,
`novel-eval-systems`, `novel-storage-systems`, `memory-organs`, `breakthrough-lme`,
`qa-retrieval-composition` and `cross-domain` scans. `super-transformers/` is not
available in this checkout (the directory is absent), so transformer-side evidence
comes from the existing cross-domain and storage findings.

Ranked by expected value for Rebar and by how cheaply a test agent can falsify them.

| # | Finding | One-line claim | Combines | Targets | Promise | Confidence | Cheapest test |
|---|---|---|---|---|---|---|---|
| 08 | [Certified evidence admission](08-certified-evidence-admission.md) | One certificate over pool, admission, support and judge; the lowest failing level routes the next action | recall certificate + CAG + BFR + equivalence certification | all; precision/attribution | High | Medium-high | offline certificate on 120 saved rows |
| 09 | [Interval-indexed memory with taint](09-interval-indexed-memory-taint.md) | Three clocks become three interval dimensions in one stabbing index; revocation is taint, not deletion | TCEA + VSR + AFI + CPQI + supersession | temporal, KU, MS | High | Medium | interval treap over synthetic + saved rows |
| 10 | [Bandwidth-aware evidence scheduling](10-bandwidth-aware-evidence-scheduling.md) | Memory reads and decode rows share one bandwidth budget; schedule by bottleneck regime | row-packed sweeps + regime-gated speculation + prefix admission + memory retrieval | latency at fixed LME | Medium-high | Medium | extend the decode cost model with a memory trace |
| 11 | [Judge-aware memory evaluation](11-judge-aware-memory-evaluation.md) | Report memory as a certified triple (intrinsic state, certified answer, contamination-bounded clean score) | C7 + equivalence tiers + judge-error regions + partial identification | measurement; answer gate | High (measurement) | Medium-high | triple on 120 judge-labeled rows |
| 12 | [Obligation-closure memory controller](12-obligation-closure-memory-controller.md) | Answering is ledger closure under a check budget; allocate checks by certified marginal gain, return the open frontier | PCR + obligation allocation + recall certificate + ledger closure + AAP | MS, temporal, preference, KU | High | Medium | 50 hand-written obligations |

## Second-pass conclusions

1. **S1 Certificates compose, and the binding level is measurable.** Pool, admission,
   support and judge are levels of one certificate, not four heuristics. The lowest
   failing level tells you whether to expand, gate, repair or abstain (08).
2. **S2 Three clocks are three interval dimensions.** Event, ingest and consumer time
   plus taint can live in one stabbing index; a version is never deleted, only
   adjudicated and tainted (09).
3. **S3 Memory and decode share a bandwidth budget.** Retrieval depth, KV reservation,
   evidence prefetch and speculation are one scheduling problem; row packing and
   speculation are substitutes, not multipliers (10).
4. **S4 Memory quality is a certified triple, not a score.** Intrinsic state, certified
   answer and contamination-bounded clean score; the signed gaps attribute the
   failure to reader, retrieval or memory (11).
5. **S5 Answering is ledger closure under a budget.** Obligations carry certificates;
   allocate checks by marginal certified gain; accept only on a sound AND/OR closure;
   return the frontier otherwise (12).
6. **S6 The first-pass candidates stack.** ASC shapes records -> IIMT indexes them ->
   CEA certifies them -> OCMC controls the checks -> JAME measures the result; BAES is
   the serving-side scheduler. The composition is a proof-carrying memory pipeline,
   and it is more than the sum because each layer's failure mode is the next layer's
   input.

## Cross-domain contradictions

| Contradiction | Side A | Side B | Resolution |
|---|---|---|---|
| Certify before ranking vs recall over precision | 08: do not rank an uncertifiable pool | Memanto 2604.22085: +20.4 from k=10->40 | Certificate chooses expand vs accept; it does not fix a precision policy |
| Taint vs usefulness | 09: revoke a lineage when a source is poisoned | the lineage may contain correct facts | Re-derive from an untainted source or qualify; never silently drop |
| More evidence vs fewer rows | memory: more views raise recall | super-decode: block16 is slower, speculation flips sign | Price evidence rows by marginal answer value per byte; stop at the compute ridge |
| Judge is informative vs judge is noisy | 11: a tier beats EM | judge variance can exceed system deltas | Report a tier plus an error region; "Undetermined" is a valid verdict |
| Sound closure vs vacuous bound | 12: accept only a sound AND/OR closure | novel-reasoning 01: union bound negative in 16/100 with 6 obligations | Return `unknown`, not `fail`; stop when the bound cannot improve |
| Intrinsic vs extrinsic memory | 11: state accuracy is the real object | 2610.05343: source-aware judging changes the number | Report both and the signed gap; do not average |

## Test-agent assignments

Priority order is cheapest-first and measurement-before-build.

| Priority | Candidate | Test | Data | Metric | Pass condition | Agent capability |
|---|---|---|---|---|---|---|
| 1 | 11 JAME | Certified triple | 120 independent-judge rows | per-type `I`, `E`, `C`, gap signs, certified ranking | Stable gap signs; at least one ranking flip; 15% contamination certifies no 3-4 point gain | Python, saved rows, no model |
| 2 | 08 CEA | Certificate levels | 120 judge rows + session metadata | accepted precision, coverage, per-level binding | Accepted precision +10 pts at coverage >= 25% | Python, saved rows, no model |
| 3 | 12 OCMC | Obligation closure | 50 multi-condition saved questions | closure rate vs EM, greedy vs uniform at budget 4 | Closure positive implies EM >= 80%; greedy >= uniform | Python, saved rows, no model |
| 4 | 09 IIMT | Interval index | synthetic versions + 120 saved rows | recall@budget, outdated rate, stab latency | +5 recall or -50% outdated on multi-version subset; tie on single-version | Rust or Python, no model |
| 5 | 10 BAES | Memory-aware decode model | existing multi-session trace + decode cost model | modeled latency at fixed score, regime classification | >= 5% in multi-session, no single-session regression | Rust decode model, no model server |

## Second-pass residual

- No new arXiv records were harvested in this pass; `papers-read.md` gets a
  cross-reference section listing the sibling findings used, not new paper rows.
- `super-transformers/` is absent, so the transformer-memory cross is limited to
  existing `cross-domain` and `novel-storage-systems` findings.
- The five new candidates are syntheses with test plans, not executed prototypes.
  Their confidence is lower than the first-pass candidates that have simulations.
- The stack in S6 is a hypothesis about composition; each pairwise link needs its own
  test, and the whole stack may cost more than the sum of its parts in tokens.

---

# Third pass - from selection to pool manufacturing (13-16)

Date 2026-12-20. Inputs: all test results under `research/testing/` (super-memory,
super-decode, super-transformers), the `super-decode` and `super-transformers`
findings, this scan's first two passes, and the earlier `novel-*` scans.

## The measured turn

On the saved 500 LongMemEval rows, answer selection is essentially perfect once
gold is in the pool: `EM | pool = 1.000` for multi-session and
`judge | pool = 1.000` for every answerable type. Multi-session has
`EM = judge = pool recall = .0977` exactly. The earlier null cluster (CAG, TCEA,
VSR, PCR, AAP, OCM, CEA, IIMT, OCMC, ASC, BAES) is coherent: they all act after
the pool. The bottleneck is pool manufacturing, not answer formation. Details:
[13-pool-is-the-bottleneck.md](13-pool-is-the-bottleneck.md).

| # | Finding | One-line claim | Status | Promise | Confidence |
|---|---|---|---|---|---|
| 13 | [Pool is the bottleneck](13-pool-is-the-bottleneck.md) | Selection given pool is .82-1.00 EM; pool recall is the whole MS gap | measured | - | High |
| 14 | [Answer-space completion + band verification](14-answer-space-completion-band-verification.md) | Complete the pool from the answer schema, verify candidates as batched decode rows; `ceil(M/8)` sweeps instead of `M` | likelihood verifier failed; pairwise next | High | Medium |
| 15 | [Band-fused memory scoring](15-band-fused-memory-scoring.md) | Retrieval rides the weight sweep as one extra row; the index costs no extra weight traffic | cost model positive, accuracy unproven | Medium | Low-medium |
| 16 | [Dormant capacity bank](16-rejected-dormant-capacity-bank.md) | The redundant pool is not memory-addressable without training | rejected by probe | - | High (negative) |

## Third-pass conclusions

1. **T1 Pool, not selection.** `EM|pool` is 1.000 on multi-session and
   `judge|pool` is 1.000 on every answerable type. Stop building selectors.
2. **T2 Enumeration solves supply but not selection.** A count space 0..N
   guarantees gold is a candidate, but the shipped arm's first-byte likelihood
   ranked the gold digit first in 0/27 rows (MRR .221 with evidence vs .255
   without, chance ~.27). The missing organ is a verifier, not more candidates.
3. **T3 Verification is 8x cheaper than generation in weight traffic.** With
   row packing, 16 candidates are 2 band sweeps; 16 token-major steps are 16.
   Compute is not the constraint on enumeration.
4. **T4 Dormant capacity is not free memory.** Memory-style prompts leave pool
   routing entropy essentially unchanged (L7 .880 vs .785 ordinary; all other
   layers within .05). Using the pool as memory needs training.
5. **T5 Preference is not an EM target.** Gold is a rubric statement, the system
   emits advice: EM is structurally 0 while judge is .70. Optimize the judge or
   change the answer form, not EM.

## Third-pass contradictions

| Contradiction | Side A | Side B | Resolution |
|---|---|---|---|
| Answer formation/reader is the bottleneck | brief framing, AAP/JAME/OCMC focus | 13: pool recall is the gap; selection given pool is perfect | The reader is fine on the rows it can see; it cannot select what is absent |
| More candidates help | pool oracle +3 points, enumeration covers gold | verify probe: top-1 0, MRR below chance | More candidates need a verifier; otherwise dilution |
| Free capacity in the pool | 790k redundant params, dormant slow path | 16: routing unchanged on memory prompts | Capacity is not addressable without training |
| Decode is the bottleneck | row packing 4.49x, BAES 28% modeled | memory accuracy is pool-bound | Different regimes: decode for latency, pool for LME accuracy |

## Cycle log and next larger test

| Cycle | Mechanism | Quick test | Result |
|---|---|---|---|
| 1 | World-table solver over raw evidence | `world_table_probe.py` | Negative: .155 gold-in-set vs .140 one-session control |
| 2 | Enumerate counts, verify by LM likelihood | `verify_probe.py` | Negative: top-1 0/27, MRR .221 vs .255 no-evidence |
| 3 | Operator-conditioned ASC portfolio | ASC `mechanism_by_type` | Synthetic positive (.464 vs .340 flat at budget 128) but real LME questions null |
| 4 | Dormant pool as memory bank | `dormant_probe.py` | Negative: routing entropy unchanged |
| 5 | Band-batched verification | cost arithmetic | Positive on compute (8x at 16 candidates), pending a verifier |

**Next larger test (one candidate):** train/evaluate a *pairwise* verifier for
count candidates on synthetic count tasks generated from event logs, then inject
enumerated candidates into the saved multi-session pool. This is the only path
that attacks the measured pool gap with a compute argument. If pairwise top-1 is
at chance, the enumeration branch is closed and the next loop should target
event extraction or the reader's semantic capacity instead.

## Third-pass residual

- The pool-conditional table is one saved run; `contains_gold` is lexical.
- The verify probe used one prompt template, first-byte scoring and 27 rows.
- The band-fused cost claim is arithmetic plus the super-decode rowblock measurement,
  not a new benchmark.
- The dormant probe used five prompts per condition.
- No Rebar model was trained or served; no product code was edited.
