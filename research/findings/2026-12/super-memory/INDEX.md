# Super-memory - index

Scan date 2026-12-20. Window 2025-12-01 to 2026-12-20 plus foundational work.
**591 papers recorded, 38 read in depth, 10 new cross-paper conclusions,
7 candidate methods, 4 CPU simulations. Second pass: 5 more cross-domain
candidates (08-12), 12 total. Third pass: 4 findings (13-16), 2 more candidates
and 1 rejection, 14 candidates total. Cycle 4/5: 3 more candidates (17-19),
18 total with 20; 20 was voided by its shortcut control, so 17 stand.** Full synthesis:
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

---

# Cycle 4 - after the S6 stack, ASC-BV, block-diffuse and the new gap findings

Date 2026-12-20. New results read: `research/testing/super-memory/{s6,asc-bv}`,
`super-transformers/blockdiffuse`, `super-decode/{pool-elision,int8-shards,multirow-serving}`,
the four `super-gap-*` findings, `super-transformers/pass2` 09-13 and
`super-decode` 15-17.

## What the new tests closed

| Result | Measurement | Consequence |
|---|---|---|
| ASC-BV | verifier proxy top-1 .25 on real MS rows (chance .077); injection MS EM .1053 vs .1128; oracle ceiling +.188 on 56 rows | Enumeration is closed with the verifier available here. The prize is real but needs a learned verifier. |
| S6 stack | stack_4: 3.4% coverage, 52.9% judge precision; no stack beats the best single component; IIMT AUROC .634 at 73.8% coverage; CEA-full precise but definitional | Do not stack certificates. One policy, not four gates. |
| BlockDiffuse | B=16,R=2 is 2.4x AR in bytes/s, but committed accuracy 3.2% vs 6.3% AR; grammar valid 0/20 without repair | Speed premise is real; untrained refinement loses more quality than it buys. |
| Pool elision | pool is 38-42% of the Rust decode step; removing it ~2x; equal-mean 2-expert map KL .0155, top-1 .957; h64 student KL .115 | Pool compute can be recovered cheaply, but not without a quality budget. |
| int8 shards | weights shrink 4x and fit L2, but ns/weight is flat across shard sizes; no throughput gain without an integer-dot kernel | Memory claim holds, speed claim does not. |
| Multirow serving | multi-row 2-2.9x cheaper than row-at-a-time; real serving path 353 rows/s at 64 sessions; f16 is .76x at 64 rows | Rows are real, but f16 and the serialized serving path do not compose. |
| Super-gap LME | CAP/TSR pool .514 exact but r@25 .098; AAC zero independent gain; AWA absence/preference witnesses; counterfactual stability, surface typing, object binding and dedupe all fail | Operand binding is the wall; more supply without typed selection is negative. |

## New candidates

| # | Finding | One-line claim | Combines | Promise | Confidence | Next test |
|---|---|---|---|---|---|---|
| 17 | [Pointer-program decoder](17-pointer-program-decoder.md) | Emit `{operator, pointer*}` over evidence, execute deterministically, certify the value; binding is a learned pointer, not lexical extraction | SpanDecode pointer head + CAP program + TSR certificate + executor | Very high | Medium | Train the 32k pointer head on synthetic operand tasks; >=.70 top-1 justifies the engine work |
| 18 | [Outcome-credited versioned prefix memory](18-outcome-credited-versioned-prefix-memory.md) | Allocate prefix/KV memory by preserved answer value under a version key, not by hit rate | three-clock restore + outcome eviction + prefix admission + multirow serving | Medium-high | Medium | Replay the serving trace with LRU/LFU/outcome policies at 6 MiB |

## Cycle-4 conclusions

1. **U1 Operand binding is the wall.** Lexical binding to raw documents matches
   gold exactly on 9.8% (sentences) and 19.5% (sessions) of multi-session count
   rows; binding to imprint entries matches 2.4% with MAE 17. The only measured
   binding circuit is the pointer head (94% top-1 for copy). More views do not
   help; a learned pointer does.
2. **U2 Certificate conjunction cancels.** S6's four-level stack has the highest
   precision and the lowest coverage, and no stack beats its best single
   component. Compose one policy with one clock scope, not four gates.
3. **U3 Enumeration is verifier-bound.** The answer space is cheap to complete
   (8x weight-traffic amortization), but the available verifier tops out at .25
   on real MS rows. The oracle ceiling (+.188 MS EM on 56 rows) is the size of
   the prize if a verifier exists.
4. **U4 Decode wins are real but do not compose.** Multirow 2-2.9x, pool elision
   ~2x and f16 3x each hold alone, but f16 is .76x at 64 rows and the serving
   path is serialized. Spend one budget once.
5. **U5 The remaining massive-gain path is a learned binder plus an exact
   executor.** Not more memory views, not more certificates, not more context.

## Cycle-4 test assignments

| Priority | Candidate | Test | Pass condition | Agent capability |
|---|---|---|---|---|
| 1 | 17 PPD | Train the 32k pointer head on synthetic operand-selection tasks, evaluate held-out operand top-1 | >= .70 top-1; then executor EM >= .8 with oracle operator | Load shipped arm, train a tiny head, CPU |
| 2 | 18 OCVPM | Replay the serving trace with LRU/LFU/outcome policies at 6 MiB | >= 50% hit, 0 stale restores, >= .9 value preserved, MS +2 at fixed p95 | Rust prefix bench + Python queue sim |

## Cycle-4 residual

- The pointer head's 94% is for literal copy spans; semantic operand spans are the untested transfer.
- The ASC-BV verifier was a static-embedding proxy; a real 3M verifier remains untested (and the branch is closed only for the available proxy).
- Pool-elision and multirow numbers are from different worktrees and do not share a host-load correction.
- OCVPM's value estimate uses the small judge sample and may overfit.

## Late cycle-4 results (2026-12-21)

New reports read after the cycle-4 section was written:

| Result | Measurement | Consequence |
|---|---|---|
| Idle-time prefix speculation (`super-decode/20`) | simulated TTFT p50 7.1 -> 1.2 ms at prediction accuracy .9, p99 17.6 -> 11.6 ms, throughput unchanged (175.9 tok/s) | New candidate 19 combines it with version validity and outcome credit |
| BFCL call fusion | overall 29.07% -> 29.28% (+0.21 pp); simple +2.25 pp (McNemar p=.0039); 16 gained, 0 lost | Real but small; argument extraction, not call count, is the residual |
| BFCL multi-turn | 26/800 = 3.25%; gold prefix through k turns gives 33.5% (k=1), 59.0% (k=2), 77.0% (k=3); per-turn certificate +19.8% turn exact but 0 episodes | Joint-prefix state, not per-turn exactness, is the unit |
| StructuredDepth | rejected: +140% held-out PPL, 0.92x prefill; 11-layer structured arm PPL 2.383 vs 1.571 dense after 200 steps | Close the structured-depth line |
| BlockDiffuse | 2.4x bytes/s at B=16,R=2 but committed accuracy 3.2% vs 6.3% AR; grammar 0/20 valid without repair | Speed premise real, quality premise not |

| # | Finding | One-line claim | Combines | Promise | Confidence | Next test |
|---|---|---|---|---|---|---|
| 19 | [Idle-time versioned speculation](19-idle-time-versioned-speculation.md) | Prefill the predicted next prefix in idle time, but scope it by version and retain it by answer value | idle speculation + three-clock restore + outcome eviction + prefix admission | Medium-high (serving) | Medium | Replay the trace with LRU/LFU/outcome at 6 MiB |
| 20 | [Set-pointer cardinality](20-set-pointer-cardinality.md) | VOID: the head's F1 is unchanged when entity words are permuted (.8753 vs .8601), so it is not binding identity | SpanDecode pointer + CAP program + count answer space | - | Rejected by control | Do not retest without decorrelated training |

**Late conclusion.** The decode/serving side keeps producing real wins (multirow 2-2.9x, pool elision ~2x, idle speculation 3-6x TTFT in simulation), but they are substitutes inside one bandwidth/KV budget and none has yet been shown to raise LME accuracy. The accuracy side keeps producing the same wall: operand binding. Candidate 17 is still the only LME path that justifies a larger test.

---

# Cycle 6 - pointer probes: one closed branch, one surviving mechanism

Date 2026-12-21. Question: can a 32k pointer head over frozen hidden states bind
operands well enough to justify engine work?

## Measured (commands, exits, numbers)

| Probe | Command | Exit | Result |
|---|---|---|---|
| Single pointer (PPD) | `.venv/bin/python pointer_head_probe.py` | 0 | held-out top-1 **.6625** vs .70 bar; first-mention .20; chance .168; 32k params; 640/160 train/test; 187.8 s |
| Set pointer (cardinality) | `.venv/bin/python set_pointer_probe.py` | 0 | set F1 **.8978**, count exact **.75**, precision .9295, recall .8683; 32k params; 640/160; 111.6 s |
| Certain-answer memory | `python3 certain_answer_probe.py` | 0 | gold in certain **.106**, possible **.110**, possible-not-certain .004, baseline EM .224; 500 rows; 1.5 s |

## Verdicts

- **PPD single-pointer: closed.** .6625 < .70. It is a mechanism win (3.9x
  chance, 3.3x first-mention) but fails the pre-registered bar. Do not add
  epochs; the objective is the problem.
- **Set-pointer cardinality: survives.** The pre-registered bar was set F1 >= .75
  and count exact >= .50; measured .8978 and .75. This is the new candidate 20
  ([20-set-pointer-cardinality.md](20-set-pointer-cardinality.md)). The set
  objective, not the head, is what changed: selecting all positives with a
  threshold beats forcing one winner.
- **Certain-answer memory: closed.** Consistency-based certain answers cannot
  recover gold that the memory never stored: .106 certain vs .224 baseline EM.
  The bottleneck is presence, not conflict resolution.

## Methodology adjustment (per owner request)

1. **Measured bottleneck first.** Multi-session `EM = judge = pool recall`;
   manufacture reaches .514 with oracle evidence; selection of that pool is
   .098. Existing methods fail because they act after the pool or add untyped
   views.
2. **Cross-domain read.** super-decode (row packing, prefix/serving), 
   super-transformers (span decode pointer, measured capacity), super-gap
   (CAP/TSR/AWA), novel-{reasoning,eval,storage} (certificates, equivalence,
   interval indexes).
3. **Pre-register before testing.** Each probe above states its bar and kill
   criterion in its finding before the run; results are reported against it,
   not reframed after.
4. **Cheap probes first.** Three probes, each <= 3 minutes of compute except the
   pointer encoding (about 2 minutes at one thread); no engine work until a bar
   clears.
5. **Every cycle yields a finding or a closed dead end.** This cycle: one
   surviving mechanism (20), one narrow miss closed (PPD single), one dead end
   closed (CAM).

## Next larger test (only one)

Set-pointer on real multi-session count rows with oracle evidence sessions.
Shortcut control first: shuffle entity words across sentences; if set F1 stays
above .80, the head is not binding entities and the result is void. Kill
criterion: set F1 < .60 or count exact < .40. If it clears, inject selected-set
counts into the saved pool and measure EM.

## Residual

- The set-pointer result is one synthetic template family, one layer, one query
  position, threshold tuned on train, 160 test rows (95% interval on count
  exact roughly .68-.81).
- The certain-answer probe selects entries lexically and uses preferred repairs
  (max-weight independent sets); it is exact for components <= 14 nodes and
  greedy beyond.
- Thread contention was measured at 48x (8 threads 18.8 s vs 1 thread .39 s per
  forward); all probes run at one thread.

---

# Cycle 7 - shortcut control voids set-pointer; CAP/TSR lands

Date 2026-12-21.

## Measured

| Probe | Command | Exit | Result |
|---|---|---|---|
| Set-pointer shortcut control | `N=500 CONTROL=1 .venv/bin/python set_pointer_probe.py` | 0 | unpermuted F1 .8601 / count .72; entity words permuted F1 **.8753** / count **.76** -> VOID by the pre-registered rule (F1 stays > .80) |

The head is trained on unpermuted examples and scored on permuted test inputs
with the same positions, sentence shapes and mention counts. Its score does not
depend on which entity word sits where, so it is not binding entity identity.
The real-row test and pool injection are cancelled. Finding 20 is withdrawn.

## CAP/TSR landed (from the focused agent)

- TSR certificate-only selector: r@25 .268 (heldout .310) vs rule prior .100;
  r@10 .190 vs .070; r@1 .066 vs .032.
- All features: worse r@25 .216.
- Judge labels: no reliable gain; calibration top-decile top-1 precision 0
  (prediction P4 rejected).
- CAP: +7 cases, pool .514 -> .528, judge .634 -> .644.
- Certificate shuffle barely moves r@10: the gain comes from marginals, not
  alignment.

## Reading

The surviving LME lever is the TSR shortlist, not the pointer head. A pairwise
shortlist reranker is the next test (dispatched by the parent). Do not retrain
the set head without decorrelated training (balanced mention counts,
permutation augmentation, held-out entity pairs); otherwise the same shortcut
returns.

## Open

- Pairwise shortlist reranker on the TSR top-25: does top-1 precision rise above
  the certificate-only selector?
- Set-pointer with decorrelated training: only if a fresh mechanism question
  needs it; not now.
- Serving candidates 18/19 remain untested end-to-end.

## Residual

- The control run used N=500 (400 train / 100 test), one layer, one query
  position, threshold tuned on train; the unpermuted F1 differs from the N=800
  run (.8601 vs .8978) by sampling.
- The permutation moves words but keeps the "the <word>" pattern and sentence
  lengths, so a head could still use word-frequency or repetition cues; that is
  exactly why the result is void rather than negative.

---

# Cycle 8 - decorrelated binding protocol: branch killed

Date 2026-12-21.

## Measured

| Probe | Command | Exit | Result |
|---|---|---|---|
| Decorrelated set-pointer (synonym arm) | `.venv/bin/python set_pointer_decorrelated.py` | 0 | original test F1 .3151 / count .10; permuted test F1 **.3217** / count .1167; select-all baseline .40; kill line .45 -> **KILLED** |

Protocol fixes all three leaks at once: every entity appears exactly twice
(density is uninformative), every training example is also seen entity-permuted
(position cannot be learned), and six entity pairs are held out for test (the
synonym table cannot be memorized). Pre-registered: survive if permuted F1 >=
.60, kill if < .45. Measured .3217, below both the kill line and the select-all
baseline.

## Reading

The earlier set-pointer numbers (.8978, .8601) were pair memorization plus
position/density, not semantic operand binding. The pointer-cardinality branch
is closed as a *semantic binding* mechanism. It is not closed for a lexical
binder (question and memory share the word) or for a model that already knows
the synonym relation; both are different mechanisms.

## Reranker monitor

Parent job `ac7b7cb7` (pairwise shortlist reranker) is running in
`/data/agent-work/wt-test-lme-reranker`. At 03:33 the only artifact was
`research/testing/lme/tsr-reranker/rerank.py`; no result file yet. Its output is
not used in this cycle.

## Next

- If the reranker lands, use its top-1 precision on the TSR shortlist as the new
  LME selection number and compare with the certificate-only selector
  (r@25 .268, r@10 .190, r@1 .066).
- Otherwise, run the lexical held-out arm of the decorrelated protocol: same
  protocol, question and memory share the word. That separates "the head cannot
  bind" from "the 3M arm does not know the synonym".

## Residual

- N=300, 60 test rows; the F1 interval is wide (roughly .20-.44), but .45 is
  outside it.
- One layer, one query position, one head family.
- Held-out synonym pairs may simply be unknown to a 3M byte model, so this is a
  statement about the arm's semantic knowledge as much as about the head.

---

# Cycle 9 - fresh ingestion + delta-maintained answer views (code and Lean)

Date 2026-12-21.

## Fresh ingestion and citation follow

- 43 new arXiv records from targeted queries on binding, associative memory, reranking and copy/pointer (`fresh-ingest.json`); 10 abstracts read closely (A* in `papers-read.md`).
- 47 references followed from three recent seeds (2612.16362, 2610.40454, 2612.20492) via Semantic Scholar (`citation-follow.json`); 7 are recent (after 2026-06-21) and read at abstract level, 40 are older cited background.
- Most relevant recent reads: 2612.16362 Revision-Ready Memory (recall 98% but revision 91% -> 57%; labeled operands 58% -> 98%); 2601.00821 verbatim chunks beat extracted artifacts by 15.9 LoCoMo / 22.0 LME-S; 2605.30233 LMs aggregate at the last token rather than tracking state; 2606.30531 / 2607.18316 entity binding failures and drift; 2611.02912 dependency-aware state revision; 2610.05732 cascading memory invalidation; 2611.40585 derivation-certificate memory.

## New candidate

[22 DMAV](22-delta-maintained-answer-views.md): materialize aggregate answer views (count, sum, distinct, min/max, latest) over the event ledger and update them by deltas at write time, versioned by ingest time, with a certificate per delta. This is incremental view maintenance applied to memory: the answer is maintained, not re-read.

## Measured validation

| Check | Command | Exit | Result |
|---|---|---|---|
| DMAV code probe | `python3 deltaview_probe.py` | 0 | 20,000 ops, 0 view/batch mismatches, 200 versioned queries, 0 mismatches, 60,000 maintained updates vs 25,639,688 batch visits = 427.33x, 2.0 s |
| DMAV Lean proof | `~/.elan/bin/lean DeltaView.lean` | 0 | Lean 4.37.1, core only, `count_cons_self`, `sum_delete`, `count_delete` + 3 `native_decide` ledger checks |
| Lexical held-out arm | `LEXICAL=1 set_pointer_decorrelated.py` | timeout | >11 min at 93% CPU with no first batch under decoder contention; no number. Branch remains open. |

## Reading

- DMAV is the first cycle-9 mechanism with both an executable correctness check and a machine-checked proof of its maintenance identities. It turns a revision into a delta and keeps the aggregate exact, which is the multi-session failure mode.
- The wall is unchanged: a delta is only as good as the ledger event it comes from. ASC's real-question null is the warning.
- The lexical arm did not measure; a timeout is not evidence for either side.

## Next

1. DMAV LME transfer: reconstruct the event ledger for 120 saved multi-session count rows, maintain count views, compare with the flat reader. Kill if not better than flat.
2. Retry the lexical arm when decoder contention is low (RB_THREADS=1, one thread), or drop it if the branch is not worth another run.
3. Reranker ac7b7cb7 landed: under leave-one-type-out it does **not** beat the ranker that built its shortlist (primary cell base/EM/certificate K=25: generator r@1 .044 / r@10 .176 / r@25 .264 vs pairwise r@1 .034-.048 / r@10 .134-.168; r@10 falls in every variant). The case-level heldout split is positive (cross_raw_pair .108 / .226 vs generator .044 / .176), but the shuffled-label control matches the K=5 gains (.078 vs .078), and top-decile top-1 precision is .04 at base rate .64 - no calibration at the top. Verdict: no reliable reranker gain under the stricter protocol; do not ship.

## Residual

- DMAV probe is synthetic (random insert/update/delete), not LongMemEval; the versioned queries replay from 1,000-op snapshots.
- Lean proves the maintenance identities, not the full view registry or the versioned query.
- Fresh ingestion is metadata/abstract level except the 10 A* abstracts; citation follow is reference-metadata level.

---

# Cycle 10 - DMAV LME transfer killed; recent ingestion + Lean replay invariant

Date 2026-12-21.

## Measured

| Check | Command | Exit | Result |
|---|---|---|---|
| DMAV LME transfer | `python3 deltaview_lme.py` | 0 | 133 multi-session rows, 45 numeric-addressable: flat EM .1778 vs DMAV exact **0.000**, within-1 0.000, within-5 .622, MAE **38.22**, `delta_ok_all` true. Flat correct / DMAV wrong = 8; DMAV correct / flat wrong = **0**. Pre-registered kill (must beat flat) -> **KILLED**. |
| Lean delta replay | `~/.elan/bin/lean DeltaView.lean` | 0 | Lean 4.37.1 core: `erase_cons_self`, `sum_insert_delete`, `count_insert_delete`, `applyOps_append` (snapshot + suffix replay = whole log), 2 `native_decide` examples |
| Recent ingestion | `python3 fresh_scan2.py` | 0 | 48 new records, all submitted 2026-06-21..2026-12-21; 6 abstracts read closely |
| Citation follow | `python3 follow_refs2.py` | 0 | 49 references from DUNE (2612.03740) and ingest-time compilation (2609.29661); 1 recent |

## Reading

- The maintenance is exact (`delta_ok_all` true, 0 mismatches in cycle 9), but the *ledger reconstruction* overcounts massively (MAE 38.2; within-5 only .622). DMAV never beats the flat reader on any addressable row. This is the same wall as ASC: the view is only as good as the events written.
- Novelty correction from fresh ingestion: **DUNE (2612.03740)** already applies materialized-view/incremental-maintenance ideas to derived agent memories, and **PLACEMEM (2607.04089)** already treats memory as versioned capsules with cascading invalidation. DMAV's distinct part is narrower: ingest-time-versioned views with per-delta certificates, plus this measured LME kill. It is not "IVM for memory" as a new idea.
- The Lean invariant `applyOps_append` is the useful survivor: a versioned view at t2 equals the view at t1 plus the suffix deltas. It is a correctness property independent of the LME result.
- The lexical held-out arm is **closed honestly**: two runs exceeded the 3-min budget under decoder contention (>11 min, no first batch). No number. The semantic-binding branch is already closed, so the lexical attribution would not change a decision.

## Reranker final

No LOTO gain over the generator (primary K=25: generator r@1 .044 / r@10 .176 / r@25 .264 vs pairwise r@1 .034-.048 / r@10 .134-.168; r@10 falls). K=5 gain .078 matches the shuffled control .078. Heldout .108/.226 only when the test type is represented; shuffled .034/.132. Calibration top-decile precision .04 at base .64. Preference no reliable gain. Label-free r@1 .060 but r@10 .172 vs .176. **Do not ship.**

## Next

No open candidate from this cycle justifies a larger test. The remaining LME path is a genuine binder (17 PPD), which needs a decorrelated training protocol that already failed at held-out synonyms (21), or a new mechanism from the next recent-ingestion batch. Do not retest DMAV on LME without a better event ledger.

## Residual

- DMAV LME ledger reconstruction is lexical (content-word overlap); a semantic extractor could change the overcount but is exactly the unsolved wall.
- Lean proves the replay invariant and the maintenance identities, not the whole view registry.
- Recent ingestion is abstract-level; citation follow is reference-metadata level.

---

# Cycle 11 - relational binding probe: inconclusive, not promoted

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan3.py`, exit 0: 16 new records, all submitted 2026-06-21..2026-12-21, from recent-only queries on executable aggregation/answer programs/event ledgers and certified views (`fresh-ingest3.json`).
- `python3 follow_refs3.py`, exit 0: 30 references followed from TallyMem (2610.19474) and PLACEMEM (2607.04089); 0 are recent, all cited background (`citation-follow3.json`).

## Probe: relational operand binding

The decorrelated probe was changed so the query binds by a *relational key* (day number) rather than a synonym: memory sentences are `On day N, I <attr> the <word>.` and the question is `How many items did I <attr> before day d?`. Every entity still appears twice (density uninformative), every training example is seen entity-permuted (position unlearnable), and entity pairs are held out. The target set is all mentions in sentences with day < d, so no synonym knowledge is required.

Pre-registered: survive if permuted-test set F1 >= .60; kill if < .45.

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`, decoder threads pinned):

```
RELATIONAL=1 /home/eclipse/Documents/GitHub/rebar/.venv/bin/python set_pointer_decorrelated.py
# exit 0, 121.6 s, one torch thread, 240 train / 60 test, 32k params
```

| View | Precision | Recall | Set F1 | Count exact |
|---|---|---|---|---|
| original | .5294 | .4008 | .4562 | .1667 |
| entity-permuted | .5561 | .4078 | **.4706** | **.2167** |
| select-all baseline | - | - | .40 | - |
| random expected | - | - | ~.20 | - |

**Verdict: INCONCLUSIVE.** .4706 is above the kill line .45 and below the survive line .60. It is only .07 above select-all and the training loss rose after epoch 10 (overfitting 240 examples with 32k params). Do not promote. Do not retest the pointer family without a new training signal or a larger balanced corpus.

## Code/Lean

- Code: the probe above; `py_compile` exit 0.
- Lean: no new theorem is applicable to this probe beyond the already-proved maintenance identities; `~/.elan/bin/lean DeltaView.lean` still exits 0 (Lean 4.37.1, core only). No Lean GUI was used.

## Reading

The pointer-cardinality family now has: semantic held-out binding KILLED (.3217 < .45), relational binding INCONCLUSIVE (.4706), single-pointer below bar (.6625). No variant justifies engine work. The remaining LME path is not a pointer tweak; it needs a different mechanism or a much stronger training signal.

## Residual

- 60 test rows; the F1 interval is wide.
- One layer, one query position, one head family; a different capacity or layer could change the result.
- The relational key (day) is explicit in the text; real questions often require inferring the key.
- Fresh ingestion is abstract-level; citation follow is reference-metadata level.

---

# Cycle 12 - bracketed aggregation: inconclusive, not promoted

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan4.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (set-valued answers, answer sets, aggregation uncertainty, certified views) in `fresh-ingest4.json`.
- `python3 follow_refs4.py`, exit 0: 18 references from SemReuse (2610.16035); 0 recent, all cited background (`citation-follow4.json`).

## Probe: bracketed aggregation

Instead of one event specification, compute the aggregate under three (overlap >=2 all turns, >=3 all turns, >=2 user turns) and return `[count(intersection), count(union)]`. Answer only if the bracket is narrow.

Pre-registered before the run: survive if coverage >= .60 and median width <= 5; kill if coverage < .40 or median width > 10.

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`):

```
python3 bracket_probe.py     # exit 0
```

| Quantity | Value |
|---|---|
| addressable rows (numeric gold) | 45 |
| bracket coverage of gold | **.4889** |
| median bracket width | **7** |
| narrow rows (width <= 5) | 19 |
| coverage on narrow rows | .2632 |
| mean lower / upper end | 1.13 / 12.31 |
| mean gold | 38.22 |
| flat reader EM on the same rows | .1778 |
| survive / kill | **false / false -> INCONCLUSIVE** |

The bracket is both wide (median 7) and wrong half the time; when it is narrow it covers gold only .26 of the time. The mean gold is pulled up by large-count outliers, but the median-width and coverage criteria do not depend on that.

## Code/Lean

- Code: `bracket_probe.py`, exit 0; `py_compile` exit 0.
- Lean: `~/.elan/bin/lean Bracket.lean`, Lean 4.37.1 core, exit 0. Proves `mem_inter`, `inter_length_le`, `inter_length_le_union`, `lower_monotone`, `upper_monotone`, `inBracket_sound`, plus `native_decide` examples `inBracket 1 12 7 = true` and `inBracket 1 12 38 = false`. No Lean GUI.

## Reading

The set-valued bracket is a genuinely different mechanism from a maintained view, but it does not clear its bar: the extraction specifications disagree by a median of 7 events and their intersection is too small to cover gold. It is not killed (coverage .49 > .40, width 7 <= 10), but it is not promotable. Combined with the pointer family (semantic killed, relational inconclusive), no answer-formation mechanism in cycles 9-12 has cleared its pre-registered bar.

## Residual

- 45 addressable rows; bracket endpoints are counts of lexical-overlap events.
- The three specifications are highly correlated (same underlying sentences), so the bracket understates true specification uncertainty.
- The pre-registered criteria were not tuned; the result is reported as-is.
- Fresh ingestion is abstract-level and citation follow is reference-metadata level.

---

# Cycle 13 - pattern-induced extraction: KILLED

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan5.py`, exit 0: 24 new records, all submitted 2026-06-21..2026-12-21 (open information extraction, event extraction, schema induction, evidence-grounded QA) in `fresh-ingest5.json`.
- `python3 follow_refs5.py`, exit 0: 10 references from evidence-grounded process-record QA (2612.10029); 0 recent, all cited background (`citation-follow5.json`).

## Probe: verb-object pattern induction

Instead of sentence overlap, induce verb-object event frames from the evidence and count only frames whose verb (and optionally object) matches the question. Pre-registered on numeric-addressable multi-session rows: survive if exact >= flat EM + .10 and MAE < 5; kill if exact <= flat.

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`):

```
python3 pattern_probe.py     # exit 0
```

| Variant | Exact | Within 5 | MAE |
|---|---|---|---|
| flat reader | .1778 | - | - |
| verb match | .0222 | .5333 | 37.29 |
| verb + object | .0222 | .6444 | 37.16 |
| verb + object + recurring pattern | .0222 | .6444 | 37.33 |

All three variants are **KILLED** (exact <= flat). Pattern induction does not fix the overcount; it still counts dozens of frames per question against a gold mean far below.

## Code/Lean

- Code: `pattern_probe.py`, exit 0; `py_compile` exit 0.
- Lean: `~/.elan/bin/lean Pattern.lean`, Lean 4.37.1 core, exit 0 (linter warnings only, no errors). Proves `count_and_le` (conjoining a condition can only shrink a count) and `count_le_or` (disjoining can only grow it), plus `native_decide` examples. No Lean GUI.

## Reading

Three different extraction substrates now fail on the same rows: content-word overlap (MAE 38.2), imprint entries (exact .024), and induced verb-object frames (MAE 37.2). The failure is not the matching rule; it is that the memory does not contain a clean, question-addressable event set. That is the wall, and no view/ranker/bracket/pattern mechanism in cycles 9-13 has moved it.

## Residual

- 45 addressable rows; the verb lexicon and object window are hand-chosen.
- Frames are extracted from surface text, not parsed; a syntactic parser could differ.
- Fresh ingestion is abstract-level and citation follow is reference-metadata level.

---

# Cycle 14 - state-transition substrate: KILLED

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan5.py`, exit 0: 24 new records, all submitted 2026-06-21..2026-12-21 (open IE, event extraction, schema induction, evidence-grounded QA) in `fresh-ingest5.json`.
- `python3 follow_refs5.py`, exit 0: 10 references from 2612.10029; 0 recent, all cited background (`citation-follow5.json`).

## Probe: state-transition ledger

Substrate change: store add/remove transitions of the user's world ("bought X" adds, "returned X" removes) and answer "how many X" from the maintained set size, not from mentions. Pre-registered on 45 numeric-addressable multi-session rows: survive if exact >= flat EM + .10 and MAE < 5; kill if exact <= flat.

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`):

```
python3 state_probe.py     # exit 0
```

| Variant | Exact | Within 5 | MAE |
|---|---|---|---|
| flat reader | .1778 | - | - |
| net total items | .0222 | .2667 | 39.40 |
| net question-relevant items | .0222 | .6222 | 37.84 |
| add-only total | .0222 | .2667 | 39.49 |

All variants are **KILLED** (exact <= flat). The transition ledger overcounts even more than the mention ledger; add/remove rules fire on advice and hypotheticals in user turns.

## Code/Lean

- Code: `state_probe.py`, exit 0; `py_compile` exit 0.
- Lean: `~/.elan/bin/lean DeltaView.lean`, Lean 4.37.1 core, exit 0. Adds `length_applyOp_le` and `length_applyOps_le` (state size <= initial + operations), plus a `native_decide` transition example. No Lean GUI.

## Reading

Four extraction substrates now fail on the same 45 rows: content overlap (MAE 38.2), imprint entries (exact .024), verb-object patterns (MAE 37.2), and state transitions (MAE 37.8). The memory does not contain a clean, question-addressable event set, and changing the matching rule or the event semantics does not fix it. This is a substrate wall, not a ranker problem.

## Residual

- 45 addressable rows; the add/remove lexicons are hand-chosen and fire on hypotheticals.
- User turns only; assistant turns were excluded by authority assumption.
- Fresh ingestion is abstract-level and citation follow is reference-metadata level.

---

# Cycle 15 - serving-budget composition (pivot to measured decode wins)

Date 2026-12-21. No extraction-rule retest.

## Fresh recent ingestion

- `python3 fresh_scan6.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (CPU inference, KV cache, continuous batching, certified views) in `fresh-ingest6.json`.
- `python3 follow_refs6.py`, exit 0: 33 references from KVCC (2612.16243); 3 recent, the rest cited background (`citation-follow6.json`).

## Modeled: serving-budget composition

Inputs are measured elsewhere: 22.9 ms per 128-row step, row packing 4.5x on the band prototype (2.9x in the bottleneck model after the compute floor), pool 38-42% of Rust decode with ~2x removal, KV small at serving batch. The model is `step = max(weight/4.5, compute_after_pool_elision, kv) + fixed`; it is a bottleneck model, not a simulator.

PRE-REGISTERED before the run: survive if pool elision after row packing gives >= 1.2x over row packing alone in the base scenario; kill if < 1.1x or if KV becomes the binding term.

Command: `python3 serving_budget.py`, exit 0.

| Scenario | Compute after elision | Step ms | Speedup vs 22.9 | Over row packing | Binding |
|---|---|---|---|---|---|
| row packing only | 7.0 | 7.90 | 2.90x | 1.00x | compute |
| conservative | 5.0 | 5.90 | 3.88x | 1.34x | compute |
| base | 4.0 | 5.79 | 3.96x | 1.36x | weight |
| optimistic | 3.0 | 5.79 | 3.96x | 1.36x | weight |

Survive true, kill false. The modeled reading: pool elision and row packing are not substitutes (compute vs bandwidth), so they compose for ~1.35x over packing alone; after elision the weight stream is binding again in the base/optimistic scenario, so the next lever is more row packing or lower precision, not more pool elision. KV does not bind in this range.

## Code/Lean

- Code: `serving_budget.py`, exit 0; `py_compile` exit 0.
- Lean: `~/.elan/bin/lean Amdahl.lean`, Lean 4.37.1 core, exit 0 (one unused-variable warning). Proves `amdahl_ceiling`: with a positive unoptimized floor, `total / (unopt + opt/s) <= total / unopt`, plus `native_decide` arithmetic examples. No Lean GUI.

## Reading

This is a MODELED serving result, not a new benchmark. It says the measured decode wins are complementary in the expected direction and that the budget moves back to weight traffic after pool elision. It does not raise LME accuracy. Across cycles 9-15, no memory/answer mechanism has cleared its pre-registered bar; the only measured massive wins remain decode/serving.

## Residual

- The model uses inputs from different configurations (rowblock prototype, Rust pool share, serving KV), so the 1.35x is a composition estimate, not a measurement.
- The bottleneck form `max(...)` assumes perfect overlap; a real step may sum phases.
- Pool elision costs quality (equal-mean KL .0155, top-1 .957), not modeled here.
- Fresh ingestion is abstract-level and citation follow is reference-metadata level.

---

# Cycle 16 - same-configuration measurement: cheap pool elision does not compose

Date 2026-12-21. The cycle-15 composition was modeled; this cycle re-measures the two levers in one harness.

## Fresh recent ingestion

- `python3 fresh_scan7.py`, exit 0: 36 new records, all submitted 2026-06-21..2026-12-21 (MoE elision/offloading, weight streaming/bandwidth-bound inference, certified views) in `fresh-ingest7.json`.
- `python3 follow_refs7.py`, exit 0: 33 references from Prune, Don't Merge (2611.12240); 10 recent, the rest cited background (`citation-follow7.json`).

## Measured: pool row packing vs pool elision, one configuration

Command (repo root, one torch thread, CPU only):

```
TMPDIR=/data/agent-work/tmp .venv/bin/python \
  research/testing/super-decode/pool-elision/pool_elision_bench.py \
  --sections quality,speed --threads 1 \
  --out /data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/pool-elision-remeasure.json
# exit 0
```

| Variant | KL | top-1 | e2e ms/tile | e2e speedup |
|---|---|---|---|---|
| full pool | - | - | 37.74 | 1.00x |
| row-packed exact | **0** | **1.0000** | 35.97 | 1.05x |
| equal mean routed 2 | **.015462** | **.9569** | **32.51** | **1.16x** |
| distilled student h64 | .126441 | .8719 | 15.65 | 2.41x |
| pool off | .191001 | .8200 | 13.93 | 2.71x |

Composition of exact packing + cheap elision: 35.97 / 32.51 = **1.106x**. Pre-registered survive was >= 1.2x, kill < 1.1x. It is just above the kill line, so the strict verdict is **not survived / not promotable**; the cycle-15 modeled 1.35x is refuted.

## What is still untested, and the exact blocker

Band-level row packing (the 4.5x rowblock kernel) combined with pool elision in one binary is not measured. Blocker: the rowblock prototype is in `research/prototypes/super-decode/rust-dispatch` while the pool flags (`RB_POOL_GROUP`, `RB_MOE_BATCH`, `RB_SKIP`) live in the decoder build, and the equal-mean map exists only in the torch harness. Minimal code test: add `mean_routed2` to the rowblock prototype (or band packing to the torch harness), then rerun both arms in one process.

## Code/Lean

- Code: `pool_elision_bench.py` re-run, exit 0; `py_compile` on the new scan scripts exit 0.
- Lean: `~/.elan/bin/lean Amdahl.lean`, Lean 4.37.1 core, exit 0 (one unused-variable warning). Adds `substitute_composition`: two speedups on the same component are bounded by `T / max s1 s2`, with the product `T / (s1*s2)` as the optimistic bound. No Lean GUI.

## Reading

Measured cheap elision buys 1.16x end to end, not 2x, and does not stack with exact packing. The 2.71x pool-off result is real but at KL .191 / top-1 .820, where quality is already gone. Spend the serving budget on band-level row packing and prefix admission, not pool elision. The LME-accuracy loop remains at its substrate wall (cycles 9-14); this cycle changes only the serving ranking.

## Residual

- Shared host; ratios within-run, absolute ms move.
- Torch 64-byte-tile e2e loop, not the full serving path.
- One cheap map; other maps have worse KL and no better speed.
- Band packing x pool elision remains untested with the stated blocker.

---

# Cycle 17 - compute-saving elision composes, weight-saving does not

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan8.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (grouped GEMM, expert parallelism, batched GEMM, certified views) in `fresh-ingest8.json`.
- `python3 follow_refs8.py`, exit 0: 13 references from GraniKV (2608.15584); 0 recent (`citation-follow8.json`).

## Measured: one configuration, four pool variants

Commands (repo venv, one torch thread, CPU only; harness copied and extended with a grouped equal-mean variant):

```
TMPDIR=/data/agent-work/tmp .venv/bin/python pool_elision_grouped.py --sections quality,speed --threads 1 --out .../pool-elision-grouped    # exit 0
TMPDIR=/data/agent-work/tmp .venv/bin/python pool_elision_grouped.py --sections speed --threads 1 --out .../pool-elision-grouped2          # exit 0
```

| Variant | KL | top-1 | e2e ms | Speedup vs full | Over packing |
|---|---|---|---|---|---|
| full pool | - | - | 51.31 | 1.00x | - |
| row-packed exact | **0** | **1.0000** | 42.48 | 1.21x | 1.000x |
| row-packed equal mean routed 2 | .015462 | .9569 | 40.25 | 1.27x | **1.055x** (not survived) |
| top-1 routed expert | .016142 | .9482 | **31.40** | **1.63x** | **1.353x** (survived) |
| distilled student h64 | .126441 | .8719 | 20.22 | 2.54x | 2.10x |
| pool off | .191001 | .8200 | 15.51 | 3.31x | 2.74x |

Pre-registered: survive if >= 1.2x over packing, kill if < 1.1x. Equal-mean is **not survived**; top-1 is **survived**, but its KL .0161 misses the .001 gate by 15x.

## Reading

The elision's *kind* decides composition. Equal-mean saves weight traffic that row packing already amortized (1.055x). Top-1 saves expert compute, a different resource, and composes (1.353x). Top-1 also has essentially the same KL as equal-mean, so it dominates equal-mean on speed/quality. This corrects the cycle-16 framing: "cheap elision does not compose" is true for weight-saving maps, false for compute-saving ones.

## Code/Lean

- Code: `pool_elision_grouped.py` (extended harness), two runs exit 0; `py_compile` on fresh scan scripts exit 0.
- Lean: `~/.elan/bin/lean Amdahl.lean`, Lean 4.37.1 core, exit 0 (one unused-variable warning). `substitute_composition` bounds same-component speedups by `T / max s1 s2`; row packing and top-1 act on different components, so its hypothesis does not apply. No Lean GUI.

## Next larger test

Quality-gated top-1: measure the task battery (or saved-row replay) at KL .0161. If the score drop is acceptable, promote; if the .001 gate is mandatory, close the branch.

## Residual

- Shared host; absolute ms move up to 2x, ratios within-run.
- Torch 64-byte-tile e2e loop, not full serving.
- One arm and one top-1 map; a better 1-expert approximation is the obvious follow-up.
- Equal-mean over packing was 1.106x in the first grouped run and 1.055x in the second; both below 1.2x, the difference is host noise.

---

# Cycle 18 - larger quality test: top-1 elision passes the practical gate, fails the .001 gate

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan9.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (expert routing/specialization, adaptive-compute MoE, certified views) in `fresh-ingest9.json`.
- `python3 follow_refs9.py`, exit 0: 40 references from NuXS (2612.27681); 2 recent (`citation-follow9.json`).

## Measured: extended held-out quality

Command: `pool_elision_grouped.py --sections quality --threads 1 --out .../pool-elision-quality-large`, exit 0. 19 held-out texts (original 11 + 8 repo files capped at 500 bytes), never fitted on.

| Variant | KL | top-1 |
|---|---|---|
| row-packed exact | **0** | **1.0000** |
| top-1 routed expert | **.016885** | **.9437** |
| row-packed equal mean routed 2 | .019377 | .9495 |
| distilled student h64 | .149507 | .8613 |
| pool off | .207041 | .8132 |

Pre-registered practical gate: KL <= .02 and top-1 >= .93 -> top-1 **passes**.
Mandatory repo gate: KL <= .001 -> **fails by 16.9x -> CLOSED, no promotion**.

Neither variant dominates: top-1 has lower KL, equal-mean has higher top-1.

## Code/Lean

- Code: extended harness run, exit 0; `py_compile` on the new scan scripts exit 0.
- Lean: `~/.elan/bin/lean QualityGate.lean`, Lean 4.37.1 core, exit 0. Proves dominance reflexivity and transitivity, and that neither measured variant dominates the other. `Amdahl.lean` also exit 0. No Lean GUI.

## Reading

The larger set confirms the top-1 trade is stable (KL .0169 vs .0161, top-1 .9437 vs .9482), so it is not small-sample noise. But the repo's mandatory .001 quality gate is not negotiable, and top-1 misses it by 16.9x. The branch is closed for promotion; the measured 1.353x-over-packing speed result stands as a documented trade, not a shippable default.

## Residual

- Extended texts are 8 repo files plus the original 11; still a small set.
- Shared host; absolute e2e ms not used here.
- One arm, one top-1 map; a better 1-expert approximation remains possible but is a new mechanism.

---

# Cycle 19 - expert-residual correction: quality gate fails, 1-expert family closed

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan10.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (residual learning/correction/adapters, certified views) in `fresh-ingest10.json`.
- `python3 follow_refs10.py`, exit 0: 26 references from residual-aware sparsification (2612.12340); 0 recent (`citation-follow10.json`).

## Measured: top-1 plus a linear residual

Mechanism: `expert_top1(x) + W_corr x`, with `W_corr` ridge-fitted on TRAIN activations to the full-pool residual. Pre-registered: quality KL <= .005 and pool time <= 1.1x top-1; promote only if both pass.

Command: `pool_elision_grouped.py --sections quality,speed --threads 1 --out .../pool-elision-erc`, exit 0 (19 held-out texts).

| Variant | KL | top-1 | pool ms |
|---|---|---|---|
| full pool | - | - | 100.032 |
| row-packed exact | **0** | **1.0000** | 93.455 |
| top-1 routed expert | .016885 | .9437 | 53.366 |
| top-1 + linear residual | **.021814** | **.9442** | 53.334 |
| equal mean routed 2 | .019377 | .9495 | 94.317 |
| student h64 | .149507 | .8613 | 3.575 |

Quality gate **FAILS** (.0218 > .005); speed gate passes trivially (1.00x). No promotion.

## Reading

The residual is not linearly recoverable: the correction is worse in KL and only +.0005 in top-1, i.e. it overfits TRAIN. A nonlinear correction is the student, which is far worse (KL .1495). The 1-expert frontier is closed at KL .0169, 16.9x above the mandatory .001 gate. No open candidate remains in this family.

## Lean

`~/.elan/bin/lean QualityGate.lean`, Lean 4.37.1 core, exit 0. Records that the residual variant dominates neither top-1 nor vice versa (higher KL .0218, higher top-1 .9442). No Lean GUI.

## Residual

- One ridge fit, one arm, one residual feature; a KL-fitted or router-conditioned residual is a new mechanism.
- Shared host; quality is deterministic, speed is not used for the verdict.

---

# Cycle 20 - router-conditioned residual: dominated, residual cluster closed

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan11.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (conditional computation, MoE gating, expert routing, certified views) in `fresh-ingest11.json`.
- `python3 follow_refs11.py`, exit 0: 30 references from mixed-precision MoE (2610.20353); 2 recent (`citation-follow11.json`).

## Measured: pair-conditioned residual

Mechanism: top-1 expert plus a separate ridge residual map for each routed expert pair. Pre-registered: KL <= .005 and pool <= 1.1x top-1.

Command: `pool_elision_grouped.py --sections quality,speed --threads 1 --out .../pool-elision-router-erc`, exit 0.

| Variant | KL | top-1 | pool ms |
|---|---|---|---|
| full pool | - | - | 102.889 |
| top-1 routed expert | .016885 | .9437 | 49.248 |
| top-1 + global residual | .021814 | .9442 | 50.314 |
| top-1 + pair-conditioned residual | **.027990** | **.9365** | **64.211** |

Both gates fail: quality .0280 > .005; speed 64.211 > 54.17 (1.1x top-1). Plain top-1 dominates it on both axes.

## Reading

The residual between the full pool and top-1 is not recoverable by any cheap linear correction we tried - global, pair-conditioned, or student - and the pair-conditioned version also costs more than it saves. The residual cluster is **closed**. No mechanism in it approaches the mandatory .001 gate; the best remains top-1 at .0169 (16.9x above).

## Lean

`~/.elan/bin/lean QualityGate.lean`, Lean 4.37.1 core, exit 0. Adds `Dominates 16885 9437 27990 9365` (top-1 dominates the pair-conditioned residual). No Lean GUI.

## Residual

- Pair maps are fitted only for pairs with >= 48 rows; rare pairs get no correction.
- One ridge strength, one arm, 19 held-out texts.
- Shared host; quality deterministic, speed not used alone.

---

# Cycle 21 - versioned idle-time speculation: first candidate since 17 to clear its gates

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan12.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (prefix caching, speculative prefill, idle-time serving, certified views) in `fresh-ingest12.json`.
- `python3 follow_refs12.py`, exit 0: 22 references from prefix-cached agent serving (2611.13412); 12 recent (`citation-follow12.json`).

## Simulated: idle-time speculation with a version gate

Extends the idle-prefill simulation: predicted prefixes carry a version; `spec` (unversioned) reuses on content match and can restore stale versions; `spec_versioned` discards on version mismatch. Pre-registered: survive if p50 TTFT at acc=.9, vmatch=.95 is >= 2x lower than nospec with 0 stale restores; kill if < 1.3x or any stale restore.

Command: `python3 idle_versioned_sim.py`, exit 0 (CPU, stdlib; 60 s horizon per cell).

| Policy | acc | vmatch | TTFT p50 ms | vs nospec | stale restores |
|---|---|---|---|---|---|
| nospec | - | - | 7.2 | 1.00x | 0 |
| spec (unversioned) | .9 | .95 | 1.3 | 5.54x | **57** |
| spec_versioned | .9 | .95 | **1.4** | **5.14x** | **0** |
| spec_versioned | .6 | .95 | 3.0 | 2.40x | 0 |
| spec_versioned | .9 | .8 | 1.7 | 4.24x | 0 |

Survive **true**, kill **false**. Versioning costs ~7% of the p50 TTFT gain (5.14x vs 5.54x) and removes every stale restore.

## Reading

This is the first candidate since finding 17 to clear a pre-registered bar. It is *simulated*, not hardware-measured: the TTFT numbers are a queue simulation on the super-decode cost curve. The mechanism is sound (a version gate cannot reuse stale pages), and the real three-clock restore test already measured 0 stale restores and 50% hit rate at 6 MiB. What remains is the idle-time speculation half on real hardware.

## Lean

`~/.elan/bin/lean VersionGate.lean`, Lean 4.37.1 core, exit 0. Proves: versioned reuse requires content AND version; stale pages are never reused by the versioned policy (`versioned_never_reuses_stale`); unversioned can reuse stale (`unversioned_can_reuse_stale`); versioned is exactly the conjunction (`versioned_eq_and`) and is never more permissive than unversioned (`versioned_implies_content`). No Lean GUI.

## Next larger test

Real prefix bench with idle-time speculation and version tags: reuse the measured three-clock restore harness, add a predicted-next-prefix prefill during idle gaps, and measure TTFT p50/p99, hit rate, stale/tainted restores. Kill if p50 improvement < 1.3x or stale > 0.

## Residual

- Simulation: Poisson sessions, one speculative prefix at a time, no page-cap eviction; outcome-credited retention is still modeled/open, not tested.
- The predictor accuracy and version-match probability are parameters, not measured on real traces.
- Shared host; the simulation is deterministic per seed.

---

# Cycle 22 - real idle-speculation test: blocked; real version-gate components measured

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan13.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (prefix/KV cache eviction and reuse, certified views) in `fresh-ingest13.json`.
- `follow_refs13.py`, exit 0: 37 references from prefix eviction (2609.28870); 3 recent (`citation-follow13.json`).

## Measured (existing real harness, not re-run this cycle)

`research/testing/super-decode/three-clock-kv`, clockbench on the shipped Rust decoder, 72 measured requests, 6 MiB (median of 3 runs):

| config | hit rate | inadmissible | stale | parity fail | TTFT mean | p50 | p99 |
|---|---|---|---|---|---|---|---|
| untagged-lru | 36.1% | 0 | **4** | **4** | 6.97 | 9.53 | 12.71 |
| tagged-lru | 33.3% | 2 | 0 | 0 | 7.06 | 9.59 | 11.67 |
| tagged-consumer | **50.0%** | 4 | **0** | **0** | **5.48** | **1.44** | 11.41 |

At 8 and 10 MiB the untagged cache has 48 stale restores with 48 parity failures; every tagged config has 0 stale and 0 parity failures. This is the real half of the mechanism: the version gate eliminates stale restores and consumer eviction doubles the hit rate under pressure.

## Blocked: real idle-time speculation

Exact blocker: `clockbench` replays a tight loop over `timeline()` with **no arrival gaps**; there is no idle time to spend and no per-request arrival timestamp. The scoped prefix cache and clockbench live only in `/data/agent-work/wt-test-superdecode-clocks` (a test worktree), so adding idle prefill there means editing another worktree's harness.

Minimal code test (not run):
1. Add `--idle-spec` and `--gap-ms` to `clockbench`.
2. Before request `i`, if the gap is idle, use the *oracle* next request's prefix: `dec.reset(); dec.prefill(&next_prompt); cache.put_scoped(..., next_scope)`.
3. Advance a virtual clock by the prefill time inside the gap (it is idle), then process request `i` normally; `get_scoped` should hit.
4. Measure TTFT p50/p99, hit rate, stale/tainted restores over the 72 measured requests, baseline vs `--idle-spec`.
5. Pre-registered: survive if p50 improves >= 1.3x with 0 stale; kill if < 1.3x or stale > 0.

An oracle predictor is an upper bound; a real predictor can only reduce the gain.

## Modeled (cycle 21 simulation)

Versioned idle speculation: nospec p50 7.2 ms; unversioned 1.3 ms (5.54x) with 57 stale; versioned 1.4 ms (5.14x) with 0 stale; at acc .6, 2.40x. This is a queue simulation on the measured cost curve, not the real harness.

## Open

- The real idle-speculation run with the patch above.
- Predictor accuracy and version-match rate on real agent traces.
- Outcome-credited retention (still modeled, not tested).

## Residual

- The real version-gate numbers are from one checkpoint and one host.
- The synthetic timeline is 80 requests (72 measured); p99 is always a prefill, so p99 cannot separate policies at this granularity.
- Fresh ingestion is abstract-level; citation follow is reference-metadata level.

---

# Cycle 23 - real idle-time speculation: p50 survives, p99 does not

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan14.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (prefill scheduling, admission, idle serving, certified views) in `fresh-ingest14.json`.
- `follow_refs14.py`, exit 0: 46 references from speculative cache-miss serving (2611.18459); 4 recent (`citation-follow14.json`).

## Measured: oracle idle prefetch on the real clockbench

Test-code worktree `/data/agent-work/wt-super-memory/clocks-idle` at clock commit `a00b7dd9`; `clockbench` extended with `--idle-spec` and `--gap-ms`. Before each request, the oracle prefills that request's own prompt into the scoped cache during the preceding gap.

Commands/exits: worktree add 0; `cargo build --release --bin clockbench` 0 (1m05s); three clockbench runs 0.

Tagged-consumer, 6 MiB, 72 measured requests:

| Run | Hit rate | Stale | Parity fail | p50 | p99 | Overflow |
|---|---|---|---|---|---|---|
| baseline | 50.0% | 0 | 0 | 3.56 | 413.16 | - |
| idle, gap 20 ms | 91.7% | 0 | 0 | **1.77** (2.01x) | 236.55 (1.75x) | **79/79** |
| idle, gap 1000 ms | **94.4%** | **0** | **0** | **2.04** (1.75x) | 476.45 (0.87x) | **0** |

Pre-registered gate: survive if p50 >= 1.3x and stale = 0; kill otherwise. **p50 survives (1.75x, 0 stale)**. p99 is **not** demonstrated (0.87x). The gap-20 p99 gain is invalid because every speculative prefill (~400 ms average) overflowed the 20 ms gap; at a 1000 ms gap, overflow is 0.

## Reading

The mechanism works on real hardware for the median: oracle idle prefetch converts most misses into hits with byte-parity restores. It does not fix the tail, because p99 is a prefill on the remaining misses; admission control, not speculation, is the tail lever. The practical constraint is the gap: idle speculation is free only when the agent is idle for hundreds of milliseconds, which tool calls and thinking pauses can provide but a tight loop cannot. The oracle predictor is an upper bound.

## Lean

`~/.elan/bin/lean Speculation.lean`, Lean 4.37.1 core, exit 0. Proves a hit never costs more TTFT than a miss (`hit_le_miss`), zero overflow when the gap covers the prefill (`no_overflow`), and positive overflow otherwise (`overflow_positive`). No Lean GUI.

## Next

- Measure a real predictor's hit rate and version-match rate on agent traces.
- Tail: admission/eviction, not speculation.
- Outcome-credited retention remains modeled.

## Residual

- One checkpoint, shared host; baseline p50 3.56 vs the earlier saved 1.44 is host variance, so only within-run ratios are used.
- The 1 s gap is artificial; the workload is not real.
- Oracle prefetch uses the exact next scope, so stale = 0 by construction: this measures the harness and the ceiling, not a predictor.

---

# Cycle 24 - real predictors: Markov keeps p50, last/freq are harmful, tail regresses

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan15.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (admission control, cache eviction, working set, certified views) in `fresh-ingest15.json`.
- `follow_refs15.py`, exit 0: 24 references from KV-cache eviction divergence (2609.16617); 2 recent (`citation-follow15.json`).

## Measured: deployable predictors on the real clockbench

Test-code worktree `clocks-idle`, `clockbench --idle-spec --gap-ms 1000 --predictor {oracle,last,freq,markov}`, 6 MiB, tagged-consumer, 72 measured requests; build and all four runs exit 0.

| Predictor | Hit rate | Pred. match | Stale | p50 | p99 |
|---|---|---|---|---|---|
| baseline | 50.0% | - | 0 | 3.56 | 413.16 |
| oracle | 94.4% | 79/79 | 0 | **2.55** (1.40x) | 419.65 |
| markov | 72.2% | 48/71 (.676) | 0 | **2.62** (1.36x) | 587.66 (0.70x) |
| last | 27.8% | 0/79 | 0 | 332.10 | 494.62 |
| freq | 8.3% | 11/79 | 0 | 364.20 | 591.08 |

Pre-registered: survive if p50 >=1.3x and prediction match >=.5; kill if p50 <1.1x or match <.3. **Markov survives the p50 gate** (1.36x, .676) but its p99 regresses (0.70x). **last and freq are killed**: their p50 is far worse than baseline because wrong prefetches evict useful pages.

## Reading

Predictor accuracy is the whole game. A Markov predictor retains most of the oracle median; naive predictors are worse than no speculation. No predictor improves p99: the tail is a prefill on remaining misses, so the tail lever is admission/eviction (confidence-gated prefetch, page cap, eviction protection), not speculation. The version gate holds: 0 stale, 0 parity failures in every run.

## Lean

`~/.elan/bin/lean Speculation.lean`, Lean 4.37.1 core, exit 0. Adds `benefit_antisym` (correct and wrong predictions of the same prefill cancel) and `net_value_unit`: with m matches out of n unit-prefill predictions the net is `2m - n`, positive only when `m > n/2`. No Lean GUI.

## Next

- Confidence-gated prefetch with a page cap to protect the tail.
- Real predictor on real agent traces (this timeline is synthetic).
- Outcome-credited retention.

## Residual

- One run per predictor, shared host; p99 is noisy and dominated by a few misses.
- Synthetic timeline, 72 measured requests.
- Version-match rate on real traces is unknown.

---

# Cycle 25 - confidence-gated prefetch: tail responds, pre-registered point misses

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan16.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (tail latency, SLO, p99, certified views) in `fresh-ingest16.json`.
- `follow_refs16.py`, exit 0: 18 references from SLO-aware retrieval (2608.08237); 0 recent (`citation-follow16.json`).

## Measured: confidence-gated Markov

`clockbench --idle-spec --gap-ms 1000 --predictor markov --conf-threshold {0,0.5,0.75,1.0}`, 6 MiB, tagged-consumer, 72 measured requests; build and all four runs exit 0.

| Threshold | Hit rate | Prefills | Match | Stale | p50 | p99 |
|---|---|---|---|---|---|---|
| 0.0 | 73.6% | 71 | 48/71 | 0 | 2.63 | 413.99 |
| 0.5 (pre-registered) | 73.6% | 60 | 48/60 | 0 | 2.38 | **505.10** |
| 0.75 (exploratory) | 63.9% | 52 | 48/52 | 0 | **1.93** | **240.24** |
| 1.0 (exploratory) | 63.9% | 50 | 48/50 | 0 | **1.98** | **253.13** |
| baseline | 50.0% | - | - | 0 | 3.56 | 413.16 |

Pre-registered at .5: p99 <= 489.7, p50 <= 2.97, stale 0. p50 passes; **p99 fails narrowly (505.10)**. Not confirmed. At .75 and 1.0 (post-hoc sweep) both p50 and p99 improve (1.84x / 1.72x baseline at .75), hit rate falls to 63.9%, stale 0, parity 0.

## Reading

Confidence gating is a real tail lever but the operating point is not yet confirmed: .5 is too permissive, .75 is where wrong prefetches are removed. The hit-rate loss is the price. A confirmatory run at .75 on a held-out seed is required before promotion.

## Lean

`~/.elan/bin/lean ConfidenceGate.lean`, Lean 4.37.1 core, exit 0. Proves `count_ge_mono`: raising the threshold can only reduce the prefetch count, which is why the hit/tail trade exists. No Lean GUI.

## Next

- Confirm .75 on a held-out seed/timeline; pre-register p50 >= 1.5x and p99 >= 1.5x baseline, stale 0.
- Page cap and eviction protection (not implemented).
- Real agent traces.

## Residual

- One run per threshold, shared host; p99 noisy.
- .75/1.0 are post-hoc from a sweep; multiple comparisons apply.
- Hit rate drops 10 points; a hit-sensitive workload may prefer .5 or ungated.

---

# Cycle 26 - confirmatory held-out seed: confidence-gated prefetch KILLED

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan17.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (agent workload, serving traces, prefix cache, certified views) in `fresh-ingest17.json`.
- `follow_refs17.py`, exit 0: 28 references from HiState hierarchical prefix cache (2610.41508); 4 recent (`citation-follow17.json`).

## Measured: held-out seed 12345, threshold .75

Pre-registered: p50 >= 1.5x baseline, p99 >= 1.5x baseline, stale 0. Kill if either ratio < 1.5x or stale > 0.

| Run | Hit rate | Stale | Parity fail | p50 | p99 |
|---|---|---|---|---|---|
| baseline | 50.0% | 0 | 0 | 1.81 | 140.68 |
| markov conf .75 | 65.3% | 0 | 0 | 2.47 | 512.09 |
| ratio | - | - | - | **0.73x** | **0.275x** |

Both ratios fail: p50 is 27% worse and p99 is 3.6x worse than baseline, despite the higher hit rate. **KILLED**, no promotion. The .75 exploratory win did not replicate.

## Reading

The .75 result was not robust. A likely reason is that the harness has no real idle CPU: the prefetch work runs on the same core and cache before the request, so TTFT excludes it but the request inherits eviction and contention. A true idle-time test needs actual idle wall time and a workload trace with real gaps. Until then the confidence-gated branch is closed; a threshold tweak would be a retest.

## Lean

`~/.elan/bin/lean ConfidenceGate.lean`, Lean 4.37.1 core, exit 0 (count_ge_mono rechecked). No Lean GUI.

## Residual

- One held-out seed, one run; host load differs from the exploratory run (baseline p50 1.81 vs 3.56).
- p99 is noisy, but p50 also fails, so the verdict does not rest on the tail alone.
- No real agent trace; the gap is virtual.

---

# Cycle 27 - n-gram answer pool: broad but not question-conditioned; closing synthesis

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan18.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (n-gram/engram/conditional memory, certified views) in `fresh-ingest18.json`.
- `follow_refs18.py`, exit 0: 32 references from EngramEdit (2610.10533); 3 recent (`citation-follow18.json`).

## Measured: hashed n-gram answer pool

Command: `python3 engram_answer_probe.py`, exit 0, 2m19s, 500 rows. Pre-registered: survive if gold r@10 >= .20; kill if < .12.

| Metric | Value |
|---|---|
| r@1 / r@5 / r@10 | .130 / .314 / **.428** |
| shuffled-question control r@10 | **.430** |
| saved fused-pool gold recall | .178 |
| saved contains_gold | .256 |
| survive / kill | true / false (numeric bar) |

The numeric bar passes, but the shuffled control is identical (.430 vs .428): the pool is broad, not question-conditioned. Extracting many values from many sentences contains gold regardless of the query. The query-conditioned mechanism is **not established**; the pre-registered margin test (`r@10 - shuffled >= .10`) fails at -.002.

## New super outputs read

- `super-gap-model-learning/INDEX.md`: memory-first hashed n-gram capacity is the one positive learning lever (heldout BPB 1.7805 vs dense 1.9975 at equal compute, +5% FLOPs); trace supervision is promising with the organ in the loop; expert iteration, organ-state supervision, product-key addressing, ternary QAT and MTP heads are negative; exact-match at 1M is not identified across runs.
- `super-transformers/pass20/README.md`: grammar-masked verification in the Rust path is 1.157x with parity 40/40 (plain 1.287x); Lean `15_maskgain.lean` exit 0.

## Closing synthesis

[29-closing-synthesis-three-walls.md](29-closing-synthesis-three-walls.md) records the three walls (presence/substrate, binding, verification), the measured survivors (row packing, TSR shortlist, memory-first capacity, versioned prefix restore, call fusion), and the closed families. Next direction is pre-registered: question-conditioned conditional memory must beat the shuffled control by >=.10 r@10; kill if the margin is <.05. The alternative is a true idle-wall-time trace before more speculation work.

## Lean

`~/.elan/bin/lean Speculation.lean` and `ConfidenceGate.lean`, Lean 4.37.1 core, both exit 0. No Lean GUI.

## Residual

- One saved run; `contains_gold` is lexical; the n-gram extractor is heuristic and the control is one shuffle seed.
- The pool-conditional table should be re-measured before being treated as a law.
- Most decode gains are substitutes in one bandwidth/KV budget; no serving candidate is promoted end-to-end.

---

# Cycle 28 - typed question conditioning: KILLED

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan19.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (slot/entity-centric/key-value memory, certified views) in `fresh-ingest19.json`.
- `follow_refs19.py`, exit 0: 24 references from SeDeM (2608.00311); 0 recent (`citation-follow19.json`).

## Measured: typed n-gram conditioning

Command: `python3 typed_engram_probe.py`, exit 0, 7.1 s, 500 rows. Score = n-gram overlap + answer-type match + question-verb match; the control keeps the type filter and shuffles content tokens.

| Metric | Value |
|---|---|
| r@1 / r@5 / r@10 | .144 / .376 / .500 |
| shuffled-content r@10 | .498 |
| margin | .002 |
| survive (margin >= .10) / kill (margin < .05) | false / **true** |

Absolute r@10 rises from .428 (untyped) to .500, but the control rises from .430 to .498. The boosts encode the answer-type prior, not content conditioning. **KILLED**; no larger test.

## Reading

Question-conditioned conditional memory is killed for both raw n-gram and typed n-gram keying: the shuffled control shares the signal. The broad pool (r@10 ~.5) is not evidence of a question-conditioned mechanism. A future attempt needs a keying scheme whose control cannot share the signal (exact entity-attribute slots) and must clear the same .10 margin.

## Lean

`~/.elan/bin/lean Speculation.lean` and `ConfidenceGate.lean`, Lean 4.37.1 core, both exit 0. No Lean GUI.

## Residual

- One candidate extractor, one shuffle seed, 500 rows.
- The type prior is kept in the control by design; a stricter control that also shuffles the type would test less.
- No model was run.

---

# Cycle 29 - exact entity-attribute slot keying: KILLED

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan20.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (relational/table/structured memory, certified views) in `fresh-ingest20.json`.
- `follow_refs20.py`, exit 0: 24 references from index-free memory (2611.25123); 1 recent (`citation-follow20.json`).

## Measured: exact slot keying

Command: `python3 slot_key_probe.py`, exit 0, 6.8 s, 500 rows (240 with a parseable entity-verb slot).

Table key `(subject head, verb)`, value `object phrase`. Query with the question's `(entity, verb)`. Control: same verb, entity replaced by a random subject head from the same row's table, so the control cannot share the row-specific entity signal.

| Metric | Value |
|---|---|
| n with slots | 240 |
| r@1 / r@5 / r@10 | .0083 / .0208 / .0208 |
| control r@10 | .0250 |
| margin | **-.0042** |
| survive (r@10 >= .20 and margin >= .10) | false |
| kill (margin < .05) | **true** |

## Reading

The control cannot share the signal, and the method still loses: r@10 .021 is far below the fused pool .178 and below its own control. The failure is slot extraction and coverage (only 240/500 rows parse, and the table is sparse/noisy), not control design. The keying family is closed. A future relational-memory attempt needs a reliable parser, which is the same semantic-extraction wall as the earlier event probes, not a new keying trick.

## Lean

`~/.elan/bin/lean SlotKey.lean`, Lean 4.37.1 core, exit 0. Proves `lookup_cons_self` and `lookup_nil_of_forall`: a query key that matches no table key retrieves nothing - the invariant the control relies on. No Lean GUI.

## Residual

- Slot extraction is a hand-written noun/verb heuristic; a parser could change coverage.
- One control seed, 240 rows with slots.
- The table stores surface object phrases; no normalization beyond stemming.

---

# Cycle 30 - learned slot tagger: synthetic perfection does not transfer

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan21.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (semantic parsing, slot filling, event extraction, certified views) in `fresh-ingest21.json`.
- `follow_refs21.py`, exit 0: 10 references from cross-domain event extraction (2608.23261); 0 recent (`citation-follow21.json`).

## Measured: hashed n-gram slot tagger

Command: `python3 learned_slot_probe.py`, exit 0, 45.5 s. 4-class token tagger (other/entity/attribute/value) over hashed n-gram features (2,048 buckets), trained on 2,000 synthetic template sentences and applied to LME evidence.

| Metric | Value |
|---|---|
| synthetic held-out macro-F1 | **1.0000** |
| LME rows with a table | 499 |
| r@1 / r@5 / r@10 | .0120 / .0120 / .0140 |
| cross-entity control r@10 | .0040 |
| margin | .0100 |
| survive (F1 >= .80, r@10 >= .20, margin >= .10) | false |
| kill (F1 < .60 or margin < .05) | **true** |

## Reading

The synthetic tagger is perfect because the templates are too easy, and that perfection does not transfer: LME r@10 is .014 against a control .004. Improving the parser with synthetic supervision is killed. The extraction wall needs the real distribution (or a much stronger semantic model), not another synthetic labeler. This is the same conclusion as the four extraction substrates, now with a learned tagger.

## Lean

`~/.elan/bin/lean SlotKey.lean`, Lean 4.37.1 core, exit 0 (lookup invariant rechecked). No new theorem applies to the learned tagger: its result is empirical, not a mathematical identity. No Lean GUI.

## Residual

- Synthetic templates are narrow; a harder generator might reduce synthetic F1 and change the story, but the LME transfer is the decisive number.
- Hashed features 2,048 buckets, one seed, 4-class scheme.
- The LME table uses surface spans from the tagger; no normalization beyond lowercasing.

---

# Cycle 31 - per-event binary certification: KILLED

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan22.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (verifiers, evidence sufficiency, answer verification, certified views) in `fresh-ingest22.json`.
- `follow_refs22.py`, exit 0: 34 references from evidence-sufficiency learning (2609.01687); 1 recent (`citation-follow22.json`).

## Measured: certify each event, then count

Command: `python3 event_certify_probe.py`, exit 0, one torch thread, 12 multi-session count rows, up to 8 candidate event sentences each. For each candidate the arm answers "Does this event count toward the answer? yes/no"; accepted if yes > no; count = accepted.

| Metric | Value |
|---|---|
| rows | 12 |
| accepted candidates | 73 |
| accepted from gold sessions | **0** |
| event precision | **.0000** |
| count exact | **.0000** |
| survive (precision >= .70, count exact >= .50) | false |
| kill (precision < .50 or count exact < .20) | **true** |

The arm accepted every candidate (73/73) and none came from a gold session. The yes/no interface has zero discrimination on this sample.

## Reading

This is the verifier wall from a different interface. It is not a count-selection artifact: even binary per-event certification accepts everything. Combined with the earlier count-likelihood probe (0/27 top-1) and the static-embedding verifier (.25), the 3M arm cannot certify evidence at the granularity these mechanisms need. No open candidate remains in the verification family.

## Lean

`~/.elan/bin/lean SlotKey.lean`, Lean 4.37.1 core, exit 0 (lookup invariant rechecked). The certification result is empirical; no new mathematical identity is claimed. No Lean GUI.

## Residual

- 12 rows, 73 candidates, one prompt template, first-byte yes/no comparison.
- The candidate extractor requires >=1 question content word; it may exclude gold events before certification.
- A pairwise or few-shot certification interface could differ, but that would be a new mechanism.

---

# Cycle 32 - trace-then-execute: KILLED (the arm emits no trace)

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan23.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (trace/process supervision, certified views) in `fresh-ingest23.json`.
- `follow_refs23.py`, exit 0: 28 references from memory-augmented CoT (2608.21265); 0 recent (`citation-follow23.json`).

## Measured: generate an event trace, then count it

Command: `python3 trace_execute_probe.py`, exit 0, one torch thread, 8 multi-session count rows, 32-byte greedy trace budget. Prompt: question + up to 4 evidence sessions + "List each relevant event as: <session> | <short text>".

| Metric | Value |
|---|---|
| rows | 8 |
| traced events | **0** |
| traced from gold sessions | 0 |
| session precision | .0000 |
| count exact | .0000 |
| survive (count exact >= .50, precision >= .70) | false |
| kill (count exact < .20 or precision < .50) | **true** |

All eight generations are empty: the arm's argmax is a special token (>255) at the first step, so no trace bytes are produced.

## Reading

The stack-task result that tracing is easier than concluding does not transfer to this arm and prompt. The model cannot start a free-form event trace; the special-token head wins immediately. Per-event certification failed earlier (73/73 accepted, 0 from gold), and now free-form tracing fails at step one. The verification/trace family is closed. There is no open candidate from cycles 9-32 that clears a pre-registered bar on LME accuracy.

## Lean

`~/.elan/bin/lean SlotKey.lean`, Lean 4.37.1 core, exit 0 (lookup invariant rechecked). The empty-trace result is empirical; no new identity is claimed. No Lean GUI.

## Residual

- 8 rows, 32-byte budget, one prompt template, greedy decoding.
- A different prompt or a forced-prefix trace could start generation, but that would be a new mechanism.
- The special-token head is part of the arm's behavior; a decoding constraint could override it, but that is delivery, not content.

---

# Cycle 33 - closing synthesis and next directions

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan24.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (memory management/control, certified views) in `fresh-ingest24.json`.
- `follow_refs24.py`, exit 0: 25 references from the memory-control benchmark (2612.06827); 3 recent (`citation-follow24.json`).

## Deliverable

[30-final-synthesis-and-next-directions.md](30-final-synthesis-and-next-directions.md) consolidates the measured family ledger, the four constraining facts (selection is not the problem; more views can lower selection; the arm cannot verify; decode is where the large wins are), the closed list, the survivors, and three next investments: a stronger semantic extractor, finishing the serving composition, or fixing the measurement (judge calibration, intrinsic/extrinsic triple, non-lexical pool recall).

The recommendation is not to start another LME-accuracy micro-mechanism without a stronger extractor. If the goal is capability, invest there; if a shippable win, finish the serving composition; if trustworthy numbers, calibrate the judge first.

## Lean

All nine proof files re-run headless with Lean 4.37.1 (core only), every one exit 0: DeltaView, Bracket, Pattern, Amdahl, Speculation, ConfidenceGate, SlotKey, VersionGate, QualityGate. No Lean GUI.

## Residual

- The synthesis is an interpretation of one saved LME run plus the test reports; the pool-conditional table should be re-measured.
- Most probes are small-sample; ASC-BV and confidence gating were close to their bars, the rest far.
- No model was trained or served in this line.

---

# Cycle 34 - verified copy on gold-in-store rows: exact negative, ceiling +7.0 < +10

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan25.py`, exit 0: 25 new records, all submitted 2026-06-21..2026-12-21 (verified/pointer/extractive memory, certified views) in `fresh-ingest25.json`.
- `follow_refs25.py`, exit 0: 28 references from selection-vs-extraction (2609.34227); 7 recent (`citation-follow25.json`).

## Exact negative (measured inputs, arithmetic ceiling)

The mandate: exact-store candidate mechanism + strong verifier/abstention, baseline EM .2617, target >= +.10 EM. The measured candidate generator (span-select, 2026-12-21) has:

| Input | Value |
|---|---|
| N rows | 500 |
| M answerable rows with gold verbatim in store | 261 |
| C rows where candidates contain gold (recall .5402) | 141 |
| B baseline correct (EM .2617) | 131 |
| O baseline correct outside the 261 | 25 |
| best possible correct (O + C) | **166** |
| best possible gain | **35 rows = +7.0 EM** |

No verifier over this candidate set can reach +10 EM: the candidate recall caps it at +7.0. To reach +10, the generator needs C >= 156, i.e. candidate recall >= .5977 (currently .5402). The branch is **closed** per the mandate's "if no candidate clears +10, report exact negative and close".

This is not a retest of the failed logistic selector: it is a bound that makes any selector test vacuous. The parent's real-arm exact pointer-copy result (+12.6/+13.4) is from a different heldout population with a much higher store recall; on this gold-in-store candidate set the dynamic-engram port was also negative (V1 EM 0, V2 .0553, overrides .1830/.0574).

## Lean

`~/.elan/bin/lean Ceiling.lean`, Lean 4.37.1 core, exit 0. Proves the general ceiling lemma (`max_gain_lt_target`, with positive target), the measured inequality `25 + 141 < 131 + 50`, the gain `35`, and the necessary candidate count `156 <= c` when `181 <= 25 + c`.

## Reading

The verifier is not the binding constraint on this population; candidate generation is. A stronger verifier cannot clear the target, so building one would be wasted work. The next capability, if this line continues, is a candidate generator with recall >= .60 on gold-in-store rows - a new mechanism, not a selector retest.

## Residual

- Candidate recall .5402 is from the span-select generator; a different generator could change it, but that is the new capability being requested.
- Normalization: 261 rows under the SQuAD normaliser vs 258 under the stricter one; the ceiling uses 261.
- The +7.0 ceiling is arithmetic given the measured inputs, not an end-to-end run of a perfect selector.

---

# Cycle 35 - broader candidate generator: recall gate PASSED (.7241)

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan25.py`, exit 0: 25 new records, all submitted 2026-06-21..2026-12-21 (verified/pointer/extractive memory, certified views) in `fresh-ingest25.json`.
- `follow_refs25.py`, exit 0: 28 references from selection-vs-extraction (2609.34227); 7 recent (`citation-follow25.json`).

## Measured: broad exact-copy generator

Command: `python3 broad_candidate_probe.py`, exit 0, 9.2 s, 261 gold-in-store rows, numpy only. Multi-scale windows (16/32/64), top-8 per scale, spans 1-12 tokens, plus question-anchored spans anywhere in the store.

| Quantity | Value |
|---|---|
| candidate recall | **.7241** (189/261) |
| mean candidates/row | 2,134.1 (was 308.0) |
| baseline EM inside the 261 | .4061 |
| baseline correct overall (answerable) | 123 |
| outside correct | 17 |
| best possible correct | 206 |
| best possible EM | **.4383** |
| gain over .2617 | **+.1766** |
| candidate recall needed for +.10 | .5862 |
| survive (>= .60) / kill (< .55) | **true / false** |

The candidate-recall gate passes: the generator now covers enough gold rows that a perfect selector could clear +10 EM (.4383 vs .3617 target).

## End-to-end target: OPEN, not measured

The +.10 end-to-end target still requires a selector over **2,134 candidates per row**. The earlier logistic selector failed at 308 candidates (top-1 EM .0498 vs subset .4061), and the mandate excludes retesting that cheap selector. No selector at this scale has been measured. The bottle now is selection at scale, not candidate supply.

## Lean

`~/.elan/bin/lean BroadCeiling.lean`, Lean 4.37.1 core, exit 0. Checks `17 + 189 = 206`, `206 - 123 = 83`, `170 <= 206`, and proves `153 <= c` when `170 <= 17 + c` (the candidate count needed for +10 EM).

## Reading

The generator line is no longer closed: recall rose .5402 -> .7241 by broadening. The wall moved to selection over a 7x larger pool. The next capability must be a selector that can handle ~2k candidates with abstention - a trained pointer/reranker or a strong verifier - not another logistic.

## Residual

- Candidate recall uses normalized exact match; a semantic match could be higher.
- Mean candidates 2,134 makes selection much harder and raises token cost.
- No end-to-end EM was measured; the .4383 is a ceiling, not a result.

---

# Cycle 36 - compact nonlinear reranker over 2k candidates: KILLED

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan26.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (listwise/candidate/passage reranking, certified views) in `fresh-ingest26.json`.
- `follow_refs26.py`, exit 0: 25 references from multi-hop bridge reranking (2612.06892); 1 recent (`citation-follow26.json`).

## Measured: RandomForest reranker over the broad pool

Command: `.venv/bin/python broad_selector_probe.py`, exit 0, 229.9 s. 12 typed features, balanced class weights, 5-fold CV by row, in-fold threshold for EM with fallback. Not the failed logistic.

| Quantity | Value |
|---|---|
| rows / candidates / positives | 261 / 556,988 / 496 |
| candidate recall | .7241 |
| baseline overall EM | .2617 |
| reranked overall EM | **.1213** |
| delta | **-.1404** |
| subset top-1 EM | **.1533** (subset baseline .4061) |
| override coverage | .7433 |
| override precision | **.0825** |
| abstention | .2567 |
| survive (>=.3617, precision >=.5) / partial (>=.3117) / kill | false / false / **true** |

The nonlinear reranker is far worse than the baseline: it overrides 74% of rows at 8.3% precision. No HGB attempt was run: the RF subset top-1 is already 25 points below the subset baseline, so the timebox closes.

## Reading

The broad pool's recall (.7241) cannot be converted by a compact feature-based reranker. Selection at 2k candidates is a harder problem than at 308, and this selector's precision is below the baseline it overrides. The +.10 end-to-end target is not met. If this line continues, it needs a trained reader/pointer with abstention (not a feature-based ranker) or a much smaller, higher-precision candidate set.

## Lean

`~/.elan/bin/lean Selector.lean`, Lean 4.37.1 core, exit 0. Proves `override_harm`: if override precision is no better than baseline accuracy, overriding cannot raise the correct count at any coverage. A concrete instance with coverage 194/261, precision .0825, baseline .4061 is checked.

## Residual

- One RF configuration; features hand-chosen; 5-fold CV; threshold tuned in-fold.
- Extreme imbalance (496 positives in 556,988 candidates).
- The .1213 is a measured reranker result, not a ceiling; a stronger selector is open, but it is a new capability.

---

# Cycle 37 - selective pruning: KILLED; LME accuracy line CLOSED

Date 2026-12-21.

## Fresh recent ingestion

- `python3 fresh_scan27.py`, exit 0: 26 new records, all submitted 2026-06-21..2026-12-21 (abstention, selective prediction, calibrated readouts, certified views) in `fresh-ingest27.json`.
- `follow_refs27.py`, exit 0: 26 references from structural abstention (2608.13926); 0 recent (`citation-follow27.json`).

## Measured: precision-first top-N pruning

Command: `.venv/bin/python prune_probe.py`, exit 0, 261 gold-in-store rows. Deterministic score: type match, question-word support, idf overlap, brevity, window score. No training.

| N | Recall@N | Mean pool |
|---|---|---|
| 5 | .0077 | 5.0 |
| 10 | .0230 | 10.0 |
| 20 | **.0383** | 20.0 |
| 50 | .0766 | 50.0 |

Pre-registered: survive if recall@20 >= .60; kill if < .45. **KILLED (.0383)**. At most 10 of 261 rows keep gold in the top 20, so the best possible EM is (17+10)/470 = .0574, far below the .3617 target.

## LME accuracy line: CLOSED

The mandate closes the line if no candidate clears +10 EM. Across the measured selector/generator attempts:

| Attempt | Best measured | Target |
|---|---|---|
| broad pool + RandomForest | overall EM .1213 | .3617 |
| broad pool + top-20 pruning | best possible EM .0574 | .3617 |
| pointer heads (single/set/relational/residual) | .6625 /.3217 /.4706 / .0280 on their probes | their bars |
| certificate TSR | r@25 .268, r@10 .190 | +10 EM |
| dynamic engram exact copy | override EM .1830 | .3617 |

No candidate clears +10. The LME accuracy line is **closed**. Reopening requires a new capability - a stronger semantic model or a trained reader with abstention - not another matching rule, view, certificate or feature ranker.

## Lean

`~/.elan/bin/lean Prune.lean`, Lean 4.37.1 core, exit 0. Proves the unreachable-target lemma, that recall@20 = .0383 corresponds to 10 of 261 rows, that 17+10=27 < 170, and that the full broad pool's 17+189=206 does reach the target.

## Residual

- Pruning score is deterministic and untrained; a trained high-precision pruner is a new capability, not a retest.
- Recall uses normalized exact match.
- The line closure is about LME accuracy; decode/serving and capacity work are separate and remain open.
