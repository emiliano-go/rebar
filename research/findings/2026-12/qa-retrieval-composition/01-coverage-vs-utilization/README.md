# Coverage is not utilization: retrieval gains do not become answer gains

## Claim

Across long-term-memory QA papers, improving evidence *coverage* (the right
turns/sessions reaching the reader) reliably moves retrieval metrics but only
weakly, or not at all, moves answer accuracy. Systems differ far more in
coverage than in accuracy given coverage; the remaining wall is the
reader/composer's *utilization* of evidence. Rebar should measure both factors
separately before attributing a failure to retrieval.

## Mechanism

- Coverage = P(sufficient evidence in context). Utilization = P(correct | sufficient evidence). Their product bounds accuracy.
- Coverage is a first-stage property of indexing, recall and packing; utilization is a second-stage property of ordering, presentation, composition and verification.
- Recall-style metrics (R@k, MRR, nDCG) only see the first factor, so a paper can report large retrieval gains with a flat answer score.
- Path coverage is a stricter form: the answer value *and* the relations/order needed to derive it. Retrieving values without their supporting path leaves the reader unable to use them.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2610.30755 Raw-RAG | On MemoryAgentBench, systems span 19.07-45.29% coverage but only 80.00-89.71% utilization; on MEME coverage varies by 40.66 points vs 21.04 for utilization. Raw-RAG leads coverage (45.29 / 76.35) but not utilization (84.43 / 73.76). |
| 2610.30755 | Path coverage P(path given result) on MEME tracking/cascade: Raw-RAG 62.34%, MemMachine 56.70%, Mem0 47.66%, MemOS 24.03%, MemU 9.62%. |
| 2611.10170 EviCover | Support-turn recall top-60 .526 -> .575 and final top-10 .349 -> .379, but paired answer replay judge accepted .611 -> .620 with 95% CI [-.058, .074]; complete proof sets 36 -> 38/108. An oracle top-10 from the same candidates reaches .624 ER. |
| 2608.27925 entity graph | Evidence recall +4.7374 points at top-25 (CI [3.6504, 5.8425], p=0.0002) and at every cutoff 5-50, while every matched F1 interval includes zero. |
| 2610.36991 SpectRAG | MultiHopRAG recall 91.8 vs LightRAG 65.6, but generation EM 71.2 vs 70.5. |
| 2611.40954 Vernier | UtilMem evidence-session recall 62.3 -> 72.9, yet the unfiltered local-27B judge is 1.58 points worse (p=0.11). |
| 2609.09664 PRAGMA | A-MEM reaches 81 alignment but only 16 grounding on Trajectory-Align; Oracle-Session (gold sessions) gives 17 grounding vs Oracle-Summary 86. |

## Recurring pattern and effect sizes

- Four independent groups report a large first-stage gain with a null or
  marginal answer gain (2611.10170, 2608.27925, 2611.40954, 2610.36991).
- The coverage-utilization gap is much larger than most system differences:
  on MEME, 40.66 points of coverage spread against 21.04 of utilization.
- Where answer gains do appear, they come with a change in *presentation* or
  *composition*, not retrieval alone (2611.22179, 2610.23313; see finding 11).

## Contradictions and limits

- Some systems do convert coverage into answers (HippoRAG-2 on LongMemEval in
  2611.40954), so the pattern is not universal; it is a warning against
  assuming conversion.
- Coverage is often judged by an LLM, so "sufficient evidence" labels are
  noisy. Deterministic checks (gold session present, value present, relation
  present) are preferable where possible.
- Utilization conditioned on coverage is observational: systems with easier
  questions can look better at both.

## Transfer to Rebar

**Organ/head:** an evaluation-side instrumentation head, not a product organ:
for each LME case compute (a) session recall, (b) turn recall, (c) complete
evidence survival, (d) answer-value coverage, (e) path coverage, (f) accuracy
given complete evidence, (g) oracle-full-context accuracy.

**Expected effect:** on LME-S, if coverage is the binding constraint, accuracy
given complete evidence should be high and the oracle gap small; if utilization
is binding, accuracy given complete evidence stays low. Rebar's measured walls
(temporal .085, multi-session .107) look coverage-limited, while the
answer-reading errors (37 wrong, 11 judge-yes EM-no) suggest a utilization
component. A two-number report tells which organ to build next.

**Risks:** LLM-judged coverage adds judge noise (see finding 10); the
decomposition is correlational unless evidence is injected by intervention.
