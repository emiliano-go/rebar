# 05 - A memory score is a pipeline measurement; report the pipeline and audit the store

- **Date:** 2026-12-19
- **Confidence:** high
- **Promise for Rebar:** very high (Rebar currently reports three different aggregate numbers)

## Claim

Published memory scores mix at least six factors that are not memory
architecture: retrieval budget, input formatting, answer reader, judge model,
metric family, and aggregation denominator. Each independently moves accuracy by
several points - in several studies more than the claimed gap between systems.
Therefore a memory result is only interpretable together with its full pipeline,
and a system should be audited at the evidence level (what reached the context,
what the judge saw) rather than trusted from a leaderboard row.

## Cross-paper evidence

1. **Judge alone (2612.28614, Proxiima).** Over identical saved answers, swapping
   only the LLM judge shifts accuracy by **2.0-8.4 points** (Cohen's kappa
   0.69-0.86), differentially by arm (8.38 points on LoCoMo captioned full
   context vs 6.43 on 20-turn verbatim).

2. **Judge and prompt alone (2611.19199, LoCoMo).** Changing only the judge moves
   a LoCoMo score by up to **7.2 points**; changing only the answer prompt by up
   to **9.3 points**. A blind human check of 150 answers found judges reliable
   when they agree, and the primary judge's errors on disputed answers worked
   *against* the evaluated system, not for it.

3. **Reader and format (2612.28614).** Reader upgrade over identical frozen
   evidence: **+2.4-4.8** (Codex judge), **+2.7-8.6** (Haiku judge). Budget
   k=20 -> 50: **+2.1-3.5**. Adding image captions: **+2.86** (p=0.0080).

4. **Metric family reverses the ranking (2612.28614).** On the same LoCoMo
   answers, token-overlap metrics favor full context by **6.9-8.1 points**
   because the memory prompt elicits 2.36x longer replies, while both LLM judges
   favor retrieval by **8.5-10.5 points**.

5. **Grading rubric (2610.05343, MemStrata).** The same answers score 78.25%
   (reference-only) vs 90.91% (source-aware) on LoCoMo - a **12.66-point** swing
   - and 92.6% vs 95.0% on LongMemEval-S. A same-seed replay of unchanged
   requests changed **1.5-2.3%** of labels.

6. **Intrinsic vs extrinsic evaluation (2610.22209, FEB-30).** Downstream QA
   accuracy conflates memory correctness with retrieval and generation. On 30
   fact-evolution trajectories the two diverge by **16 percentage points** on
   average, with **44%** of trajectories above a meaningful threshold. Two
   failure modes are named: false positives where a strong generator compensates
   for broken memory, false negatives where a retrieval bottleneck is blamed on
   memory.

7. **What is even answerable (2610.14952).** On PersonaMem-v2 (180 questions),
   both judges answered about half the questions correctly with **no
   conversation at all** (chance about 20-fold lower), and a relevance-filtered
   5%-of-text context matches full-history accuracy. An oracle given only the
   retrieved evidence beats full history by **15.6 points**; meanwhile sentence
   retrieval places the relevant evidence in context for only **61%** of
   questions.

8. **Context audit (2612.25039).** A text matcher found **none** of one
   PersonaMem-v2 category's 509 dev gold turns in the delivered context, and only
   one verbatim in the ingested 32k histories - despite leaderboard rows.

## Recurring mechanism

Not a memory mechanism but a measurement protocol:

- Report reader, judge, prompt, budget, metric and aggregation for every number.
- Use **two judges** (or judge + human spot check) and per-item agreement.
- Prefer **evidence-level** metrics (coverage, path coverage, stale leakage,
  store correctness after each ingestion) alongside answer accuracy.
- Audit the delivered context against gold turns; a high score with missing gold
  turns means the reader is compensating.
- Include an **empty-history control** to estimate what is guessable.

## Applicability to Rebar

Rebar reports LongMemEval answerable EM 23.83%, F1 32.97%, local judge 31.7%, and
BFCL v3 23.96%. The 7.9-point gap between EM and the local judge is itself a
measurement finding: either the judge gives partial credit or it is lenient.

Concrete actions:

1. **Publish a score card** for every run: model, judge(s), prompt hash, retrieval
   budget k, metric, aggregation, dataset version. Store it with the run.
2. **Dual-judge** LongMemEval-style runs and report both, plus per-type tables
   and the judge-agreement kappa. Do not compare Rebar's local judge to other
   papers' judges.
3. **Evidence audit tool:** for each question, check whether gold turns are in
   the packed context; report coverage and conditional accuracy (utilization).
   This separates "did not retrieve" from "did not use" (see finding 10).
4. **Empty-history and random-history controls** on the benchmark to estimate
   guessability; if a large fraction is answerable without history, weight or
   filter those items in internal comparisons (the official number stays
   untouched).
5. **Per-item paired tests** with item ids; the same-seed replay jitter of 1.5-2.3%
   means small aggregate deltas are not real.

## Expected gain and risk

- **Expected gain:** no direct benchmark points, but it changes which organs look
  promising. In Rebar's current range, a 2-8 point judge effect is comparable to
  most architecture effects, so without this the team can chase noise. It also
  protects against overfitting to a lenient local judge.
- **Risk:** more evaluation compute and slower iteration; dual judges cost money.
  Mitigate by using the cheap judge for all runs and the expensive judge only for
  promotion decisions, with a fixed item sample.
- **Do not** use this to discount the official benchmark: BFCL's official
  harness is the external anchor; this protocol is for internal attribution.
