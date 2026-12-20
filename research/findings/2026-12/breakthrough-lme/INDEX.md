# Breakthrough-LME findings - December 2026

Deep scan of the last twelve months of arXiv work on the question-to-answer path:
answer selection, reading comprehension, judge and semantic equivalence,
abstraction, evidence utilization, reading and composition heads, multi-session
aggregation, preference rubrics, long-context readers, retrieval-to-answer
conversion, test-time adaptation, distillation and tool-augmented readers.

Ranked by promise for breaking Rebar's utilization ceiling (coverage .704,
utilization .32) without a larger backbone, then by confidence (how many
independent papers, and whether a local probe ran).

Every finding folder has `README.md` (claim, mechanism, evidence, transfer),
`sources.md` (IDs, dates, URLs, quoted numbers) and `experiments.md` (a
CPU-only prototype). Findings 01 and 02 carry an executed probe with its code.

| # | Finding | Promise | Confidence | Targets |
|---|---|---|---|---|
| [01](01-decorrelated-readings-selective-repair/) | Decorrelated readings, not more candidates: stratify silent errors by agreement across views that fail differently, then repair only disagreement | Very high | High (4 papers + local probe) | all; utilization |
| [02](02-grounding-is-not-verification/) | Grounding is not verification: an answer found in the evidence is not thereby correct; require gold-compatibility across two views | Very high | High (5 papers + local probe) | answer reading, MS, temporal |
| [03](03-availability-vs-influence/) | Availability is not influence: encoding, allocation and supervision are three separate interfaces; the ceiling is post-retrieval influence | Very high | High (4 papers) | all; evidence use |
| [04](04-demand-typed-sufficiency/) | A question is a set of typed demands, not a topic: retrieve and stop by demand support, and consume supersession before generating | High | High (5 papers) | MS, temporal, KU, preference |
| [05](05-multi-session-set-aggregation/) | Multi-session is set computation over a dated session table, not recall of one span; aggregate then verify | High | High (6 papers) | MS (largest block) |
| [06](06-answer-selection-ranking-head/) | Selection is a tiny ranker over heterogeneous weak signals; the first non-empty answer is a strong baseline, and reader abstention defeats rankers | Medium-high | High (6 papers) | answer selection |
| [07](07-judge-equivalence-measurement/) | EM under-reports and a single judge over-reports: use tiered equivalence plus a multi-trial, bidirectionally anchored judge | High (measurement) | High (7 papers + audit) | measurement |
| [08](08-read-use-decomposition-distillation/) | Read and use are two skills: supervise evidence reading separately from answer choice, and pick distillation data by student cost, not teacher score | Medium-high | High (5 papers) | training data |
| [09](09-query-intent-composition/) | Compose by query intent: route to a scaffold that extracts, computes or deliberates, and keep retrieval declarative | Medium-high | High (5 papers) | multi-hop, aggregates |
| [10](10-preference-as-rubric-hypothesis/) | Preference answers are rubric synthesis, not memory lookup: keep a preference hypothesis and a positive/negative criterion plan | Medium | High (5 papers) | preference |
| [11](11-traceable-abstraction/) | Abstractions help scale only when every abstract record stays expandable to a concrete source value | Medium | Medium-high (5 papers) | ingestion, retrieval |
| [12](12-lme-ladder-remaining-gap/) | The LME ladder is reader-dominated and judge-soft; the remaining gap is aggregation, preference synthesis and abstention calibration, not retrieval | Decision | High (10 sources) | strategy |

## Suggested order of work

1. Re-run the agreement-tier probe (01) with the existing deterministic readers as
   views; pick the most decorrelated pair by likelihood ratio. Half a day, CPU.
2. Add the two-view support feature (02) to the saved-row evaluator and measure the
   precision/recall gate before touching the answer path.
3. Build the per-source influence ledger by leave-one-source-out replay (03).
4. Type the PlanExec demands and measure per-slot support against correctness (04).
5. For multi-session, aggregate a dated session table first and verify the count or
   sum (05).

## Residual

- No GPU or local model server was used. The only executed experiments are the two
  probes on saved LongMemEval rows under `research/lme_llm_judge/` (CPU, stdlib
  only); every other experiment is a specified plan.
- The independent judge labels cover a 120-case stratified sample, not the 500-case
  census, and have no human adjudication. Per-type rates carry wide intervals.
- Several leaderboard numbers in 12 are self-reported and use different judges;
  they are cited as a ladder, not as controlled comparisons.
- Papers were read at abstract level unless marked F in `papers-read.md`; five were
  read in full text.
