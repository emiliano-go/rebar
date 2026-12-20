# Answer selection is a tiny ranker over weak signals

## Claim

Once a pool of candidate answers exists, selection is a small ranking problem
over heterogeneous weak signals - frequency, semantic centrality, trace
consistency, judge verdict - and a learned combination beats any single signal.
But selection cannot create an answer the reader never produced: when the
reader abstains on the relevant chunk, no ranker helps. The order of work is
therefore candidate supply first (make the correct answer present), then
selection (make it win).

## Mechanism

- Candidate supply and selection are separable: a correct answer is often
  already in the pool while the system reports a wrong one. Combining answer
  frequency with the judge's verdict changed only the final selection rule and
  raised accuracy 63.82 -> 70.82-70.95 (2608.25937).
- Judge reliability is not a fixed trait: it varies with task, generator and
  how rare the correct answer is, so a judge score should be one feature, not
  the decision.
- A lightweight LambdaRank over five features (answer frequency, semantic
  centrality, reasoning-trace consistency) beats majority voting at equal
  budget (RISC).
- Semantic clustering of traces before calling a critic cuts 47% of tokens at
  equal or better accuracy (VecCISC): equivalence is a cheap pre-filter for
  selection.
- A negative result bounds the payoff: on NaturalQuestions, TriviaQA and
  HotpotQA, no content-based ranker reliably beat taking the first non-empty
  answer. The reason was reader abstention on chunks without the answer, not
  answer position (ChunkRank).
- Lowest-entropy selection is a strong rule until a misleading passage makes
  the model confidently wrong; then it is anti-correlated with correctness
  (LODESTAR).
- Calibrated answer selection (answer vs abstain) is a separate policy:
  coverage 20.2 -> 30.9 with error 23.0 -> 14.5 on TriviaQA, but still worse
  than always abstaining on NQ-Open (2610.13821).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2608.25937 | Frequency + judge selection: 63.82% -> 70.82-70.95% on 81,390 replayed candidate pools from 16,278 questions. |
| 2606.05054 RISC | Five-feature LambdaRank gives a better accuracy-efficiency trade-off than self-consistency across three datasets and budgets. |
| 2605.08070 VecCISC | 47% token reduction while maintaining or exceeding confidence-informed self-consistency. |
| 2609.29828 ChunkRank | No content ranker reliably beats first non-empty answer on NQ, TriviaQA, HotpotQA with extractive and generative readers. |
| 2608.11922 LODESTAR | Entropy selection F1 .4769 -> .5148; misleading passages invert the signal; polarizer .5339. |
| 2610.13821 | TriviaQA 20.2 -> 30.9 coverage, 23.0 -> 14.5 error; NQ-Open below always-abstain. |
| 2606.15972 BASE | Formalize one base answer and edit the rest: ~5x fewer autoformalizer calls at K=8 for Lean-checked selection. |

## Recurring pattern and effect sizes

- Selection-only changes: +7 points (2608.25937), with the correct answer often
  already present.
- Equivalence pre-filter: -47% tokens (VecCISC).
- Negative control: 0 points for rankers when the reader abstains (ChunkRank).
- Entropy selection: +3.8 F1 in the easy case, negative under misleading
  evidence.

## Contradictions and limits

- The +7 selection gain depends on a pool that already contains correct
  answers; it does not transfer to a pool that lacks them.
- Judge-as-feature can amplify judge bias; the multi-trial findings in 07
  apply.
- RISC and VecCISC are evaluated on reasoning benchmarks, not memory QA.
- ChunkRank's negative result is for single-hop QA; multi-session aggregation
  may reward different features.

## Transfer to Rebar

**Organ:** a `select` head in the consumer, scoring candidates with a handful of
features that Rebar already computes: source-agreement count (how many
independent records give this value), type match to the question demand,
verification status, retrieval rank, evidence grounding, and a conflict flag.
Train it as a listwise ranker on CPU from saved rows with the independent judge
as labels (120 cases first, then larger local judge sets), with leave-one-type
out validation.

**Expected effect:** Rebar's local judge is precise but conservative (recall
.729); a ranker over features could recover some of the 16 judge-yes/proxy-no
cases without lowering precision. Modest: +2 to +4 points, not a breakthrough.

**Risks:** 120 labels is small; a 5-feature linear ranker is the limit. If
reader abstention dominates (no candidate contains the answer), selection
work is wasted and the supply path in findings 01/04 matters more.
