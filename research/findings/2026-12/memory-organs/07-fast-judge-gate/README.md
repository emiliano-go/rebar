# 07 - Fast yes/no judgments are the gate; the LLM should plan, not judge every item

- **Date:** 2026-12-19
- **Confidence:** high on the division of labor; medium on Rebar's ability to train a judge
- **Promise for Rebar:** high if a small judge head can live in the 3.08M transformer

## Claim

Most memory work is not generation. It is a large number of small, independent
yes/no judgments about records: is this record needed for this reply, is it still
current, does it satisfy this information need, is it redundant with another
candidate. A small decision model can answer these in parallel, cheaply and
calibrated, while the LLM does the few open-ended things: writing search queries,
naming needs, composing the answer. Systems built this way beat systems that ask
an LLM to make every judgment or that organize memory at write time with the same
model. When the gate decides among N candidates, its false-alarm rate must be
analyzed as a multiple-testing problem, because a threshold tuned at small N does
not hold at large N.

## Cross-paper evidence

1. **Judging belongs to System 1 (2609.36059, Mnemon).** A decision model (Jev)
   makes judgments; an LLM plans searches and composes. On the same records Jev
   separates gold evidence with **AUC 0.942** vs **0.900** and **0.853** for two
   LLMs, and is **3-11x faster**. Mnemon is **7.3 points** more accurate than a
   concurrent system that uses the same decision model to organize memory at
   write time. Judgments on one state form a wave and are batched in parallel;
   time grows with the number of waves, not judgments.

2. **The multiple-testing problem of proactive recall (2610.34507).** On
   streaming LongMemEval replays, a similarity threshold tuned to 5% false alarms
   at N=8 reaches **84-100%** false alarms at N=2048, across embedding models and
   cue types; LoCoMo (N up to 256) shows the same growth. The paper proves the
   per-item false-positive rate is about `-ln(1-alpha)/N`, so the gate's hit rate
   is pinned to the far left of the single-comparison ROC. Under a global
   threshold, replayed hit rates stay within **0.3 points** of the bound for
   heterogeneous cues, and hit rates carry from half the questions to the other
   half within **6.0 points**. At matched false alarms the deployed score (per-cue
   normalization + normalized lexical channel) recalls **14-26 points** more than
   raw cosine. A cue-swap conformal gate keeps false alarms at **3-6%** on
   LongMemEval at the hit rate of a label-tuned threshold.

3. **A 1.7B set judge is enough to reach a better accuracy frontier (2611.40954,
   VERNIER).** The joint scorer runs in 45-54 ms per query at 7.25 GB, and the
   knapsack in 0.22 ms CPU. It beats a pointwise reranker of the same family by
   2.6 points on LongMemEval-S average while using fewer prompt tokens.

4. **Authority is a rank-normalized predicate, not a score (2609.37474).** A gate
   that decides admissibility must be non-compensatory; rank normalization is
   scale-invariant while a fixed penalty is not (see finding 01).

## Recurring mechanism

- A fixed, small predicate vocabulary (needed? current? satisfies need?
  redundant? conflicting?).
- A fast scorer that returns a calibrated probability per predicate per
  candidate, batched.
- Explicit rules and budgets that turn probabilities into actions (page, expand,
  drop, show), with a threshold chosen against a false-alarm target computed at
  the actual store size.
- The LLM only for open-ended generation and planning.

## Contradictions and failure modes

- Calibration drift: a judge trained at one N or one embedding may not transfer
  (the 84-100% false-alarm growth is the failure mode).
- Decision-model judges are only as good as their predicate definitions; the
  "explicit criteria" assumption is doing real work.
- Learned judges cost training data and can overfit to benchmark phrasing; the
  synthetic training set (537 dialogues in VERNIER) is a domain choice.
- If the judge is the same model as the generator, independence is lost.

## Applicability to Rebar

Rebar's 3.08M byte-level transformer is small, which makes it a natural
System-1 judge rather than a generator. Options in order of cost:

1. **Rules-only judge:** deterministic predicates over metadata (recency,
   source, supersession, lexical overlap, date match, entity match) combined
   with a calibrated logistic score. No training.
2. **Tiny learned judge:** a head on the existing transformer (or a 2-layer
   classifier over frozen byte embeddings) trained on synthetic yes/no pairs
   generated from the record store (needed / not; current / superseded;
   duplicate / complementary). Rebar already has a byte-level encoder.
3. **Conformal wrapper:** maintain a reference pool of scores per cue and
   calibrate the threshold by rank among references, with an explicit
   false-alarm target. This is the finite-sample guarantee from 2610.34507 and
   needs no training.
4. **Gate organ contract:** `judge(candidate, predicate, state) -> p`;
   `gate(candidates, target_fa, budget) -> admitted subset + decisions`. Rules
   downstream consume only decisions, never raw scores, so they stay auditable.

## Expected gain and risk

- **Expected gain:** allows a much wider candidate pool per query at the same
  latency, which directly attacks the coverage bottleneck in finding 10. If
  Rebar's current bottleneck is recall (likely given EM 23.83 on LongMemEval),
  widening the pool while keeping precision is the highest-leverage move.
- **Risk:** a mis-calibrated gate floods the context with plausible-but-stale
  items, which is worse than missing them (finding 01). Always pair with
  authority filtering and a budget.
- **Test today:** the conformal wrapper and the rules-only judge are
  implementable and measurable without training; the learned judge is a later
  step.
