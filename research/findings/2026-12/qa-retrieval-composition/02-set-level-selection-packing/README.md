# Select evidence as a set, then pack it under a budget

## Claim

Pointwise relevance is the wrong decision variable for long-term memory QA.
Deciding what the reader sees is a set-level problem: turns compete for a
fixed budget, can be redundant with each other, and can only support an answer
together. Single-pass joint scoring over the candidate pool plus an explicit
budgeted packing step outperforms fixed top-k at equal or lower token cost.

## Mechanism

1. Retrieve a moderate pool (Vernier: RRF top-80, Provence to 32).
2. Score all candidates jointly with cross-candidate interaction (bidirectional
   exchange over the pool, no autoregressive decoding) so early turns can see
   later distractors and updates.
3. Convert scores into admission probabilities with a calibrated threshold
   derived from expected utility: E[u] = p(R+D) - D, so keep iff p > tau = D/(R+D).
4. Pack with an exact budgeted knapsack (Vernier: 0.22 ms CPU DP) rather than
   greedy top-k; keep a fallback minimum (k_min=2) so the reader can still
   abstain after seeing local context.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2611.40954 Vernier | Set head vs causal-only: All-Gold EM 86.6 -> 92.6 (LME-S), 79.8 -> 86.0 (LME-M); ~12x smaller order-reversal shift (+0.22/+0.21 vs +2.76/+2.34). Removing the cutoff (tau=0) doubles context and costs 2.0-2.5 pp. Exact DP beats score-greedy by +3.08 pp All-Gold EM on saturated UtilMem. LME-M +2.76 pp over Rerank-TopK at 50-57% fewer tokens (Holm p<=0.014). |
| 2611.10170 EviCover | Pointwise final top-10 ER .355 -> setwise .379 (+.024, CI [.009, .047]); 22/108 questions had a complete set among ranked candidates but lost it in top-10 selection. |
| 2610.23313 MemCompile | Complementary source scheduling, at fixed distinct-source count 9.988: gold recall 51.91 -> 80.84 (+28.93, CI [26.81, 31.14]). |
| 2411.06254 EviRerank | 2x2 factorial: adaptive evidence budgeting and summary cue each add; DL'19 .728 -> .735 (AEB) -> .739 (SA) -> .743 (both). |
| 2610.36991 SpectRAG | Token-budgeted, cluster-aware context selection; highest overall recall 91.8 on MultiHopRAG. |
| 2608.30508 UtilMem | Adding distractor sessions at recall=1.0 degrades NR from 100 to 47.4-57.2 at k=40 -> packing more is not free. |

## Recurring pattern and effect sizes

- Joint/structured selection over pointwise: +1 to +3 pp on answer metrics
  (Vernier +2.5-2.8 on LME, +3.08 DP vs greedy), and +2-29 pp on evidence recall
  depending on how much redundancy the pool has.
- The DP/threshold machinery is cheap (0.22 ms), so the cost is in the scorer
  and its supervision, not the packing.
- Diminishing returns after ~10 packed items in several papers; packing more
  under distractors actively hurts.

## Contradictions and limits

- The bidirectional head's token-matched accuracy gain is not significant after
  retuning tau (Vernier reports Holm p=1.0); its supported benefits are
  threshold stability, order robustness and All-Gold EM.
- Exact knapsack assumes additive utility; Vernier's QUBO probe found
  complementary/redundant pairs are separable at 97.3-98.8% AUROC, but
  validation chose beta=0, i.e. additive packing sufficed.
- Selectors are trained on synthetic data and may overfit the front-end's
  candidate distribution.

## Transfer to Rebar

**Organ:** a `set_selector` head over the existing retrieval pool (scores +
light features: rank, gap, length, session date, channel hits) with a
sufficiency head, followed by a knapsack packer.

**Expected LME effect:** largest on multi-session and temporal questions where
gold turns are scattered and near-duplicates compete; +2-5 pp if the head is
trained on QA-grounded synthetic dialogues with hard traps. On BFCL, a similar
selector could choose which schema/tool docs to expose, but the expected gain
is smaller (arguments are mostly generated, not selected).

**Risks:** tau miscalibration (fallback k_min mitigates), over-pruning when the
reader can use weak evidence, training-data leakage from LME-like generators.
