# 03 - TSR: Typed Selectability Ranker (the pool is useless without it)

## Claim

Manufacturing raises the pool to .464 exact recall (multi-session .564) but a
lexical/type prior selects it in the top 25 only .118 of the time. The missing
piece is not another generator: it is a ranker that reads the **certificate of
the program that produced the candidate** - operator type, operand authority,
operand count, view agreement, recomputation status - instead of the string's
similarity to the question. Type information must come from the operator, not
from the surface form: filtering by surface form cut the pool 3.2x and did not
improve r@25 at all.

## The wall it targets

- Pool recall .464 vs r@25 .118 (this scan's probe, 500 cases).
- Multi-session: pool .564, r@25 .083, current system EM .098.
- Sibling finding 06: a 5-feature listwise ranker beats any single signal, but
  its features are lexical/semantic; it does not have program provenance.
- Sibling finding 13: selection over an uncertified pool is capped.

## Mechanism

For each candidate value the executor already knows:
- `op`: SUM, DIFF, COUNT, LATEST, ORDER, DATE_DIFF, UNION, COPY, RENDER.
- `operands`: n atoms, their authority mix (user/assistant/derived), their
  session spread, their date spread.
- `support`: how many independent views produced the same value (span, ledger,
  program), and whether they agree.
- `check`: recomputation ok, unit consistent, residual obligations empty.
- `demand match`: the question's typed demands (count/sum/diff/latest/order/
  interval/list/preference/absence) against the operator's return type.

Score with a small listwise model (LambdaRank or a linear scorer over ~10
features), trained on saved rows with the independent judge as label and
leave-one-type-out validation. No LME training: the labels are the repo's own
judge sample.

Feature vector (first version, all cheap):
`op_demand_match, operand_authority, operand_count, session_spread,
date_spread, view_agreement, recompute_ok, residual_empty, type_form_match,
lexical_overlap, length_penalty`.

## Novelty versus specific prior work

| Prior | What it does | TSR adds |
|---|---|---|
| Finding 06 (answer selection head) | 5 weak signals, listwise ranker | features derived from **execution provenance**, and the measured failure of lexical priors on a manufactured pool |
| CAP (this scan, 02) | manufactures values with certificates | TSR is the consumer of the certificate; without it CAP's recall is inaccessible |
| Recall certificate (novel-reasoning 03) | audits pool size/bias | TSR is selection *given* a certified pool, not another certificate |
| RISC (2606.05054) | LambdaRank over frequency/centrality/trace | adds operator-demand type match and operand authority, which do not exist for text candidates |

## Expected LME effect

If TSR reaches r@10 .25-.35 (prediction in 01), and the emitted answer is the
top-1 candidate, EM on the manufactured subset is .25-.35; combined with the
existing extractive path it lifts overall EM by roughly **+5 to +9** (multi-
session and temporal carry most of it). If TSR stays at lexical-prior level
(.12), the whole manufacture route is worth at most +2 and should be abandoned.

## Falsifiable predictions

1. r@10 >= .25 on the oracle pool with leave-one-type-out training. Below .15,
   kill the route.
2. `op_demand_match` and `operand_authority` are the top two features by
   permutation importance. If lexical overlap dominates, TSR is finding 06
   again.
3. The ranker transfers across types: r@10 on multi-session when trained
   without multi-session >= .15. If it collapses to 0, the features are
   type-specific and the "typed" claim is false.
4. Calibration: top-1 precision at score decile 10 >= 2x the base rate.

## Prototype evidence

`frb.py` produces the pool and a rule prior: r@25 .118 with 1482 mean
candidates. `bind.py` shows that an authority filter is the strongest single
binding signal (.594 vs .281 pool recall). The ranker itself is specified, not
implemented - no labels were used in this session.

## Risks

- Only 120 independent-judge labels exist; a 10-feature ranker will overfit
  without leave-one-type-out and strong regularization.
- The judge is the label, and its error is correlated with answer style.
- If the pool's recall comes from long sentences rather than answer-shaped
  values, r@k cannot improve without a compressor.
