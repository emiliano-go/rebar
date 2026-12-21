# Shortlist reranker on saved LME rows: measured test

Follow-up to `research/testing/lme/cap-tsr/` (branch `research/cap-tsr-lme`,
commit `917d4c51`). Worktree `/data/agent-work/wt-test-lme-reranker`, branch
`research/tsr-reranker-lme`, base `917d4c51`. CPU only, numpy only; no model
server, no GPU, no LME test-time lookup, no scorer edit. Commands, exits and
environment are in [COMMANDS.md](COMMANDS.md); every table is regenerated from
the saved JSONs by `aggregate.py` into [tables.md](tables.md).

Question: certificate TSR reaches `r@25 .268` but `r@1 .066`. Does a second-stage
pairwise reranker over a shortlist (top-K by certificate TSR or rule prior)
improve the top of the ranking?

## Verdict

- **No under leave-one-type-out.** Across both shortlist sources (certificate
  TSR, rule prior), both label sets (strict EM, judge) and both pools (base,
  CAP), the trained reranker does not beat the ranker that built its shortlist.
  On the primary cell (base, EM, certificate shortlist, K=25) the generator is
  `r@1 .044 / r@10 .176 / r@25 .264`; the pairwise variants are `r@1 .034-.048`
  and `r@10 .134-.168`. `r@10` falls in every variant.
- **Where top-1 rises, the shuffled-label control rises too.** K=5 EM:
  `cross_raw_pair r@1 .078` vs generator `.044`, but `cross_raw_shuf` is also
  `.078`. Judge labels, certificate shortlist K=25: real `.130`, shuffled
  `.128`. Those gains are not label learning. The certificate-shuffled control
  at K=5 drops to `.050`, so the input certificate alignment (not the trained
  weights) produces the ordering.
- **The case-level heldout split is the one positive result.** Base/EM/
  certificate K=25: `cross_raw_pair r@1 .108 / r@10 .226` vs generator
  `.044 / .176`, shuffled `.034 / .132`. So a reranker helps when the test
  question's type is represented in training, and does not transfer to an
  unseen type (LOTO). Both protocols are reported; LOTO is the stricter one.
- **No calibration at the top.** Top-score decile top-1 precision for
  `cross_raw_pair` is `.04` at base rate `.64` (EM, K=25); the raw-feature model
  is `.02` at `.68`, the shuffled control `.00` at `.48`. Precision is flat
  across deciles (best bin `.12` at base `.76`).
- **Preference is available only under judge labels** (0 EM positives, 630
  judge positives in the pool). Judge, certificate K=25: `r@1 .200` vs
  generator `.067`, but shuffled `.167` and `r@10 .300` vs `.333`. No reliable
  preference gain.
- **A fixed label-free certificate-dominance score is the best EM top-1**
  (`.060` vs generator `.044`, K=25) but it loses `r@10` (`.172` vs `.176`) and
  is not calibrated. It is a heuristic, not a learned improvement.

## 1. Setup

Shortlist (stage 1): top-K per case by an out-of-fold score.

- `cert`: certificate-only listwise TSR, leave-one-type-out. Measured here
  `r@1 .044 / r@10 .176 / r@25 .264` on the base pool with EM labels. The
  earlier CAP/TSR report gives `.066 / .190 / .268` for the same family; the
  difference is the negative sampler (uniform here vs rule-prior-ordered there)
  and RNG order. Within-run comparisons (reranker vs its own generator) are the
  valid ones.
- `prior`: the rule-prior column, no training: `.032 / .070 / .100`, exactly
  the CAP/TSR `pool_summary` numbers.

Reranker (stage 2): RankNet (pairwise logistic loss, Adam, 300 epochs, L2 1e-3)
over shortlist rows. Features are the 22 pool features (raw variants) and/or
shortlist-relative cross features: stage-1 z-score, rank, top-1/top-3 flags,
margins to best/next/median, and for 14 core features the within-shortlist rank
percentile, z-score, distance to the shortlist maximum, is-max flag; plus
counts of members that dominate on authority/op_demand/agreement and stage-1
rank interactions. Standardization is fit on training rows only.

Variants: `stage1` (generator), `raw_pair`, `cross_pair`, `cross_raw_pair`,
`cross_raw_hard` (focused pairs: top-5 stage-1 negatives plus every negative
ranked above a positive), `cross_raw_shuf` (training labels permuted across
cases), `cross_raw_certshuf` (certificate columns permuted within case),
`label_free` (fixed certificate-dominance weights, no training).

`r@k` is over the full 500-case pool; an unreachable positive (outside the
shortlist) is never counted, so `r@k` is capped by the shortlist ceiling for
every k. Ceilings: certificate shortlist `.176 / .264 / .324` at K=10/25/50
(EM), `.238 / .334` at K=10/25 (judge); rule prior `.070 / .100` (EM),
`.320 / .368` (judge).

## 2. Main grid (LOTO, base pool, EM labels)

`r@1 / r@10 / r@25`; K=25 unless noted. Full grid for both shortlists, both
labels and the CAP pool is in [tables.md](tables.md).

| certificate shortlist | r@1 | r@10 | r@25 |
|---|---|---|---|
| stage 1 (generator) | 0.044 | 0.176 | 0.264 |
| raw_pair | 0.042 | 0.158 | 0.264 |
| cross_pair | 0.048 | 0.168 | 0.264 |
| cross_raw_pair | 0.042 | 0.166 | 0.264 |
| cross_raw_hard | 0.034 | 0.134 | 0.264 |
| cross_raw_shuf | 0.022 | 0.108 | 0.264 |
| cross_raw_certshuf | 0.030 | 0.154 | 0.264 |
| label_free | 0.060 | 0.172 | 0.264 |

K=5: generator `.044`, `cross_raw_pair .078`, shuffled `.078`, certificate
shuffled `.050`. K=50: `cross_raw_pair .056 / .156 / .260`, shuffled
`.038 / .106 / .170`. Rule prior, K=25: generator `.032 / .070 / .100`,
`cross_raw_pair .034 / .060 / .100`, shuffled `.036 / .070 / .100`.

Judge labels (certificate shortlist, K=25): generator `.036 / .238 / .334`,
`cross_raw_pair .130 / .252 / .334`, shuffled `.128 / .260 / .334`,
certificate shuffled `.114 / .246 / .334`. Rule prior, K=25: generator
`.202 / .320 / .368`, raw_pair `.200 / .308 / .368`, shuffled
`.194 / .326 / .368`.

CAP pool (EM, certificate shortlist): generator `.074 / .206 / .296`,
`cross_raw_pair .038 / .158 / .296`, shuffled `.056 / .170 / .296`.

## 3. Heldout (case-level md5 parity, both directions)

| run | variant | r@1 | r@10 | r@25 |
|---|---|---|---|---|
| base/EM/cert K=25 | generator | 0.044 | 0.176 | 0.264 |
| base/EM/cert K=25 | raw_pair | 0.078 | 0.230 | 0.264 |
| base/EM/cert K=25 | cross_pair | 0.098 | 0.224 | 0.264 |
| base/EM/cert K=25 | cross_raw_pair | 0.108 | 0.226 | 0.264 |
| base/EM/cert K=25 | cross_raw_shuf | 0.034 | 0.132 | 0.264 |
| base/EM/prior K=25 | cross_raw_pair | 0.048 | 0.070 | 0.100 |
| base/judge/cert K=25 | cross_raw_pair | 0.148 | 0.278 | 0.334 |
| base/judge/cert K=25 | cross_raw_shuf | 0.120 | 0.258 | 0.334 |
| cap/EM/cert K=25 | cross_raw_pair | 0.094 | 0.232 | 0.296 |
| cap/EM/cert K=25 | cross_raw_shuf | 0.056 | 0.130 | 0.296 |

The heldout split trains on a type mix, so it measures within-type transfer;
LOTO measures transfer to an unseen type. The two disagree on top-1, and that
disagreement is the main open point.

## 4. Preference

Preference has no strict-EM positive in either pool, so it is unmeasurable
under EM (the CAP/TSR report already found this). Under judge labels it has 630
positives over 30 cases. Certificate shortlist: generator `r@1 .067 / r@10
.333`; the reranker gets `r@1 .200 / r@10 .300` at K=25, the shuffled control
`.167 / .333`. The shortlist ceiling is `.367` at K=25. No reliable gain.

## 5. Residual

- Oracle retrieval: the LME oracle file contains only evidence sessions, so
  this measures selection given the right sessions, not end-to-end LME.
- Labels: strict answer match and the repo's deterministic conservative
  judge, not the official LLM judge. The CAP/TSR work measured 85.8% agreement
  (kappa .717) with an independent judge on 120 saved answers; judge-labelled
  numbers carry that error, strict-match numbers do not depend on the judge.
- The brief said "labels only for eval". A learned reranker has no training
  signal without labels, and the requested shuffled-label control presupposes
  supervised training, so this test follows the established CAP/TSR protocol:
  LOTO over saved oracle rows, labels never used as features, no test-answer
  lookup, scorer untouched. A label-free certificate-dominance arm is reported
  as well (`.060` EM r@1 at K=25). If the strict reading was intended, only
  that arm applies.
- Per-type LOTO n is 30-133. At 500 cases a `r@1` difference of ~2 cases is
  noise (SE ~.009 near `.05`, ~.02 near `.13`); `r@10` differences below ~.02
  are not interpretable, as the CAP/TSR report also noted.
- One methodological bug was found and fixed mid-run: for k > K, unreachable
  positives tied at the placeholder score were counted at their tie position.
  `ranks()` now ignores non-finite scores; every number here is from the rerun
  after the fix, and `r@k` for k > K equals the shortlist ceiling by
  construction.
- The reranker is a linear model over ~91 raw+cross features, not a neural
  cross-encoder; the negative result is about this family and this shortlist.
- The full-pool feature cache (`$TMPDIR/cap-tsr-cache/pool_{base,cap}.npz` and
  meta) is regenerable from `research/testing/lme/cap-tsr/poolgen.py` on the
  CAP/TSR branch and is not committed. This worktree was created from
  `917d4c51`, which already contains the CAP/TSR pool code.
