# 01 - Conformalized Escalation Gain (CEG)

**One line.** Route a cascade on a distribution-free *lower* bound for the signed
gain of escalation, not on small-model uncertainty, and get a finite-sample regret
statement for the routing decision itself.

## The gap

Routers now optimize the right object: signed rescue minus harm
(`2609.07786`), value of information of a probe (`2612.21516`), calibrated error
probability (`2605.18796`). The guarantees certify something else: the accepted
answer's accuracy (`2607.25018`), stage-wise accepted-error risk
(`2611.11114`), or trace validity (`2610.20668`). No prior work we found gives a
finite-sample, assumption-light lower confidence bound on the realized gain
`G = quality(large) - quality(small)` and uses its sign as the escalation rule
with a regret guarantee. CEG is that object.

## Mechanism

1. Fit a gain predictor `g(x)` on paired data (both models run) from small-model
   output statistics only, so deployment needs no large-model call to score.
2. On a held-out calibration set of `n` paired requests compute one-sided
   conformity scores `R_i = (g(x_i) - G_i)_+` and the conformal quantile
   `q = R_(ceil((n+1)(1-alpha)))`.
3. At test time the certified lower bound is `L(x) = g(x) - q`.
4. Escalate iff `L(x) >= m` (default `m = 0`; cost-aware `m = c` in quality units).

Under exchangeability of calibration and test requests, `P(G >= L) >= 1 - alpha`.
Writing `B` for the range of the gain, the realized expected gain of the policy
satisfies `E[G] >= E[L * 1{escalate}] - 2 alpha B` (finite-sample, no
distributional assumption beyond exchangeability). With the margin
`m = 2 alpha B / pi` where `pi = P(escalate)`, the certified policy has
`E[G] >= 0`. Both statements are proved in
`research/proofs/eval/EvalProofs/Cascade.lean` as finite weighted-sum lemmas; the
exchangeability-to-expectation step is stated as an explicit hypothesis.

## Novelty relative to prior work

- vs `2607.25018` (Conformal Cascade): they guarantee final-answer coverage; CEG
  guarantees a bound on the *decision's* payoff, including the harm direction.
- vs `2611.11114` (CompCRC): they allocate a risk budget across stages; CEG has
  no risk budget to allocate - it is a one-shot lower bound on a signed gain.
- vs `2612.21516` (Glance) and `2609.07786` (SRR): both optimize signed gain or
  VoI but report no finite-sample guarantee; CEG adds one and shows the margin
  needed for nonnegative expected gain.
- vs `2612.25066` (assurance correction): they correct a judge's pass rate; CEG
  corrects a *difference* of two systems' qualities and routes on it.

## Falsifiable predictions

- **P1 (coverage).** On held-out paired rows, the fraction with `G >= L` is
  `>= 1 - alpha` within a bootstrap CI, for every alpha in {.05,.1,.2}, and is
  near-nominal rather than conservative for continuous gains.
- **P2 (regret).** At a fixed escalation budget, CEG's mean realized gain is at
  least that of an uncertainty router when the gain predictor is noisy and the
  gain distribution is heavy-tailed, and its worst-decile gain is strictly
  higher.
- **P3 (harm).** On a harm-heavy synthetic population (large model often breaks a
  correct small answer), CEG escalates fewer negative-gain items than a
  confidence router at the same escalation rate.
- **P4 (margin).** The measured mean gain crosses zero near the predicted margin
  `2 alpha B / pi`; below it the policy can lose money, above it cannot in
  expectation.

## Expected measurement quality and cost

Marginal (not conditional) coverage, so an item with a very unusual gain can be
uncovered; the guarantee is over draws. With `n = 500` calibration rows the
quantile resolution is about `1/500` in probability, and the bound width is
`O(1/sqrt(n))` under a positive-density assumption at the quantile. Large-model
calls during deployment: zero extra beyond escalation itself; calibration costs
`n` paired calls once. The method is strictly cheaper than always probing the
large model (Glance) when the probe is expensive.

## Risks

- Exchangeability is violated by domain shift or by per-question clustering;
  group-conformal (calibrate per category) is the honest fallback.
- A weak gain predictor does not break coverage but makes `L` uninformative
  (escalation rate near 0 or 1).
- `B` must be a real bound on the quality scale; an unbounded gain voids the
  regret constant.
- Calibration and test must share the same judge/instrument, or `G` is not the
  same random variable.

## Measured (prototype, synthetic; `cargo run --release --bin bench`)

2,000 calibration + 2,000 test rows, 0/1 correctness, gain in {-1,0,1}.

| regime | alpha | escalated | mean gain | gain per escalated | coverage |
|---|---|---|---|---|---|
| Helpful | .05 | 0.0% | .000 | - | .941 |
| Helpful | .10 | 4.5% | .011 | .236 | .895 |
| Helpful | .20 | 20.8% | .056 | .270 | .799 |
| Helpful | .30 | 36.9% | .107 | .290 | .704 |
| HarmHeavy | .05 | 0.0% | .000 | - | .951 |
| HarmHeavy | .10 | 0.0% | .000 | - | .905 |
| HarmHeavy | .20 | 0.0% | .000 | - | .817 |
| HarmHeavy | .30 | 12.4% | .049 | .394 | .719 |

Coverage at alpha=.1 over 20 seeds: mean .902, min .877 (nominal .900; the
guarantee is on average over calibration and test, so per-seed dips are
expected).

Reading. Coverage is close to nominal. In the HarmHeavy regime CEG escalates
nothing at small alpha, while the fitted point-gain router reaches mean gain
.120 against an oracle .119 - the point router is already near-optimal there, so
CEG's measured value is the certificate and the harm-avoidance at matched
escalation rate (it beats matched random escalation, which inherits the negative
population mean), not a higher mean. This is a negative result for the "CEG
beats a good point router" prediction: the conformal correction costs most of
the available gain at small alpha.
