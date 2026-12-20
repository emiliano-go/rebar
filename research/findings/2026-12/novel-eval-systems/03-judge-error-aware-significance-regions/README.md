# 03 - Judge-Error-Aware Significance Regions (JEASR)

**One line.** A leaderboard comparison should emit a three-way verdict -
Guaranteed, Undetermined, Impossible - computed over both the unknown paired
overlap and the unknown judge error, with a witness for each verdict.

## The gap

The Six-Item Rule (`W7250273052`) shows reported accuracies leave the paired
overlap unknown, and exact McNemar p-values are monotone in it, giving sharp
verdicts and a floor of six net wins at `.05`. Resolution diagnostics
(`W7162802310`) show many displayed rankings are underpowered. Both assume the
labels are true. `2612.25066` shows they are not: judge error biases the rate and
widens the interval, moving a deployment decision in its worked example. No prior
work we found computes the significance region over *both* axes, or says which
axis (more items vs better judge) is the binding constraint.

## Mechanism

Inputs: item count `n`; either per-item judge pass/fail for two systems or only
reported accuracies; a judge calibration confusion table with counts
`(TP, FN, TN, FP)`.

1. From the calibration table compute Clopper-Pearson bounds on sensitivity `se`
   and specificity `sp`; set `e = max(1 - se_lo, 1 - sp_lo)`.
2. Each observed label can differ from the truth; with at most a fraction `e`
   wrong per class, the true discordant counts satisfy
   `B in [b - 2 e n, b + 2 e n]`, `C in [c - 2 e n, c + 2 e n]` (and the
   symmetric bound for the other class). This is a worst-case bound, deliberately
   conservative, and is sharp only if an adversary may flip any item.
3. For every compatible `(B, C)` compute the exact two-sided McNemar p-value (a
   binomial tail). Monotonicity in `B - C` gives `p_min` and `p_max` by evaluating
   the extremes.
4. Verdict: **Guaranteed** if `p_max <= alpha`; **Impossible** if `p_min > alpha`;
   **Undetermined** otherwise. Each verdict ships a witness table.
5. Attribute the bottleneck: the item axis is binding if the verdict would be
   Guaranteed at `e = 0`; otherwise the judge axis is binding, and the reported
   minimum additional net wins is `ceil(2 e n + 5)` at `.05`.

## Novelty relative to prior work

- vs `W7250273052`: they solve the overlap axis exactly; JEASR adds the judge
  error axis and a bottleneck attribution.
- vs `2612.25066`: they produce a corrected point estimate and CI; JEASR produces
  a decision region and a witness.
- vs `W7162802310`: power diagnostics assume a fixed label source; JEASR shows
  judge error can dominate item count.
- vs `2609.12002` / `2612.28080`: they estimate judge error; JEASR propagates it
  into a ranking decision.

## Falsifiable predictions

- **P1 (domination).** At `n = 300` and `e = .05`, most observed differences of
  2-3 points are Undetermined even when the Six-Item Rule says Guaranteed at
  `e = 0`; the minimum net wins needed grows roughly as `2 e n`.
- **P2 (crossover).** With a true per-item net effect `delta` and judge error
  bound `e`, the effective net wins grow as `(delta - 2e) n`: if `delta <= 2e`
  no number of items resolves the comparison, and if `delta > 2e` the required
  sample is `n* ~ 6/(delta - 2e)`. (Revised after measurement: the earlier
  `n* ~ 1/e^2` guess was wrong because the bound penalizes net wins linearly,
  not the variance of the p-value.)
- **P3 (honesty).** On synthetic paired tables with known truth and a known
  judge confusion matrix, the true p-value lies inside `[p_min, p_max]` in
  100% of draws, while the naive (error-free) p-value falls outside in a large
  fraction when `e > 0`.
- **P4 (leaderboard).** Recomputing adjacent pairs from a public leaderboard with
  a plausible judge error rate changes at least one Guaranteed verdict to
  Undetermined.

## Expected measurement quality and cost

The region is sharp given the worst-case label-error model, but that model is
conservative: it allows an adversary to flip any item, whereas judge errors are
correlated with difficulty and class. The region will therefore under-claim
significance. That is the intended direction for a certificate. Cost is
`O(n)` plus a binomial tail; no model calls.

## Risks

- Exchangeability of the calibration sample with the benchmark items is
  required; a judge calibrated on easy items is optimistic on hard ones.
- The `2 e n` bound ignores that flips must preserve the total positive count
  implied by the judge's confusion matrix; sharper bounds need a per-class
  assignment LP.
- Clopper-Pearson is conservative at small calibration sizes, which can make
  every verdict Undetermined.

## Measured (prototype, synthetic; `cargo run --release --bin bench`)

| observed (b,c) | flips | p_min | p_max | verdict | true p |
|---|---|---|---|---|---|
| (10,2) | 0 | .0386 | .0386 | Guaranteed | .0386 |
| (10,2) | 8 | 0 | 1 | Undetermined | .0386 |
| (30,10) | 10 | 0 | 1 | Undetermined | .0022 |
| (6,0) | 5 | .001 | 1 | Undetermined | .0313 |

200 synthetic benchmarks (n=300, judge sensitivity .85, specificity .90,
400-item calibration): error bound `e = .207`, flip budget 125, verdicts
Guaranteed 0 / Undetermined 200 / Impossible 0, with 28 comparisons downgraded
from Guaranteed, and 286 observed net wins required for a Guaranteed verdict.

Reading. At realistic judge error the label-error axis dominates completely:
even a comparison with true p = .002 is Undetermined. The six-item floor is a
*necessary* condition, not a sufficient one - at n=100, b=53, c=47 (six net
wins) the exact p is about .76. The verdict region is honest but, with a
conservative worst-case flip model, close to vacuous unless the judge is much
better than 85% sensitive.
