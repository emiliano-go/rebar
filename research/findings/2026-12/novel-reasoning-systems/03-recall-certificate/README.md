# 03 - A recall certificate for the candidate pool, not a recall estimate

**Claim.** A pool's gold recall cannot be certified from the pool alone: Lincoln-Petersen
needs the number of shared misses, and that number is exactly what the pool cannot observe.
A small uniform audit identifies it, and the sign of `a*d - b*c` then says whether the
pool-only estimate was optimistic or conservative. The audit is the certificate; the
estimator is not.

**Confidence.** High for the algebra and the simulation, medium for the audit-size
recommendation (simulation only, no real pool with known gold).

## Novelty versus prior work

The closest work is the NER recall audit ([2612.25443](https://arxiv.org/abs/2612.25443)):
it proves classical capture-recapture fails in deployment through false-positive singletons
(inflating) and shared misses (deflating), that no output-only method can correct the second,
and it proposes representative sentence sampling instead. Here the same conclusion is reached
for a *reasoning candidate pool* and extended in three ways: (i) the bias direction is tied to
one measurable determinant, (ii) the bias is swept by a single detectability-dispersion
parameter so the failure is not an anecdote, and (iii) the audit is scored both on the size
estimate and on whether it recovers the *sign*.

Related: Recall Is Not Enough ([2607.00725](https://arxiv.org/abs/2607.00725)) separates
retrieved-set recall from reader-context recall; Evidence Interfaces
([2607.17108](https://arxiv.org/abs/2607.17108)) shows top-k scores hide support-chain loss;
the abstention benchmark ([2610.28340](https://arxiv.org/abs/2610.28340)) measures when
retrieval makes models *worse* at abstaining.

## Mechanism

Two views capture gold items from a universe of size `N`:

```
a both, b only view 1, c only view 2, d neither,   N = a+b+c+d
LP = (a+b)(a+c)/a
```

`d` is unobservable. Audit a uniform fraction `q` of the universe and count `X` shared misses:
`d_hat = X/q` is design-unbiased, with a Wilson-type count interval. Then:

- `N_hat = a+b+c+d_hat`, and pool recall `= (a+b+c)/N_hat`.
- The sign test `a*d_hat >= b*c` is computable only after the audit, and it tells you whether
  the pool-only LP was optimistic (`ad < bc`) or conservative (`ad >= bc`).

Decision rule: keep auditing until the sign is certified or the interval on `N` excludes the
recall target. (The interval is implemented and its coverage measured; the adaptive scheduler
is specified, not implemented.)

## Evidence

- Rust: `research/prototypes/reasoning/recall-cert` - 5 tests pass, `results/bench.md`.
  Simulation with `N = 2000`, 300 replicates, `beta1 = beta2 = -0.4`, where
  `P(capture by view j | item) = sigmoid(alpha*u + beta_j)` and `u ~ Uniform(-1,1)`.
  `alpha` is detectability dispersion: `alpha = 0` is the homogeneous independent world.

  | alpha | q | LP bias | audit bias | coverage | sign accuracy | sign accuracy if d=0 assumed |
  |---|---|---|---|---|---|---|
  | 0.0 | 0.05 | +2.6 | -2.1 | .950 | .643 | .500 |
  | 0.5 | 0.05 | -53.2 | +1.0 | .943 | .730 | .180 |
  | 1.0 | 0.05 | -191.4 | +2.8 | .950 | .960 | .000 |
  | 2.0 | 0.05 | -480.4 | -10.1 | .943 | 1.000 | .000 |
  | 4.0 | 0.05 | -769.3 | -1.4 | .960 | 1.000 | .000 |

  At `alpha = 4` the pool-only estimate is 38% below the truth, so a reported recall of, say,
  0.60 would really be about 0.37. Assuming `d = 0` (the only pool-only option) gets the sign
  wrong in essentially every non-trivial case. Audit fraction matters: at `alpha = 1`,
  sign accuracy is .737 at `q = .01`, .960 at `q = .05`, .997 at `q = .20`.
- Lean 4: `lp_bias`, `lp_bias_strict`, `lp_overestimates` (see finding 02).

## Falsifiable predictions

1. On a real Rebar pool with heterogeneous views (fused, PPR, docs), LP-based recall is
   optimistic, and the optimism grows with view heterogeneity. Falsified if the audited `d_hat`
   gives `ad_hat >= bc` on most pools.
2. An audit fraction of 5% is enough to get the sign right at least 9 times in 10 when
   `alpha >= 1`; 1% is not (measured .737 at `alpha = 1`).
3. The audit's size estimate is unbiased at every `alpha`, while LP's bias is monotone in
   `alpha` - the audit's error should not trend with heterogeneity.
4. Recall reports without an audit will disagree with an audited recall by more than the
   reported confidence interval, in the optimistic direction.

## Expected effects on Rebar

- LME EM: no direct gain; this changes what a recall number *means*. It protects against
  spending on a ranker over a pool that is already capped (the sibling finding 13 in
  `breakthrough-lme`).
- BFCL: no direct gain; tool-set completeness ([2610.41905](https://arxiv.org/abs/2610.41905))
  is the same problem (a required set is missed entirely) and the audit transfers.
- Measurement: the main effect - a recall claim becomes an interval plus a sign, and the
  decision "expand the pool or rank it" becomes justified.

## Risks

- The audit frame must be uniform over the universe. If the frame is the pool itself, it
  cannot find items no view proposed, which is the entire bias.
- Capture probabilities are correlated within an item by construction here; the Wilson
  interval is for `X ~ Bin(d, q)` and was checked at 94-97% coverage in this simulation, not
  proved.
- The simulation uses two views; Rebar has more, and the pairwise sign test can disagree
  across pairs.
- No real pool with known gold was available in this run.

## Sources

- https://arxiv.org/abs/2612.25443, https://arxiv.org/abs/2607.00725,
  https://arxiv.org/abs/2607.17108, https://arxiv.org/abs/2610.28340
