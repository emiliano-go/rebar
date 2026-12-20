# Experiments - Variance budget

## E1 (executed, CPU) - pooled vs question-clustered interval

Setup: 500 synthetic questions, 3 rollouts each, per-question success probability
drawn from a heterogeneous Beta(0.45, 1.1) (many near-zero, a few easy). Pooled
binomial 95% interval vs a 2,000-replicate bootstrap that resamples questions and
keeps all their rollouts.

Result: mean accuracy 0.281; pooled half-width 0.023; question-clustered
half-width 0.030 (pooled is 25% narrower, ratio 0.75).

Interpretation: when success is heterogeneous across questions, treating rollouts
as iid understates uncertainty for the benchmark-average target under question
resampling. The fixed-benchmark conditional target can go the other way; the point
is that the interval must name its target.

Decision rule: report the clustered interval for model comparisons and state
whether the claim is about this benchmark or a new one.

## E2 (executed, CPU) - judge correction

Same simulation, true accuracy 0.281, judge sensitivity 0.80 and specificity 0.90.
Observed pass rate 0.297; per-class correction (obs - (1 - spec)) / (sens - (1 - spec))
gives 0.281, exactly the true value in expectation.

Decision rule: a raw judge number is not a score; report the corrected value with
an interval that includes the uncertainty in sensitivity and specificity.

## E3 (plan) - power table for Rebar

For n items in {100, 200, 400, 1,000} and paired discordance rates in
{0.05, 0.10, 0.20, 0.30}, compute the 80%-power minimum detectable effect for a
paired McNemar test at alpha 0.05. Publish the table next to BFCL's 400-case subset
so that "2 points" is known to be inside or outside the noise floor before a run.
