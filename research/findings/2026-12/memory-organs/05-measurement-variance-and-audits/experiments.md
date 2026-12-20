# Experiments - Measurement variance

## E1 (run in-house) - judge sensitivity on Rebar's own outputs

- Freeze 200 saved answers from one LongMemEval run (mixed types).
- Score each with 3 judges (local judge, and two strong API judges) under two
  rubrics (strict exact-match-style, and the current local rubric).
- Report: mean per judge, pairwise kappa, per-type deltas, and the spread.
- **Decision rule:** if the judge spread exceeds the effect of an organ under
  test, that organ cannot be promoted on judge score alone.

## E2 (run in-house) - EM/F1 vs judge decomposition

Take the existing run that produced EM 23.83 / F1 32.97 / judge 31.7:

- stratify each question by (EM correct?, judge correct?);
- manually inspect 30 items in the off-diagonal cells (judge correct, EM wrong)
  to classify partial credit vs leniency;
- report the per-type breakdown.

## E3 (run in-house) - evidence audit

For every question, log the packed context and check:

1. gold answer session/turn present? (coverage)
2. all turns needed for the path present? (path coverage, requires annotation on
   a 50-item sample)
3. accuracy conditional on coverage (utilization).

This reproduces the coverage/utilization split of finding 10 on Rebar itself.

## E4 (run in-house) - empty-history control

Run LongMemEval with an empty memory and with shuffled memory for 100 items.
Report the accuracy. If it is far above chance, the benchmark's questions carry
guessable priors, and internal comparisons should weight or stratify by this.

## E5 (plan) - intrinsic store checks

After each ingestion step in a synthetic multi-session stream, inspect the store
directly: is the current value present, is the old value marked superseded, is
the source recorded? (FEB-30 protocol, 2610.22209). This catches "reader
compensated for broken memory" before it becomes a fake gain.
