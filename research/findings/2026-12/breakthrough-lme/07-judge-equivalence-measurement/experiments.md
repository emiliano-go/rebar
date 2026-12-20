# Experiments

## Executed audit: what is inside the judge-yes / EM-no gap?

**Purpose.** Check whether the independent judge's leniency is mostly paraphrase
(which a canonicalizing scorer would capture) or something else (which it would
not).

**Data.** 29 rows of `research/lme_llm_judge/per_case_pass1.csv` with
`indep_label=yes` and `em=0`.

**Method.** Normalize to lowercase alphanumerics. Category order: gold/pred
containment (one is a substring of the other); else shared numeric token; else
token F1 >= .5; else other.

**Results.** containment 10; number overlap 2; F1 >= .5 1; other 16.

**Reading.** Only 13 of 29 are explained by surface equivalence. The judge
accepts 16 answers that share little lexically with the gold - plausibly partial
answers, related facts, or judge leniency. A T2 canonical scorer would recover
at most the 13; the remaining 16 need either a stricter judge or human audit.

**Limits.** One judge, no human labels, small n.

## Prototype: three-tier scorer with bidirectional judge

**Purpose.** Build the T1/T2/T3 instrument described in the README and measure
its agreement with human spot checks.

**Design.**

1. T1: lowercase, strip articles and punctuation, collapse whitespace.
2. T2: normalize dates (ISO, month-name, `MM/DD`), number words, units
   (day/week/hour, $/USD), list separators; then accept exact, containment, or
   numeric agreement with unit conversion.
3. T3: for residuals only, ask the judge twice with reversed anchors and
   average; repeat 3 times; labels yes/no/uncertain.
4. Human spot check: 50 residuals, blinded, one annotator.

**Metrics.** Share of pairs resolved at each tier; agreement with human labels
per tier; judge flip rate; kappa between the two anchor directions.

**Controls.** Same answers, same order; anchor directions balanced; a subset
scored by EM only.

**Leakage.** The T2 normalizers are written from the gold/answer forms in a
development half and evaluated on the other half.

**Falsifiable prediction.** T1+T2 resolve at least 40% of judge-yes/EM-no pairs
with >= 90% human agreement, and bidirectional averaging reduces the flip rate
below 10%. If T2 resolves under 20%, the judge gap is mostly not equivalence
and Rebar should report the independent judge as the primary instrument with an
uncertain band.
