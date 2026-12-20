# Calibrate the judge against nuisance directions, audit the benchmark per channel

Status: synthesis of 3 papers.
Themes: evaluation methodology, judge calibration, contamination, leakage.

## Cross-paper findings

1. **Judge agreement can be shared bias.** `2611.00491` (VoirDire) argues that
   aggregating multiple LLM judges can reinforce shared sensitivity to verbosity,
   formatting or fluency, because observational scores cannot separate target
   quality from nuisance. It applies paired counterfactual interventions (deterministic
   transformations or LLM rewrites that vary one surface attribute while preserving
   the target), identifies nuisance-sensitive directions from paired score changes,
   attenuates them, and reweights aggregation. Over 12 datasets: MAE reduced by up
   to 26.8% on continuous scoring, accuracy improved by up to 5.3 points on binary
   and preference tasks. Theory: observational outputs alone cannot identify which
   shared direction is target-relevant; paired interventions provide the contrast.
2. **Benchmark contamination is three separate channels, not one label.**
   `2610.05830` separates training-time exposure, evaluation-time retrieval and
   pipeline/scaffold leakage, coded under a fail-closed rule. Across nine HAL
   configurations, 0 of 27 assessments were closed and incidents were confirmed in
   four. Behavioral evidence needs matched controls, symmetric leakage screening
   and a validated scorer: its +10.0-point file-localization gap had 95% intervals
   including zero and was reported as inconclusive, and the reproduction scorer
   failed its validation gate.
3. **Benchmark scores vary run to run.** `2607.02577` reports an 18.9-point spread
   across 23 repeats of the same LiveMCPBench setup, plus rubric drift and judge
   variance in LLM-judge benchmarks.

## Implication and candidate mechanism for Rebar

The local judge at 31.7% is not just "a weak judge"; it is an uncalibrated
instrument. Before using it to select mechanisms:

- **Calibration:** build paired variants of Rebar's own eval items (same content,
  different length/format/ordering), measure the judge's score shift on the
  nuisance dimension, and subtract/attenuate that direction. Report MAE and
  agreement with a small human-labeled set.
- **Contamination channels:** for each benchmark Rebar reports (LME, BFCL),
  record (i) whether the dataset was in training data, (ii) whether the harness
  can retrieve gold at run time, (iii) whether the scaffold leaks gold into the
  prompt. Fail closed: unknown is not clean.
- **Repeated runs:** report the spread, not only the mean.

Expected effect: no direct accuracy gain, but it changes which mechanisms survive
selection - at 23-32% absolute scores, a 5-point judge error can flip decisions.

## Experiments

See experiments.md: a paired-nuisance calibration set (200 items x 3 nuisance
dimensions) and a contamination ledger template.
