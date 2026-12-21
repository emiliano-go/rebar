# Pre-registration - judge calibration (local lexical vs independent LLM)

Written before the confirmatory run, after the Dynamic Engram attempt reported
a negative (see `../dyn-engram/PRE-REGISTRATION.md`). Worktree
`/data/agent-work/wt-memory-next`. CPU only, saved rows only.

## Question

The local lexical judge and the independent LLM judge disagree by 21 points in
the headline (`.357` vs `.566`). How much of that is judge disagreement, how
much is tier aggregation, how much is row-set composition? Is the local judge
calibratable from cheap features, and what is the corrected estimate of LME
answer accuracy?

## Data

- Paired rows: `research/lme_llm_judge/results_pass1.json` - 120 stratified rows
  (113 answerable), each with `local_label` (conservative proxy) and
  `indep_label` (independent LLM judge, official prompt).
- Tiered E: JAME's T0/T1 from `tool_system/lme_equivalence_tiers.py`, T2 when
  the independent judge says yes; E = fraction T0/T1/T2 (JAME reports 64/113).
- Full sets, local judge only: `/data/agent-work/lme-semantic-results/sem-final.json`
  (the shipped arm, 168/470) and `research/lme_llm_judge/qa_bench_main_full_local.json`
  (the run the 120 rows were drawn from, 149/470).

## Analyses

1. **Same-row comparison.** Local binary, independent binary and tiered E on
   the same 113 rows, with Wilson 95% intervals, Cohen's kappa and the exact
   McNemar test.
2. **Gap decomposition.** `.5664 - .3574 = .2090` split into
   judge disagreement (`.5221 - .3894`), tier aggregation (`.5664 - .5221`)
   and row-set composition (`.3894 - .3574`). The first component gets a
   bootstrap interval over rows.
3. **Error profile.** Against the independent label as reference: sensitivity,
   specificity, PPV, NPV of a local yes, with Wilson intervals, overall and per
   type.
4. **Calibration candidates.** 5-fold CV stratified by type, seed 0, on the
   113 rows; the threshold is chosen inside each training fold only:
   - C0: local label (baseline).
   - C1: `local OR f1 >= tau`, tau in {.05,.10,...,.90}, picked by training
     accuracy (ties to the smallest tau).
   - C2: logistic regression on [f1, em] (L2 = 1.0, threshold .5).
   Secondary: leave-one-type-out for C1 and C2. Paired bootstrap (2000 draws)
   over out-of-fold predictions for the difference to C0.
5. **Corrected estimate.** Rogan-Gladen on each full set:
   `theta = (p_obs - fpr) / (tpr - fpr)`, with tpr/fpr from the 113 paired rows
   and a bootstrap interval (rows for tpr/fpr, rows for p_obs). Transport of the
   error rates from the 120-row sample to the full set is an assumption, stated
   as such.

## Gates

- **G1 same-row gap.** Independent minus local on the same rows >= .10.
- **G2 precision.** PPV of a local yes >= .90.
- **G3 tiering.** Tier aggregation contributes <= .05 to the headline gap.
- **G4 calibration gain.** Best candidate beats C0 by >= .05 mean CV accuracy
  with the 2.5th bootstrap percentile > 0. Otherwise the local judge is not
  calibratable at the pre-registered bar.
- **G5 corrected estimate.** The corrected full-500 estimate lies inside the
  independent judge's Wilson interval on the paired rows.

G4 is the only gate that can establish a new judge. G1-G3 and G5 are
measurement facts and are reported whether or not G4 passes.
