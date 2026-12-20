# 04 - Reachability-Stratified Partial Identification (RSPI)

**One line.** When some benchmark items may have been reachable during training
or search, report a sharp interval for the clean-population score instead of a
point estimate, and say which comparisons the benchmark can still certify.

## The gap

Contamination is now well documented - search-time leakage of ~3% of
HLE/SimpleQA/GPQA questions with labels (`W4414991262`), preference leakage
between generators and judges (`W4407176798`), detectors that degrade to coin
flips under fair conditions (`W7249745123`) - and protocol effects can dwarf it:
LongMemEval's isolation protocol inflates R@5 from 34.8% to 94.0%
(`W7202048664`). Current practice reports a detector output or a point-corrected
score. No prior work we found reports a *partially identified* interval that is
valid for any contamination configuration consistent with the observed strata.

## Mechanism

1. Stratify items by a reachability proxy (n-gram overlap with a training corpus,
   search hit, canary probe), ordered by increasing suspected contamination.
2. Let `D` be an upper bound on the number of contaminated items (from the
   detector at a chosen confidence, or a declared budget), `C = N - D`, `P` the
   observed passes.
3. Without further assumptions the clean-pass count is `P - P_D` with
   `P_D in [0, D]`, so the clean accuracy is sharply identified by
   `[(P - D)/C, P/C]` (clipped to `[0,1]`).
4. Under a monotone-likelihood assumption across strata (higher-reachability
   strata are at least as contaminated), intersect the stratum-wise intervals;
   report the tightest valid interval and the assumption that produced it.
5. Decision rule: a claimed improvement of `delta` is *certified* only if the
   lower end of the candidate's interval exceeds the upper end of the baseline's;
   otherwise the benchmark is silent at that effect size.

The interval is sharp: both endpoints are attained by admissible assignments
(all contaminated items pass, or all fail). The Lean development
(`EvalProofs/Contamination.lean`) proves containment and sharpness with
cross-multiplied natural-number arithmetic.

## Novelty relative to prior work

- vs contamination detectors (`W7249745123`): detectors output evidence, RSPI
  outputs an identified set for the score.
- vs `W4414991262`: they measure leakage; RSPI quantifies what a leaked item can
  do to the reported number.
- vs `W7202048664`: protocol collapse is a separate axis that contamination
  cannot explain; RSPI makes that comparison explicit.
- vs benchmark validity audits (`W7167621924`): they attribute evaluator
  artifacts qualitatively; RSPI gives an interval for one artifact class.

## Falsifiable predictions

- **P1 (sharpness).** On synthetic rows with a known contaminated subset, the
  true clean accuracy lies in the interval in 100% of draws and the interval
  width is at most `D/C` (plus clipping), matching the sharp bound.
- **P2 (decision).** With `D/N = 10%`, a 3-point benchmark improvement is
  certifiable only when the observed gap exceeds roughly `2 D/C`; most
  leaderboard-adjacent pairs at that contamination level are not.
- **P3 (protocol vs contamination).** The 59.2 pp LongMemEval protocol effect
  exceeds any interval shift explainable by the ~3% observed search-time
  contamination, so protocol isolation must be audited separately.
- **P4 (strata).** Monotone stratification narrows the interval versus the
  unstratified bound on data where reachability correlates with item difficulty,
  and does not narrow it when the proxy is random.

## Expected measurement quality and cost

The interval is assumption-light and honest but can be wide: with 10%
contamination it can swallow a 5-point effect. The upper end `P/C` is optimistic
and the lower end pessimistic; report both and the assumption used. Cost is
negligible - it is arithmetic over saved rows - but the reachability proxy is the
weak link and must be validated separately.

## Risks

- `D` is itself estimated; plugging in a point estimate loses the guarantee.
  Use an upper confidence bound on `D`.
- The monotone-strata assumption is not testable from the same data.
- Contamination can also make items *harder* (misleading retrieved context), so
  the "contaminated items pass at rate <= 1" bound is one-sided in the wrong
  direction for that failure mode.

## Measured (prototype, synthetic; `cargo run --release --bin bench`)

`N=400`, `P=241`, contamination `D=60`, true clean accuracy .55:

| configuration | interval | width | certified +8 passes? |
|---|---|---|---|
| known D=60 | [.532, .709] | .176 | no |
| detector hits 42, D<=55 | [.539, .699] | .159 | no |
| candidate +8 passes | [.556, .732] | - | overlaps baseline |
| baseline -20 passes | [.474, .650] | - | overlaps candidate |
| 3 strata, pooled | [.531, .725] | .194 | - |
| 3 strata, intersected | [.547, .600] | .053 | - |

Reading. The interval contains the truth and is too wide to certify a 3-4 point
improvement at 15% contamination - which is the point of the method. Stratifying
by reachability narrows the interval almost fourfold when the per-stratum
contamination bounds are trustworthy, but that narrowing rests on the shared
clean-accuracy assumption, which the pooled interval does not need.
