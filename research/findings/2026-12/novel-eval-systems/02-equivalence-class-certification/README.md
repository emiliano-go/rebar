# 02 - Equivalence-Class Certification (ECC)

**One line.** Replace a boolean answer scorer with a ladder of deterministic
equivalence tiers that emit per-item certificates, abstain when unsure, and expose
only a risk-controlled certified set; the judge is paid for the residual, not the
whole benchmark.

## The gap

EM under-reports valid paraphrase and a single judge over-reports; the gap is
neither pure paraphrase nor pure leniency (prior Rebar audit: 13 of 29
judge-yes/EM-no rows explained by surface equivalence, 16 not). Tiered semantic
scoring exists (`SAGE-QA`, `2611.16300`) but has no risk control. Judge-error
correction exists (`2612.25066`) but is aggregate, not per item. Factual
equivalence operators exist (`W7214753533`) but produce a scalar, not a
certificate. No prior work we found combines a deterministic tier ladder, an
abstention region, per-item evidence, and a false-accept guarantee.

## Mechanism

Tiers, each returning `Accept(evidence)`, `Reject(evidence)` or `Abstain`:

- **T0 exact** - byte equality.
- **T1 canonical** - Unicode/ASCII folding, case, articles, punctuation,
  whitespace, number words, dates, percent/unit aliases.
- **T2 numeric/unit** - parse every numeric token with its unit, compare after
  conversion, exact rational tolerance.
- **T3 structured containment** - normalized gold inside prediction (or the
  reverse) at token boundaries, list-element match, or final-line answer match.
- **T4 judge** - the only tier that may call a model; its output is labelled
  *uncertified* and reported separately, never folded into the certified rate.

The certified score is `certified_correct / certified`, where `certified` is the
set accepted by T0-T3. An audit sample with human equivalence labels estimates
the false-accept rate per tier. Tiers are ordered by cost, so a fixed-sequence
(gatekeeping) procedure over T0..T3 controls the family-wise error of certifying
any unsound tier at level `alpha`; the reported frontier is certified coverage
versus `alpha`. Soundness contract: if tier `t` accepts `(gold, pred)` then the
pair is equivalent - this is an empirical claim checked on audit data, not a
theorem, and the certificate records exactly which rule fired so it can be
disputed.

## Novelty relative to prior work

- vs `2611.16300` (SAGE-QA): tiers without abstention or risk control; ECC adds
  both and reports a coverage-risk frontier.
- vs `2612.25066`: aggregate judge correction; ECC is per-item and decomposable.
- vs `W7214753533`: a learned equivalence operator; ECC is a deterministic ladder
  with an explicit residual to such an operator.
- vs `2611.13788`: they show LLM validation *raises* minimal-pair scores; ECC's
  abstention is designed so that an uncertain canonicalizer cannot silently
  accept.

## Falsifiable predictions

- **P1 (gap recovery).** On the saved Rebar LME judge rows, T0-T3 recover the
  majority of the judge-yes/EM-no gap that is surface-explainable, and the
  residual is dominated by partial answers rather than paraphrase.
- **P2 (cost).** At a matched certified false-accept rate, ECC calls the judge on
  a strictly smaller fraction of items than judge-only scoring; the reduction is
  largest on numeric and date-heavy categories.
- **P3 (risk cutoff).** On synthetic rows with a known equivalence class and a
  deliberately over-eager T3, the gatekeeping procedure refuses T3 while T1-T2
  remain certified - i.e. the procedure localizes the unsound tier instead of
  discarding the ladder.
- **P4 (certificate value).** Per-item certificate features predict human
  disagreement better than the scalar score (higher AUROC on audited rows).

## Expected measurement quality and cost

Certified coverage is measured with a Wilson interval; the risk guarantee is
marginal over the audit draw and holds only if audit and deployment items are
exchangeable. Deterministic tiers cost microseconds per item; a judge call is
the only expensive operation. The procedure can only under-claim (abstain), never
over-claim, if tier soundness holds.

## Risks

- A tier can be unsound in a way the audit does not sample (e.g. unit confusion
  `3 km` vs `3000 m` is sound, `3 kg` vs `3000 g` is sound, but `$3` vs `3 EUR`
  is not); the audit must be stratified by category.
- Canonicalization can create equivalence that a human would reject (dates
  `01/02` vs `02/01`).
- The residual judge remains a biased instrument; ECC improves attribution but
  does not make the judge correct.

## Measured (prototype, synthetic; `cargo run --release --bin bench`)

1,200 rows, 500 audit + 700 deployment, fixed-sequence gatekeeping.

| alpha | certified tiers | certified on deploy | false accepts | judge calls saved |
|---|---|---|---|---|
| .05 | none | 0/700 | 0 | - |
| .10 | T0, T1, T2 | 228/700 (32.6%) | 0 | 67.4% |

Tier audit at alpha=.10: T0 67 accepted / 0 false (CP-UCB .054), T1 76 / 0
(.047), T2 63 / 0 (.057), T3 92 / **92 false** (CP-UCB 1.000).

Judge-only comparator on the same deployment rows (sensitivity .8, specificity
.9): 245 accepted, 57 false accepts, 700 calls.

Reading. At alpha=.05 the ladder certifies nothing, because zero false accepts
out of 67 still has a Clopper-Pearson upper bound of .054: a strict gate with a
small audit set is unusable. At alpha=.10 T0-T2 certify with zero observed false
accepts while T3 is rejected: every T3 acceptance in this generator is a partial
answer ("Paris" for "Paris, France"), exactly the unsoundness the certificate is
meant to expose. The residual (202/500) is where a judge would be paid.
