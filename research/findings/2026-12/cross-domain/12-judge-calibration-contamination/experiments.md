# Experiments

## Hypothesis
Rebar's local judge has a measurable nuisance direction (length/format/order) that,
once attenuated, changes which candidate answers are selected; and at least one
reported benchmark has an unclosed contamination channel.

## Test plan
1. **Paired nuisance set.** Take 200 Rebar eval items with a known answer. For each,
   generate 3 counterfactual variants that preserve content: (a) longer/shorter
   phrasing, (b) reformatted (bullets vs prose, same facts), (c) reordered
   sentences. Ask the local judge to score all 4 versions.
2. **Nuisance direction.** Compute the mean paired score difference per dimension;
   project it out of the judge's scoring (or fit a small correction). Report MAE
   and agreement with 100 human labels before and after.
3. **Contamination ledger.** For LME and BFCL record: training-set membership
   (exact + 8-gram), run-time retrieval of gold (does the harness expose it?),
   prompt leakage (does the scaffold include gold fields?). Code open / partial /
   closed / unknown and fail closed.
4. **Repeatability.** Run the full eval 5 times and report per-subset mean and
   spread.

## Metrics
Judge MAE, Spearman correlation with human labels, selection flips (how many
mechanism choices change after calibration), per-channel contamination codes.

## Controls and leakage
The counterfactual variants are generated without access to judge scores; human
labels are collected blind to variant type. The calibration set is disjoint from
the items used to tune Rebar.

## Executed CPU experiments
None; this needs Rebar's judge endpoint (CPU) and a human labeling pass.
