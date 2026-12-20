# Experiments - argument provenance and state diffs

## E1 (MEASURED) Schema surface is small

`/tmp/bfcl_scan/schema.py`: 2.6-2.9 parameters per function, 500-1412 mean
schema characters, max 2816 for non-live single-turn items. Context is not the
bottleneck.

## E2 (PROPOSED) Provenance coverage on gold data

For every gold argument, classify source with the five labels above using exact
matching plus normalization. Report coverage per category. Target: >=95%
resolved before any model change. Any residual cluster names the semantic
normalization the model must supply.

## E3 (PROPOSED) Validator visibility audit

For each wrong Rebar call in stored outputs, check whether a deterministic
validator (type, enum, format, path existence, id membership) would have caught
it. Report validator-visible share. The interface-drift result [2610.23342]
recovered 33/45 BFCL failures with validation plus candidate-set retry, so a
high visible share predicts a large gain.

## E4 (PROPOSED) State-diff development oracle

Use the official BFCL simulator to compute the state delta of every gold call
and store `(precondition, call, delta)`. Then measure any candidate policy by
delta equality rather than final success. This is the same signal StateForge
uses, implemented without training.
