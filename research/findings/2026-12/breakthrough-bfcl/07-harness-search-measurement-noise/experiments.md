# Experiments - harness search and measurement

## E1 (MEASURED) Power on the local subset

Worst-case unpaired 95% half-width: 6.9 pp at n=200, 4.9 at 400, 3.5 at 800,
2.5 at 1600, 2.0 at 2400. Paired designs are tighter when discordance is low.

## E2 (PROPOSED) Paired evaluation ledger

Store per-item pass/fail for every run keyed by (category, item id, harness
version). Compute McNemar discordant counts and a paired bootstrap interval for
every harness edit. Reject edits whose interval includes 0. Cost: minutes per
run.

## E3 (PROPOSED) Harness edit catalogue with priors

Test, in this order, one at a time: (1) observation replay in multi-turn,
(2) canonical schema text, (3) validate-and-retry at the tool boundary,
(4) candidate pruning, (5) unresolved-argument suppression. Priors from the
literature are +14 pp (harness search), +22 pp (schema repair on BFCL-200),
and large multi-turn gains. All are CPU-local edits, no training.

## E4 (PROPOSED) Failure-mode mix as a guardrail

For each accepted edit, report the share of failures that are malformed output,
wrong tool, wrong count, wrong argument. Reject an edit that raises accuracy by
converting failures into malformed output - that is the noise-floor audit's
warning and it hides regressions on other categories.
