# Experiments - parallel calls

## E1 (MEASURED) Call-count and multiset structure

`/tmp/bfcl_scan/par.py`: k distributions above; 100% duplicate function names
in `parallel`; shared argument values across calls in 60.5%/44.5% of items.

## E2 (MEASURED) Surface cues do not determine k

Counting `and`, commas and "respectively" plus one matches k in 15.0%/15.5% of
items.

## E3 (PROPOSED) Failure decomposition on stored outputs

Take any stored Rebar parallel outputs and classify each failure as
(a) count mismatch, (b) right count but wrong multiset, (c) right multiset but
wrong argument. Prediction from 4-5% overall: (a) dominates. Decision value:
if (a) is >80% of failures, invest in planning and completeness, not arguments.

## E4 (PROPOSED) Respectively-pair extractor

Detect patterns like "X and Y with A and B respectively" and measure coverage
on `parallel` items: how many items expose an explicit pairing, how many k=2
items have exactly two entities and two numbers. If coverage is high, a
deterministic entity-pair table is a cheap first planner.
