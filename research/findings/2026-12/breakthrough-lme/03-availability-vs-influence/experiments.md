# Experiments

## Prototype: per-source influence ledger by leave-one-source-out replay

**Purpose.** Measure which retrieved sources actually determine Rebar's answer,
separately from whether they were present, and test whether reallocating budget
to influential views raises accuracy.

**Design.**

1. On 100 saved LongMemEval cases, parse the evidence records from the saved
   result (source id, channel, rank, view, value, verified, token cost).
2. For each case, re-run the deterministic answer path with one source removed
   at a time (the harness is deterministic and CPU-only; 5-15 sources per
   case).
3. Record `flip(source) = 1` when the normalized answer changes, and whether it
   changes from wrong to right or right to wrong against the gold.
4. Aggregate influence by channel and rank bucket. Fit a 3-feature ranking
   (influence, verification, cost) and simulate a budget reallocation:
   keep the top-k by predicted influence at the same total token cost.

**Metrics.** Fraction of sources with flip=1; share of flips by channel;
answer accuracy before and after reallocation; cost per case; how often a
verified source is zero-influence (wasted verification).

**Controls.** Remove a random source as the null; repeat with two random
seeds; hold the total number of sources constant.

**Leakage.** Rank features are computed from the run's own records, not from
gold; the reallocation rule is fixed before looking at outcomes.

**Falsifiable prediction.** Influence is concentrated: fewer than 20% of
sources flip the answer, and the top channel accounts for more than half of
flips. Reallocating to influential sources raises accuracy by at least 3 points
at equal cost. If flips are uniform across channels, the answer path is not
selective and finding 01's repair gate is the better lever.

## Prototype: fixed-size consolidation beside the verbatim buffer

**Purpose.** Test CLAM's complementarity claim at Rebar scale without a
hypernetwork.

**Design.** Build a 64-256 dimensional session sketch (hashed bag of typed
values with a date bucket) per session, appended to a fixed-size state; keep
the raw turns. Compare (a) buffer only, (b) sketch only, (c) both. The sketch
is trained with a closed-form ridge on the answer value when available, or used
as a retrieval prior when not.

**Metrics.** Accuracy when the buffer misses gold evidence; accuracy when it
contains it; incremental cost.

**Controls.** Same total context tokens across arms; shuffled sketches.

**Falsifiable prediction.** The sketch helps mainly when the buffer misses
(as in CLAM), by at least 5 points, and is neutral or slightly negative when
the buffer is complete.
