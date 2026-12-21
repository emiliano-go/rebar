# Pre-registration - Dynamic Engram port on real Rebar LME memory

Written before the confirmatory run. Worktree `/data/agent-work/wt-memory-next`
(branch `research/memory-next-judge-cal`, base d8c7bac0). CPU only.

## Question

The Dynamic Engram paper (Zenodo 23803703) injects an exact n-gram memory at
inference with no weight changes: an unbounded text store, exact n-gram recall,
a count memory, Engram-style gates and pointer copy at the output. Can the
recall + count-memory + pointer-copy half of that mechanism, applied to the
real memory store of the saved Rebar LME arm, raise answer accuracy?

## Data (real, saved)

- Answers, gold, type, baseline pred: `/data/agent-work/lme-semantic-results/sem-final.json`
  (500 oracle rows, 470 answerable; the shipped arm's saved run).
- Memory store: `/data/agent-work/tmp/sem-final-work/qa_XXXX/docs/sNNN.md`
  (the exact session documents the arm ingested, 195 MB total).
- Baseline (saved): answerable EM .2617, F1 .3497, local judge .3574
  (168/470), answered 384/470, contains_gold .2936.

## Intervention

For every row, the store is the concatenation of its session documents. The
question is the cue. Two pre-registered variants, both no-weight-change and
deterministic:

- **V1 exact-context copy.** Match the longest contiguous question n-gram
  (n = 6..2) in the store; build a count memory of the following token across
  all its occurrences; copy the most frequent continuation, extended while the
  extended continuation count is >= 2. Override the baseline answer only when
  support >= 2.
- **V2 window-recall copy.** Rank store windows (20 tokens) by the number of
  distinct question content words they contain (IDF-weighted); in the best
  window's +-60-token neighbourhood, copy the span whose shape matches the
  question's answer type (number/date for how-many/when, capitalised entity
  for who/which/where, else the longest capitalised run). Override only when
  the window score >= 2 content words.

Each variant is scored alone (`V1`, `V2`) and as an override of the baseline
(`base->V1`, `base->V2`, override replaces the baseline pred when non-empty).

## Metrics

EM and F1 with the repo's own normalisation (`tool_system.lme_judge` /
qa_bench), local judge accuracy with the official prompt and the local
backend, answered rate, and wall latency of the engram step. Gold-in-store
(verbatim, normalised) is reported as the structural ceiling: 258/470 = .5489
(measured before this file was written).

## Gates

- **G0 reproduction.** Recomputing baseline EM and local judge from the saved
  row fields returns .2617 and .3574 (4 dp). Otherwise stop: the saved rows do
  not reproduce.
- **G1 ceiling.** Gold is verbatim in the store on >= 40% of answerable rows.
  Measured 54.9%; passes. If it had failed, the copy mechanism is structurally
  capped below the success bar and the attempt is reported as such.
- **G2 gain.** Best variant over baseline: EM or judge >= +10 points = success;
  >= +5 points = partial; < +5 points = negative.
- **G3 harm.** The best variant must not lose more than 1 point of EM overall
  versus the baseline. A variant that gains judge but loses >1 EM is rejected.
- **G4 speed.** The engram step must cost < 100 ms/row median on CPU. Failing
  this makes the variant ineligible regardless of accuracy (the paper's speed
  claim is part of the mechanism).

A pass on G2 is the only outcome that continues this line. A negative is
reported with exact numbers and the line pivots to judge calibration.
