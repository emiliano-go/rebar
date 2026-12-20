# Experiments

## Prototype: session-event table for aggregate questions

**Purpose.** Convert multi-session questions from a span decision into a table
computation plus a completeness check.

**Design.**

1. Select the 133 multi-session rows (and 78 knowledge-update rows) from the
   500-case report. Detect aggregate intent by question words: count
   (`how many times`), sum (`total`), duration (`how long`, `how many days
   between`), order (`first`, `most recent`), latest state (`still`, `now`).
2. Build a table from the saved evidence records: one row per (session, date,
   entity, value, unit, span id). Deduplicate by (entity, value, date).
3. Apply the operator: count distinct events, sum values with unit checks,
   subtract dates for durations, sort for order, take the max date for latest.
4. Verify: re-derive from the table, check unit consistency, check that every
   retrieved session mentioning the entity has a row, and abstain when two rows
   conflict without a supersession.
5. Compare with the saved answer on rows where the table is complete.

**Metrics.** Exact-match accuracy on rows with a complete table; coverage (how
many rows get a complete table); stale-value rate; abstention rate and its
precision.

**Controls.** Same operator on a shuffled table; the saved answer as baseline;
a table built only from the top-3 sessions to show the completeness effect.

**Leakage.** Intent detection uses the question only; the table uses retrieved
records only; gold is read only for scoring.

**Falsifiable prediction.** On rows where the table is complete, aggregate
accuracy exceeds the saved answer by >= 15 points, and most remaining errors
are table-construction (duplicate or missing events) rather than arithmetic. If
coverage is below 40%, the bottleneck is record alignment, not the operator,
and the ledger schema in finding 04 must come first.

## Prototype: adaptive depth budget

**Purpose.** Test whether a second retrieval round targeted at an uncovered
session earns its cost.

**Design.** For aggregate questions, count entity mentions per retrieved
session. If a session mentions the entity but contributes no row, run one
targeted text search inside that session (CPU, existing organ) and rebuild. Cap
at two rounds.

**Metrics.** Rows completed per round; accuracy gain; extra retrieval calls.

**Controls.** A random extra round of the same cost.

**Falsifiable prediction.** Targeted rounds complete at least twice as many
tables as random rounds per call, and the gain concentrates in count and
duration questions.
