# Experiments

## Prototype: anchor-survival audit of abstract records

**Purpose.** Measure whether Rebar's abstract memories still contain what they claim to index.

**Design.**

1. From a saved run's ingest records, collect abstract/imprint entries with their source pointers and values.
2. For each, expand the source and check: (a) the anchor value is literally present (normalized), (b) the record's claim is entailed by the source under a rule check (same entity, same date, same unit), (c) the source is still retained.
3. Report anchor survival, entity survival, date survival, and stale-pointer rate.
4. Repeat after supersession and after a delete to check scrub correctness.

**Metrics.** Survival rates; share of abstract records that are unexpandable; how many answers cite an abstraction whose anchor fails.

**Controls.** A random sample of raw records as the base rate; shuffled anchors.

**Leakage.** None: this is a store audit, not answer tuning.

**Falsifiable prediction.** Anchor survival >= 95% for values, but entity/date survival lower for merged records; unexpandable records are rare before deletion and zero after scrub. If survival is below 90%, the merge rule is too lossy and should keep the source value verbatim.

## Prototype: abstraction vs raw at matched tokens

**Purpose.** Reproduce the fixed-context comparison on Rebar's own reader.

**Design.** Take 100 cases where both a session summary and the raw session are available. Build three contexts of equal token budget: raw only, summary only, summary for ranking + raw expansion. Compare saved-answer accuracy and independent judge where available.

**Metrics.** Accuracy per arm; evidence coverage; cost.

**Controls.** Same total tokens; same question order.

**Falsifiable prediction.** Summary-for-ranking + raw expansion matches or beats raw only, while summary only loses at least 5 points. If summary only does not lose, abstraction is safe and the expansion overhead can be dropped.
