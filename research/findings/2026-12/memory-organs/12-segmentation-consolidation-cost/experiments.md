# Experiments - Segmentation and consolidation

## E1 (run in-house) - segmenter comparison

On the same history, segment by (a) fixed 20-turn windows, (b) session
boundaries, (c) semantic change point (embedding distance between adjacent
turns above a threshold), (d) event anchors (dates/entities). For each, run
consolidation and measure:

- probe accuracy (30 questions whose answers live in the merged spans);
- retention = probe accuracy after / before;
- compression ratio;
- live entries and tokens.

**Prediction:** (c) and (d) retain more at the same ratio than (a).

## E2 (run in-house) - merge verification gate

For each proposed merge, generate 3-5 probes from the merged records' own
content (not from benchmark gold). Keep the merge only if all probes pass on the
merged store; otherwise keep the originals linked. Compare (i) no gate,
(ii) gate, on retention and compression.

## E3 (run in-house) - maintenance passes are bounded and journaled

Run `sleep(owner)`-style maintenance on a synthetic 2,000-entry store with
half-life decay. Measure entries tombstoned, wall time, model calls, and probe
accuracy before/after each pass. Verify the pass is idempotent (second run
changes nothing) and that a dry run reports without writing.

## E4 (plan) - cost ledger

Instrument write path and maintenance: count model calls, tokens, and wall time
per ingested turn. Compare deterministic consolidation vs LLM consolidation on
the same data. The literature's spread (0.3 h vs 27 h ingestion on BEAM-1M)
suggests the choice dominates cost more than any algorithm detail.
