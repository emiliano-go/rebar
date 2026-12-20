# Experiments - Contamination ledger

## E1 (executed, CPU) - n-gram and embedding overlap audit

- For each benchmark item (LME, BFCL), compute max 13-gram Jaccard overlap against
  the training corpus, plus a dense nearest-neighbour similarity.
- Report the distribution of overlaps, and the count of items above a threshold
  calibrated on a held-out negative control (items known not to be in training).
- Decision rule: any item above the negative-control maximum gets a manual review;
  report per-benchmark fractions, not a single "clean/dirty" label.

## E2 (executed, CPU) - retention vs inflation control

- Take a small set of items, expose a tiny model to them (or simulate exposure by
  fine-tuning a linear probe), then measure (a) item-specific likelihood margin and
  (b) accuracy on exposed vs matched control items.
- Report retention and inflation separately.
- Decision rule (2612.13256): a positive retention with a null inflation is a
  leakage note, not evidence that the score is inflated.

## E3 (plan) - five-channel ledger

Per benchmark record: direct exposure (dataset in training data), derivative
exposure (synthetic variants generated from the benchmark), temporal exposure
(released after the model cutoff), distributional exposure (same source style),
acquired exposure (generated during evaluation or from evaluation misses). Each
field is "yes", "no", or "unknown"; unknown fails closed for any claim of
improvement.

