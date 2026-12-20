# Experiments - Coverage, store, utilization

## E1 (executed, CPU) - gold-in-context audit

- Take 100 saved LME runs with their packed prompts and gold answers.
- Match gold by exact string, then by token F1 >= 0.8, then by a judge; report
  counts per matcher so the strictness is explicit.
- Cross-tabulate coverage with correctness: (covered, correct), (covered, wrong),
  (not covered, correct), (not covered, wrong).
- Decision rule: utilization = correct/(covered); coverage = covered/n. If
  coverage < 80%, fix retrieval or packing before tuning the reader.

## E2 (executed, CPU) - reader ceiling with gold-only context

- Re-run the same 100 items with only the gold evidence in context.
- Compare reader accuracy with gold-only vs the real packed context.
- Decision rule: if gold-only accuracy is also low, the reader is the bottleneck;
  if gold-only is high and the real context is low, packaging or distractor
  handling is.

## E3 (plan) - store currency audit

- After each ingestion step, inspect the store directly: current value present,
  superseded value marked, source recorded, deleted value absent.
- Classify every retrieval error as stale, conflicting, untrusted, or deleted
  (the Ledger protocol, 2611.20927).
