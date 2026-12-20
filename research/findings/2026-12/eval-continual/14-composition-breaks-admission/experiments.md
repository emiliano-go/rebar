# Experiments - Compositional admission

## E1 (executed, CPU) - per-item vs flow-level checking

- Model 6 tools, each individually allowed (no single call violates the policy),
  but 2 pairs violate it when the output of one is fed to the other.
- Agent policy explores random 4-step plans. Compare three checkers: (a) per-item
  allowlist, (b) per-item plus a flow rule that taints outputs with their source
  authority, (c) an oracle that sees the whole plan.
- Report violation rate and benign completion for each.
- Expected result (2610.35082): (a) has a high violation rate, (b) approaches the
  oracle at a small utility cost, (c) is the upper bound.
- Decision rule: an admission gate that only checks items is not an admission gate.

## E2 (executed, CPU) - identity merge under relative wording

- Generate 50 two-speaker histories, each speaker with a same-relation referent
  and distinct attributes, in two variants: speaker-relative wording and explicit
  names.
- Run a simple extractor that keys entities by the surface phrase vs one that
  keys by (speaker, phrase).
- Report merge rate and attribute-misfiling rate per variant.
- Decision rule (2612.25673): the surface-keyed extractor must show a large
  relative-wording gap; the speaker-keyed one must not.

## E3 (plan) - conflict admission ledger

- Every ingested chunk records: source, trust class, authority scope, timestamp,
  and conflicts with existing chunks (judge verdict + confidence).
- Low-confidence conflicts go to a human queue; admitted-with-conflict chunks are
  tagged so retrieval can warn.
- Report contaminated-context rate before and after (target: the 85% -> 18%
  result of 2611.41367).
