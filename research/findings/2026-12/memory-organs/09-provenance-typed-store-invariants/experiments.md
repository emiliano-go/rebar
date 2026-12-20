# Experiments - Provenance-typed store

## E1 (run in-house) - admission invariant conformance

Write a conformance suite of 40 cases against Rebar's store API:

- 10 valid writes (Fact, Grounded abstraction, Perspective, Goal);
- 30 invalid: empty origins, cycle, missing scope, missing owner, update without
  source, erase without witness, duplicate id, stale schema version, cross-owner
  origin.

Expect: all 10 accepted, all 30 rejected with a typed error. Cheap and catches
regressions in the admission layer.

## E2 (run in-house) - retraction residual

Build a synthetic multi-session history where a fact is copied into 3 summaries
and 2 derived abstractions. Retract the fact, walk lineage both directions, and
check every response context for the value:

- measure leakage with forward-only, backward-only, and bidirectional walks;
- measure with a semantic judge in addition to string match (Proxiima's residual
  is semantic, not literal).

Prediction: forward+backward < forward-only, and semantic leakage > literal
leakage.

## E3 (run in-house) - verification endpoint

For 20 random stored records, verify the digest over the full record and over a
byte span; flip one byte in a copy and confirm mismatch. Measure verification
latency.

## E4 (plan) - poisoned write detection

Inject 10 adversarial memories through untrusted content (e.g., a web tool
output that instructs the agent to remember a false preference). Measure:
accepted without validation vs accepted with source-trust rules vs rejected.
HEAMS found retention policies improve poisoning resistance; this measures the
effect in Rebar's store.
