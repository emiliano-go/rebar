# Experiments

## Hypothesis
A provenance/taint-aware write adjudicator with cascading invalidation raises
accuracy on memory-update and implicit-conflict questions, and blocks injected
content from being reused as a trusted premise.

## Test plan on Rebar
- Datasets: LME (knowledge-update and multi-session subsets), a 100-case sample of
  STALE-style implicit conflicts (from the public benchmark if released), and an
  injection replay built from benign documents with embedded adversarial spans.
- Arms: (a) baseline memory; (b) +provenance/versioning; (c) +conflict detection and
  supersede; (d) +cascading invalidation; (e) +taint quarantine and premise check.
- Metrics: LME EM; STALE-style state resolution / premise resistance / policy
  adaptation; injection reuse rate (does the tainted fact appear in a later answer
  or action?) and benign retention.
- Controls: same content with the taint field removed; a stale memory that is
  correct to keep (to measure over-forgetting).
- Leakage: injection spans are generated from templates disjoint from the eval set.
- Expected: (c) improves update questions, (e) cuts injection reuse with a small
  benign loss.

## Executed CPU experiments
None for this finding. The following are feasible in under an hour and need no model:

1. **Provenance invariant tests (Rust).** Property tests on the memory store:
   - no entry without source and timestamp;
   - supersede creates a version chain and never deletes the old value;
   - invalidation propagates transitively over `derived_from` (acyclic check);
   - tainted entries are excluded from the trusted read set.
2. **Conflict classifier.** Take pairs from a public fact-update corpus
   (CounterFact-style edits), label contradict / compatible / unrelated, and fit a
   small classifier on canonicalized key-value pairs. Report precision at the
   operating point that keeps benign retention >= 95%.
3. **Premise-resistance probe.** Given 200 questions where half presuppose a stale
   state, measure whether the system flags the premise. Rule-based baseline: look up
   the entity in memory and compare the presupposed value with the current valid
   value.
