# 14 - Per-item admission is not enough: validity is compositional

- **Date:** 2026-12-19
- **Confidence:** high (four papers, one with a measured attack and defense)
- **Promise for Rebar:** high (the admission gate is a core organ)

## Claim

A memory or tool pool that admits each item only after it passes an individual check
is still vulnerable to composition. Individually benign artifacts can jointly
produce a policy violation when one skill's output is reused by another without
carrying its original restrictions or authorization. The same structure explains
identity errors (two referents merged), conflict errors (old and new values both
admissible), and authority errors (a low-trust document treated as authoritative).
Admission must therefore track provenance and information flow across artifacts,
not just the validity of each item, and must preserve confusable entities rather
than merging them at write time.

## Cross-paper evidence

1. **Composition raises the violation rate (2610.35082).** Conflict of Skills is
   defined as policy violations arising from artifact or decision reuse across
   skills that pass individual security checks. Adding locally admissible skills
   (capability supplementation and relationship reshaping) without modifying
   existing skills or runtime permissions raised the pooled policy-violation rate
   from 35.02% to 58.45% (+23.43 points) with additions capped at 5% of the pool,
   across 5 LLMs, 3 harnesses and 4 business domains. The increase was only weakly
   associated with retrieval of the added skills, and the evaluated scanner's
   severe-alert counts did not change. A harness-level guard checking information
   flow and authorization before consequential actions cut violations from 65.28%
   to 6.67% while benign completion moved from 66.67% to 65.00%.

2. **Identity is a write-time decision (2612.25673).** All three memory systems
   stored more merged or misfiled facts under speaker-relative wording than under
   an explicit-name twin (Graphiti +30.0 points, 95% CI +21.7 to +39.2; Cognee
   +13.3; Mem0 +6.7), and Graphiti answered with the other person's value 24 times
   vs 2. A 50,793-mention census shows 63.6% of person mentions are first or
   second person, and phrase-level grouping is wrong most of the time (same person
   in only 14.5% of grouped pairs).

3. **Conflict at ingestion needs a human in the loop (2611.41367).** A RAG system
   that detects contradictions before admitting a new chunk (LLM judge over
   nearest neighbours) and routes them to a human for resolution cut contaminated
   contexts from 85% to 18% of affected questions. The judge's F1 was 81.2% on
   FEVER and 95.0% on SICK sentence pairs, but on PDF chunk pairs it was 95.1%
   precision / 78.7% recall, and it detected only 67.4% of real Wikipedia
   contradictions. A low confidence threshold is deliberate: with human
   resolution, a false positive costs one decision while a false negative admits a
   contradiction.

4. **Resolution at read time beats premature merging (2611.15729).** On ENT-310
   (310 queries, 210 answerable, 100 unanswerable) a vanilla RAG reader already
   matched strong memory systems on recall pillars: retention and currency were
   near-saturated (0.93-0.98 for every competent system). What remained was
   resolution - which entity, which time state, whether to answer at all. A system
   that preserves every observation and resolves at read time led abstention F1
   (0.924 vs at most 0.802) and macro answer correctness (0.861 vs 0.806), with
   entity resolution 0.800 where no baseline exceeded 0.40; the read policy, not
   the store, drove the gain (navigation lifted accuracy from a 0.33 tools-off
   floor to 0.89).

## Recurring mechanism

Authority, identity and time are relations between records, not attributes of a
single record. A per-item checker sees one record at a time and therefore cannot
see a violation that exists only in the join. The fix is structural: carry
provenance and authorization with each artifact, keep confusable entities linked
but distinct, keep superseded values with validity windows, and check the flow
before a consequential action.

## Contradictions and limits

- 2610.35082's guard is evaluated on one platform and five models; its 6.67%
  residual is not zero.
- 2611.41367's conflict judge misses a third of real contradictions; the human
  step is what makes the system safe, and it does not scale.
- 2611.15729's benchmark is synthetic and the store-level gains come with an
  agentic read loop that costs tool calls.
- 2612.25673's merge rates are measured with a store reader that has known false
  positives; the post hoc control addresses one pattern only.

## Implication for Rebar

Design admission as a flow property: each stored item carries source, trust class,
authority scope and timestamp; a downstream consumer can only use it within that
scope. Never merge entities at write time if they are confusable; link them and
resolve at read time. For the tool system, test combinations of individually
allowed tools against the policy, not only single calls. An admission test that
checks items one at a time will pass a system that violates policy.
