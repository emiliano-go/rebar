# 13 - Deletion is a set-level property: audit by reconstructability, not retrieval

- **Date:** 2026-12-19
- **Confidence:** high (four papers with direct store-level audits)
- **Promise for Rebar:** high for privacy/correctness of memory; no direct score gain

## Claim

Deleting the record that states a fact does not delete the fact. Memory stores
redundant, inferentially connected information, so a removed value can be
recalculated or deduced from what remains. Correct forgetting is therefore a
set-level problem: cut every derivation route that reconstructs the target, which
is a minimum hitting set over routes, and verify by attempting reconstruction with
an adversary rather than by checking that retrieval no longer returns the record.
Two further audits are required: identity (did the store merge two different
people under one record?) and path coverage (does deletion cover parameters,
external memory, indexes and derived stores?). Native deletion can leave data in
the backing store while retrieval audits report success.

## Cross-paper evidence

1. **Cut derivation routes, not records (2612.21492).** Uproot discovers hidden
   inference pathways black-box by masking memory subsets, using an adversarial
   LLM to test recoverability, isolating minimal derivation routes by subset
   minimization, cutting the smallest hitting set, and re-probing until the
   adversary fails. On a labelled benchmark where every fact's routes and optimal
   deletion set are known, greedy deletion by retrieval rank achieved comparable
   erasure rates but destroyed a protected record on nearly one in four deletion
   requests, while Uproot matched completeness and destroyed only one protected
   record. Native deletion on two graph backends left data in graph storage, so
   retrieval audits falsely reported success while raw database queries still
   returned the facts.
 
2. **Identity merges corrupt memory below the answer level (2612.25673).** In a
   preregistered benchmark of 120 paired two-speaker histories, all three
   open-source memory systems stored more merged or misfiled facts when a
   referent was described speaker-relatively ("my brother") than with an explicit
   name ("Kira's brother"). Graphiti: 39 of 120 vs 3 of 120 (+30.0 points, 95% CI
   +21.7 to +39.2), 33 vs 3 counting merges alone, and answered with the other
   person's value 24 vs 2. Cognee's write-error difference was +13.3 points and
   Mem0's +6.7. A census of 50,793 annotated person mentions found 63.6% first or
   second person, and grouping "my"+relational noun by phrase alone puts the same
   person in only 14.5% of grouped pairs.
 
3. **One path is not the system (2612.25873).** In memory-augmented agents,
   information persists through both adapted parameters and external memory.
   Controlling either alone leaves disclosure through the other, and aggressive
   parameter suppression trades disclosure for utility. Coordinating a memory
   controller (query-role classification, provenance-aware reranking, prompt
   admission) with parameter alignment on the same sanitized prompts reduced
   disclosure on original and paraphrased forget queries to 6-7% while preserving
   about 97% retained accuracy on LongMemEval QA memory.
 
4. **Validity is a conjunctive four-stage contract (2612.28115).** Detection,
   state transition, context construction, readout. An extraction memory that met
   the supersession marker on all 30 single-event items still served a superseded
   value in 46% of eight-relation conversations; a store with all 400 revisions
   answered 2 of 37 fully-marked conversations correctly. Where the transcript
   underdetermines validity, a total-variation data-processing argument gives an
   error floor that no passive design removes, whatever its context length or
   store.

## Recurring mechanism

A fact is a node in a derivation graph, not a row. Deletion that removes a row
leaves the graph's alternative paths; retrieval that fails to return the row
leaves the graph intact. The same graph structure explains identity failures (two
entities merged into one node) and supersession failures (old and new values both
reachable). Auditing the graph - by adversarial reconstruction, by store readout,
by paraphrase probes - is the only measurement that sees them.

## Contradictions and limits

- Uproot's adversary is an LLM and its benchmark is synthetic; the optimal
  deletion set is known only because the benchmark constructed it.
- 2612.25673's histories are synthetic and its store reader has known false
  positives; the post hoc check removing one pattern left the Graphiti gap at 29
  vs 0.
- 2612.25873 reports one backbone's numbers; utility retention is benchmark-
  specific.
- The observational error floor (2612.28115) applies when the revision is not
  explicitly carried in the transcript; it is a limit on passive designs, not on
  ones that elicit clarification.

## Implication for Rebar

Deletion tests must include: (i) a reconstruction probe with a strong model after
deletion, not just a retrieval query; (ii) a protected-record check to measure
collateral damage; (iii) a paraphrase probe (the same request worded differently);
(iv) a store-level identity audit (are two referents merged?); and (v) a check of
every derived store, not just the primary one. A retrieval audit that passes is
not evidence of deletion.
