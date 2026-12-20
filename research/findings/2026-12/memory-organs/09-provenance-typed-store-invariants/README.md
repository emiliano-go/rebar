# 09 - A provenance-typed store with write-enforced invariants is the substrate for trust

- **Date:** 2026-12-19
- **Confidence:** high on the mechanism, medium on how much it buys Rebar's benchmark numbers
- **Promise for Rebar:** high for long-term product correctness, medium for LME/BFCL

## Claim

Memory that will be trusted and audited needs a typed object model with
invariants enforced at admission, not conventions applied later:

1. **Append-only revision:** updates append a new version with a `replaces` edge;
   the old payload remains intact. Erasure is a separate lifecycle operation that
   leaves a kind witness.
2. **Typed, grounded derivations:** every derived object (summary, abstraction,
   insight) has a non-empty set of origins in the recorded substrate; ungrounded
   writes are rejected.
3. **Attribution:** perspectives and interpretations record their holder and
   can coexist in conflict.
4. **Scope and ownership:** records have an owner, a scope, and a validity
   window; reads are filtered by them.
5. **Verifiability:** reads can be checked against a digest of the stored bytes.

Without these, deletion leaks through copies, summaries cannot be audited,
conflicts are silently overwritten, and multi-source trust cannot be expressed.

## Cross-paper evidence

1. **Five write-enforced invariants (2612.28614, Proxiima).** I1 append-only
   revision, I2 typed origins and Fact grounding, I3 perspective coexistence, I4
   goal closure and forest acyclicity, I5 asserted-loop and epistemic firewall.
   Formalized in Lean 4 and enforced by a Rust admission layer. Empirically,
   retraction of a Fact plus all 165 listed descendants still left 28/69 (Haiku)
   and 23/69 (Sonnet) responses disclosing forgotten information: provenance
   edges are necessary but not sufficient without semantic checking.

2. **Verifiable bytes and scope isolation (2612.04831, LongMemOS).** Monotonic
   sequence numbers, 32 KiB UTF-8 chunking, SHA-256 digest verification with
   byte spans, hierarchical Scope URIs with ABAC, `as_of` time travel, and a
   separate control plane. These are deterministic guarantees, not model behavior.

3. **Ordered support for updates (2607.27834, MemTxn).** An update is committed
   only if its source supports it; a Temporal Resolver selects the visible
   version; a snapshot journal restores state after a fault. The "30-day return
   policy" -> "not 30-day return policy" example shows lexical overlap 1.0 with
   ordered support failing. Audit: 60/60 supported accepted, 179/179 hard
   negatives rejected; +17.06-24.07 F1 over Dense on FactConsolidation.

4. **Source and period per fact (2611.20927, LEDGER).** Facts carry source and
   validity period, and explicit rules decide currency, trust and deletion.
   Deletion requests by description: full replay sent the deleted value in 46
   probes, transcript RAG 39, Mem0 18, LEDGER **0**.

5. **Governance is a first-class axis (2611.20144, HEAMS).** Memory is a
   custodian of user information: no system leads every performance benchmark,
   and strong performance coexists with poor privacy, user-sovereignty and
   security scores. Recall policies reduce inappropriate disclosure at a
   helpfulness cost; recall and retention policies both improve poisoning
   resistance.

6. **Entity-property-time as a unified structure (2608.12428, MindMemOS).**
   Open-world information organized as entity-property-time supports
   consolidation ("dreaming" merges redundant records and resolves conflicts),
   schema evolution, and skill extraction; LoCoMo 94.03%, PersonaMem 70.63%.

7. **Security risk is real (2607.06595, GhostWriter).** Long-term memory agents
   handle sensitive information while consuming untrusted sources, enabling a
   memory-poisoning attack vector. Typed provenance and source trust are part of
   the defense surface.

## Recurring mechanism

- Immutable records + typed derivations + explicit relations.
- Admission-time checks: origins non-empty, acyclicity by tick order, owner and
  scope, schema version.
- Read-time checks: digest, as_of, scope filter, authority (finding 01).
- Lifecycle: revision, forget/restore, hard erase with witness, owner transfer.
- Audit: the log is the ground truth; every view is a projection with a recipe.

## Contradictions and failure modes

- Typed stores cost engineering and can still leak semantically (Proxiima).
- Invariants prove storage conformance, not decision utility; the Proxiima
  authors explicitly say so.
- Governance can trade helpfulness for privacy (HEAMS).
- A typed store is not automatically better on benchmarks; LongMemOS's LME
  numbers come from retrieval engineering as much as typing.

## Applicability to Rebar

This is a natural fit for Rebar's deterministic organs:

1. **`store` organ with typed records:** `Fact`, `Derived`, `Perspective`,
   `Goal`, each with id, kind, owner, scope, validity window, source, digest,
   origins, replaces. Enforce at write.
2. **`admission` rules:** reject a derived record with empty origins; reject a
   cycle; reject a write without scope/owner; require a source for updates.
3. **`verify` tool:** recompute the digest of stored bytes for a given id and
   span and compare to a retained digest.
4. **`erase` lifecycle op:** retract + lineage walk + semantic residual check
   (the leak Proxiima measured), with a witness record.
5. **`as_of` query:** always available for historical questions.

## Expected gain and risk

- **Expected gain:** few direct benchmark points today, but it makes every
  other organ testable and auditable; for deletion/privacy/trust requirements it
  is the difference between compliance and leakage. The MemTxn F1 gain (+17-24
  over Dense on conflict) suggests write validation is not merely hygiene.
- **Risk:** schema and admission rules add latency and can reject legitimate
  writes; provenance graphs grow. Keep the hot path append-only and the checks
  cheap; run semantic residual checks offline.
- **Benchmark caution:** do not claim LME/BFCL gains from typing alone; measure.
