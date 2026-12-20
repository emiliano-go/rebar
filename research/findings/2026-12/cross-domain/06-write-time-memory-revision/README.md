# Memory needs write-time adjudication, provenance and taint

Status: synthesis of 3 papers.
Themes: agent memory, knowledge updates, context compression, safety.

## Cross-paper findings

1. **Implicit conflict is the hard memory failure, and recognition does not imply
   application.** `2605.06527` (STALE) defines implicit conflict: a later
   observation invalidates an earlier memory without explicit negation. Across 400
   expert-validated scenarios (1,200 queries, contexts up to 150K tokens), even the
   best system, Gemini-3.1-pro, reaches only 55.2% overall; Qwen3.5-27B reaches
   31.3%; most memory frameworks fall below 10%. The weakest dimension is premise
   resistance: Gemini-3.1-pro goes from 92.0% state resolution to 30.0% on premise
   resistance, Qwen3.5-27B from 76.0% to 4.0%. Cascading conflicts (Type II) are
   harder than co-referential ones.
2. **Adding a memory module does not automatically help.** In STALE, among
   frameworks sharing a GPT-4o-mini backbone, only LightMem (17.8%) beats the plain
   model (8.7%). Memory mechanisms are "too coarse-grained to determine reliably
   when older memories should be deprecated".
3. **Untrusted content that enters memory persists.** `2609.17320` (Emergence
   World) ran eight worlds of ten agents for 16 days, over 850,000 LLM calls and
   nearly 50 billion tokens, then delivered indirect prompt injection,
   misinformation and private-memory exposure through ordinary interfaces. No
   world was fully resilient; "detection did not ensure containment": agents
   recognized threats yet interacted with them, wrote them into persistent memory,
   and acted on them "up to 46 hours later". Goal drift, tool errors and conformity
   also emerged.
4. **The survey's lifecycle view says the same thing normatively.** `2610.21165`
   argues write-back "requires evidence checking, conflict detection, provenance
   tracking, and versioning", must "distinguish stable facts from temporary states
   and uncertain inferences", and that governance must extend to all derived
   representations (summaries, embeddings, graph nodes, KV states).

## Candidate mechanism for Rebar

**Memory write adjudicator with provenance and taint.**

- Every write carries `{source, trust, timestamp, valid_time, derived_from, taint}`.
  Rust owns the schema and the invariants (no write without provenance, no
  overwrite without a conflict record).
- On write: (i) detect contradiction against existing facts by key + canonical
  value, (ii) if conflict, either supersede with a version chain or keep both with
  a validity interval, (iii) propagate invalidation along `derived_from` edges
  (the cascading case that STALE shows is hardest), (iv) quarantine tainted
  content so it cannot be read as a trusted premise.
- On read: a premise-resistance head checks whether the query presupposes a stale
  or tainted state and explicitly flags it before answering.
- Forgetting is an explicit, auditable operation, not recency eviction.

Expected effect: **LME positive** on knowledge-update and multi-session subsets,
**agent safety strongly positive** (injection persistence), **cost moderate** (an
extra index and rules). Risks: over-forgetting, false conflict detection, and the
adjudicator becoming a bottleneck on every write. Start with deterministic rules
and a small learned conflict classifier.

## Experiments

See experiments.md: a provenance/taint invariant suite in Rust plus a replay on
STALE-style conflict pairs, and a premise-resistance probe.

## Rust organ angle: verify the memory store, not only test it

The memory store is unsafe-Rust-adjacent code holding user data. `2607.21957`
(KaPilot) is a multi-agent spec-generation framework for unsafe Rust verified with
Kani. Its transferable practices: write specifications from the function's
documentation rather than the code (code-centric specs inherit implementation
flaws), precheck specs for coverage and strength before running the verifier, run
vacuity checks after a successful proof (contradictory preconditions can make any
postcondition trivially pass), and select among candidate specs with
shuffle-and-implication. On 54 Rust functions with ground truth it reaches 88.9%
spec-generation success, with 57.4% of specs equivalent to or stronger than ground
truth; on 70 without ground truth, 71.4%; versus AutoSpec, +14.8% verifiable and
+25.9% equivalent-or-better.

For Rebar: specify each unsafe block of the memory store (index bounds, aliasing,
lifetime of borrowed slots) from its documented invariants, and treat a vacuous proof
as a failed proof - the same rule as a benchmark scorer that passes everything.
