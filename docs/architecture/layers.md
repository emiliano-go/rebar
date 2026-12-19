# The four layers of context

Rebar keeps four kinds of context apart, because each one has a different owner, a different lifetime, and a different burden of proof. The layers are deliberately separate systems; merging them is how invented answers happen.

| Layer | Holds | Implemented in |
|---|---|---|
| **1. Persistent source of truth** | Original documents (immutable, versioned), records, tables, provenance | Record store (SQLite `rebar.db`); Rust organ archive (`documents/<id>.v<n>.bin` plus manifest) |
| **2. Organ retrieval** | Indexes over Layer 1: locate the relevant passage, cell, or table without loading everything | `organ-rs`: BM25, exact, field, date, byte-trigram, and optional learned-selector channels with RRF fusion; exact-span fetch |
| **3. Compressed memory** | Recurrent summaries carried across tiles; guides retrieval, never replaces evidence | Model slow path (torch), Rust decoder slow state, tile and summary state in the trainer |
| **4. Active context** | The bounded working set for one operation: request, evidence, computed values, verification flags | Typed `ContextPackage` in `organ-rs/src/context.rs`; the Python consumer's span assembly |

## What may not leak across layers

- **Upward invention is blocked.** Layer 3 summaries and Layer 4 working sets can point at evidence; they cannot become evidence. An answer value must appear in Layer 1, in the user's own words, or the turn abstains.
- **Possessive what-is questions stay out of the archive.** A matching taught fact answers first; other possessive turns go through the tool pipeline with documents blocked, and only an untaught fact-mode miss may hand off to documents. A typo in a personal question must not turn into a document citation.
- **The archive never enters the model window.** Retrieval returns spans into Layer 4; the decoder's window stays its trained reach (128 bytes on the shipped arm, 2,048 on the long profile). Larger windows exist in configuration, labelled *extrapolated*, and nothing claims 32K as a trained property.
- **Growth is allowed at the bottom only.** The archive can grow to hundreds of megabytes while Layer 4 stays small, because retrieval fetches exact spans instead of loading collections.

## Why four layers instead of one context window

A single window forces every lifetime into one budget: the document you uploaded in March, the summary from the last turn, and the sentence you just typed all compete for the same slots, and whichever loses is silently forgotten. The layer split makes each lifetime explicit and puts a gate at every boundary:

- Layer 1 → Layer 2 happens at ingest, with fingerprints and dedup.
- Layer 2 → Layer 4 happens per query, with ranked spans and provenance.
- Layer 3 is carried state, useful for continuity, worthless as proof.
- Layer 4 is verified before use (see [Context package](context-package.md)); verification outcomes are recorded as flags on the package (the builder still returns it); refusing on a failed flag is the caller's job, and the consumer's handlers abstain on incomplete evidence.

## The turn, layer by layer

A request enters through the [Router](router.md). If the rules cannot route it, the [Decoder](decoder.md) proposes a canonical form under grammar, and the proposal replays through the same router. Retrieval, when the turn needs documents, runs in Layer 2 and delivers spans into Layer 4. Records are written to Layer 1 behind confirm gates and journaled (see [Memory and records](memory.md)). The full walkthrough is [A turn, end to end](../start-here/the-turn.md).
## Reference: one turn across the layers

```text
user text
  |
  v
Layer 4 (active): hostile screen, resolution notes, pending-confirm state
  |  unresolved? ----> decoder repair (Layer 3 state guides, Layer 4 gates)
  v
Router (engine core + core-rs): tool verdict, or named abstention
  |-- record tool --> Layer 1 store: CRUD behind confirm gates, journaled
  |-- doc question -> Layer 2 organ: ranked spans (SourceRefs)
  v
Layer 4 (active context): evidence package assembled, spans cited by section
  |
  v
answer computed from evidence, or abstention naming the stopping step
```

## Boundary rules, concretely

| Crossing | Rule | Enforced by |
|---|---|---|
| Layer 1 -> Layer 2 (ingest) | Bytes are immutable and versioned; re-ingest of identical bytes is a no-op (fingerprint dedup). | Organ archive (`organ-rs`), manifest v2. |
| Layer 2 -> Layer 4 (retrieval) | Only scoped, ranked spans enter; doc-id scope is a hard filter, not a ranking hint. | `search_scoped` + consumer doc-id scope. |
| Layer 3 -> Layer 4 (summaries) | Carried summaries guide and compress; they never become citable evidence. A value must exist in Layer 1 or in the user's words. | Copy gate; consumer handlers require spans or records. |
| Layer 4 -> Layer 1 (writes) | Mutations pass confirm gates and journal before/after state; possessive questions read facts, never the archive. | Handle pipeline gates; facts-first possessive path. |
| Decoder -> anywhere | Proposals replay through the full pipeline with gates re-run; a blocked proposal leaves the original refusal standing. | `core_py/fallback.py` replay step. |
