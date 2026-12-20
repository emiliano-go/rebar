# Sources - Provenance-typed store

## 2612.28614 - Proxiima / FAP+G (2026-12-17)
- arXiv: https://arxiv.org/abs/2612.28614
- Table 1, I1: revisions append with `replaces(v', v)` and "v's content payload
  remains intact"; forgetting/restoring and hard erasure are dedicated lifecycle
  operations retaining an erased-target kind witness.
- Table 1, I2: "O(f) = empty for f in F; nonempty O(a) subset F union A for a in
  A ... every admitted non-Fact has grounding support (guaranteeing acyclicity and
  a path into Facts)".
- Table 1, I3: perspectives may reference the same subject with incompatible
  claims without superseding each other.
- Abstract: 165 descendants retracted; 28 (Haiku) / 23 (Sonnet) of 69 responses
  still disclosed forgotten information.
- Section 2: invariants formalized in Lean 4 and enforced by the Rust admission
  layer; "Conformance establishes storage rule enforcement, not downstream
  decision utility."

## 2612.04831 - LongMemOS (2026-12-03)
- arXiv: https://arxiv.org/abs/2612.04831
- Section 2.1: 32 KiB UTF-8 chunking, server-assigned monotonic sequence numbers,
  SHA-256 digest verification interface with byte spans.
- Section 2.2: mandatory pre-filtering by read_scopes, ABAC ceilings
  (public < internal < confidential < restricted), optional as_of time travel.
- Section 2.3: hierarchical Scope URIs, Write-Single/Read-Merge, offline Ed25519
  license, HKDF domain lock.

## 2607.27834 - MemTxn (2026-07-30)
- arXiv: https://arxiv.org/abs/2607.27834
- Abstract: "MemTxn verifies whether an update is supported only by its source.
  It also selects the visible version when facts conflict and restores the
  application-visible state after a fault."
- Figure 1: "30-day return policy -> not 30-day return policy ... lexical overlap
  = 1.0 ... ordered support: unsupported value 'not' -> FAIL ... REJECT
  PRE-COMMIT".
- Abstract: 60 supported originals accepted, 179 hard negatives rejected;
  highest average F1 across 12 configurations, +17.06-24.07 over Dense.

## 2611.20927 - LEDGER (2026-11-16)
- arXiv: https://arxiv.org/abs/2611.20927
- Abstract: "a language model proposes facts and explicit rules decide which value
  is current, which source to trust, and what to delete. Each fact keeps its
  source and the period in which it held."
- Section V-A: deletion leaks - full replay 46 probes, transcript RAG 39, Mem0 18,
  LEDGER 0.

## 2611.20144 - HEAMS (2026-11-15)
- arXiv: https://arxiv.org/abs/2611.20144
- Abstract: "no memory system leads every performance benchmark, and strong
  performance scores may coexist with poor privacy, user-sovereignty, and
  security scores."
- Abstract: recall policies can reduce inappropriate disclosure at a cost in
  helpfulness; recall and retention policies both improve poisoning resistance.

## 2608.12428 - MindMemOS (2026-08-12)
- arXiv: https://arxiv.org/abs/2608.12428
- Abstract: unified entity-property-time structure; dreaming merges redundant
  records and resolves conflicts; LoCoMo 94.03%, PersonaMem 70.63%.

## 2607.06595 - When Agents Remember Too Much (2026-07-06)
- arXiv: https://arxiv.org/abs/2607.06595
- Abstract: long-term memory agents handle sensitive information while consuming
  untrusted sources; introduces the GhostWriter memory-poisoning attack vector.

## Why these papers

They span the full stack of the claim: formal invariants and their empirical
limits (Proxiima), deterministic byte/scope guarantees (LongMemOS), write-support
validation (MemTxn), source trust and deletion (LEDGER), holistic governance
(HEAMS), a unified entity-time structure (MindMemOS), and the adversarial
pressure (GhostWriter) that makes provenance a security property.
