# Organ retrieval

The organ is the retrieval system over Layer 1. Its job is narrow: given a
query, return ranked spans with provenance, without loading the archive
into anyone's context. Serving retrieval is implemented in Rust
(`organ-rs`); there is no Python fallback index.

## Archive format

Ingest stores each source as an immutable, versioned blob
(`documents/<id>.v<n>.bin`) plus a manifest carrying the collection,
owner, tags, and kind of every document. Derived indexes live beside the
archive as sharded sidecars (vocabulary, postings, trigram signatures,
heading chains), memory-mapped and shard-routed. Sidecars and the manifest
are versioned together; a format change requires a re-ingest, and the
loader refuses a mismatched pair instead of guessing.

Ingest guarantees:

- **Fingerprint dedup.** Re-ingesting the same bytes is a no-op. The
  fingerprint is computed before workers copy the blob, in parallel.
- **Section structure first.** Markdown headings become sections (with
  multi-level heading chains), PDFs split per page, spreadsheets become
  sections over rows and cells. Structure is stored, not inferred at
  query time.
- **Scope metadata is mandatory.** Collection, owner, tags, and kind ride
  in the manifest, so queries can be scoped (`owner:x`, `kind:sheet`, a
  doc-id list) without scanning.

## Search channels

All channels run over sharded sidecars in parallel; results fuse with
reciprocal-rank fusion and a stable tie-break on document and section id.

| Channel | What it scores |
|---|---|
| BM25 | Unicode tokens with stemming; postings packed as `(segment, tf)` in one u32 (22 bits segment, 10 bits term frequency), segment norms precomputed. Case and date postings are segment-only. |
| Exact | Whole-token and phrase matches, including field-scoped terms. |
| Field | Heading fields and declared metadata fields, so `title:` and section paths are searchable directly. |
| Date | Dates extracted at ingest (ISO and natural language), matched as ranges and recency. |
| Byte trigram | Quantized byte-trigram signatures per tile, scored by an AVX2 dot product; the tolerance channel for misspellings and partial words. |
| Learned selector | A gated channel that reweights candidates; enabled only where its battery shows a gain. |

Two measured notes on BM25: tokenization uses sort-count segment indexing
over borrowed slices (no per-token allocation on the ASCII fast path), and
near-universal terms are pruned at query time (document frequency above
0.90 of segments, only when a rarer query term exists in the shard),
because their inverse document frequency is near zero while their posting
scans dominate on natural text.

Index shape at scale (measured, natural corpus): about 67 MB of sidecars
for a 114 MB archive, ingest peak RSS about 105 MB, and search medians in
the low hundreds of microseconds at 11 MB, about a millisecond at 114 MB.
Figures are per machine; see [Inference tiers](tiers.md) for the tables.

## Consumer-facing guarantees

- **Doc-id scope.** The consumer passes the ids it is allowed to cite;
  retrieval outside the scope returns nothing, whatever the score.
- **Exact span fetch.** `sections` and `fetch` return the stored bytes of
  a section, so Layer 4 assembles evidence from originals, not summaries.
- **Joins stay in the organ.** Record-shaped sources can be joined on a
  shared key inside one call (`join_on_record`), returning matched rows
  with both provenances.
- **Daemon transport.** The Python consumer talks to a long-lived
  `serve` process holding the archive open (JSON-lines operations:
  `search`, `ingest_blobs`, `sections`, `join_on_record`, `fetch`,
  `find_definition`); if the daemon dies, the adapter falls back to
  spawning the CLI per call. See [The Rust boundary](rust-boundary.md).
