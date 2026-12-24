<!-- description: The organ-rs document archive: immutable document storage, section segments, six retrieval channels, RRF fusion, and scope matching. -->

# Organ retrieval

The retrieval organ (`organ-rs`) returns ranked heading sections with provenance
without loading the archive into context. Serving retrieval is Rust-only. A
missing or failed organ produces an abstention, not a quieter fallback index.

`REBAR_ORGAN_RS=0` opts out; document ingest then refuses because there is no
Python index. `REBAR_ORGAN_RS_ARCHIVE` names the archive.

## Archive format

Ingest stores each source as an immutable, versioned blob
(`documents/<id>.v<n>.bin`) plus `manifest.tsv` (format marker, id, version,
length, fingerprint, collection, owner, tags, kind). `fetch` reads exact byte
ranges; the corpus is never assembled in memory. Shards are assigned by a
fingerprint of the document id.

Derived indexes persist per shard and are validated against the manifest and
the shard's document-set fingerprint. A missing or stale sidecar is rebuilt by
streaming that shard's documents. Spreadsheets share the manifest but are served
by the structured sheet organ instead.

Ingest guarantees:

- **Fingerprint dedup.** Re-ingesting identical bytes is a no-op at the same
  version.
- **Structure at ingest.** Documents stream in tiles. Headings detected at line
  starts build a heading stack; heading-bounded runs become segments owned by
  the current section. Each tile carries a quantized byte-trigram signature.
- **Scope metadata is mandatory.** Collection, owner, and tags ride in the
  manifest, so queries scope by `collection:`, `owner:`, `tag:`, `doc:`,
  `after:`, and `before:` without scanning.

## Tokenization and expansion

The tokenizer emits lowercased and case-preserved tokens in one pass. Unicode
combining marks are composed; tokens include underscores so snake_case handles
stay whole. Index expansion adds each surface token, its stem, and each
underscore part of two or more characters. The same expansion runs on the query
side, so a query for `painting` matches a document containing `paint`.

## The channels

Channels score segments, tiles, or sections and fuse by reciprocal rank. One
owned string per distinct term lives in the vocabulary file; postings are keyed
by term id.

| Channel | Mechanism |
|---|---|
| BM25 | Term-frequency postings with length normalization; near-universal terms are pruned when a rarer term carries the query. |
| Exact (case) | Case-bearing token postings; uppercase-bearing query tokens are preferred. |
| Field | Document-id tokens weight three times per section; header tokens weight twice, including stems. |
| Date | Dates are extracted at ingest and also kept as per-section min/max ranges for scope filters. |
| Byte trigram | A quantized 256-dim trigram signature per tile; admitted through the trigram gate. |
| Learned selector | Optional hashed-bucket embeddings and per-section keys scored by dot product against a trained threshold. |

The trigram gate admits trigram hits only when a lexical or learned hit exists,
or the best dot product clears a higher bar. Trigram results are a tiebreaker
and rescue, never the sole witness.

## Shard routing and fusion

`search_scoped` selects shards by per-shard centroid cosine plus presence
bonuses for shards containing query terms. Shard work runs on scoped threads
above a size threshold and serially below it. A failed worker loses its shards
and the merge proceeds with the rest: degraded recall, never a hang.

Channels fuse with reciprocal rank fusion, `1 / (60 + rank)` per channel,
summed per section. Channel bits are recorded on each hit: `bm25`, `trigram`,
`exact`, `field`, `date`, `learned`. Ties break on `(doc_id, section_start)`, a
total order that keeps parallel search deterministic. Hits are `SourceRef`s
(doc id, version, byte start/end, section header chain) plus score and channel
list.

Scope matching is per section against document metadata: doc-id list,
collections, owners, and any-of tags must match. `after:` requires the section's
maximum date to be at or after the bound; `before:` requires its minimum date to
be at or before the bound. Out-of-scope sections contribute nothing, whatever
their score.

## Consumer guarantees

- **Doc-id scope.** The consumer passes the ids it may cite; retrieval outside
  the scope returns nothing.
- **Exact span fetch.** `sections` lists section refs; `fetch` returns the
  stored bytes of a byte range, so evidence is assembled from originals.
- **Joins stay in the organ.** `join_on_record` matches sections across
  documents sharing stemmed anchor terms and requires the relationship to be
  attested inside the same window.
- **Daemon transport.** The Python consumer talks to a long-lived `serve`
  process; if the daemon dies, the adapter falls back to spawning the CLI per
  call.

## See also

- [Consumer and resolution](consumer.md)
- [The Rust boundary](rust-boundary.md)
- [Organs and organelles](../body/organs.md)
