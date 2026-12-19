# Organ retrieval

The organ is the retrieval system over Layer 1 (`organ-rs`). Its job is narrow: given a query, return ranked heading sections with provenance, without loading the archive into anyone's context. Serving retrieval is Rust-only; there is no Python fallback index, and a missing or failed organ means abstention, not a quieter search.

## Archive format

Ingest stores each source as an immutable, versioned blob (`documents/<id>.v<n>.bin`) plus `manifest.tsv` (format marker `1`, id, version, length, FNV fingerprint, collection, owner, tags, kind). `fetch` reads exact byte ranges only; the corpus is never assembled in memory. Default shard count is 16, assigned by FNV hash of the document id.

Derived indexes persist per shard in `index/shard-<nn>.bin`, validated against the manifest and the shard's document-set fingerprint. A missing or stale sidecar is rebuilt by streaming only that shard's documents. Spreadsheets share the manifest (`kind=1`) but carry no text sections; they are served by the structured sheet organ instead (`find_tables`, cell addressing in `sheet.rs`). A learned selector model, when trained, persists as `learned.bin` (magic `ORGLEARN`, version 1).

Ingest guarantees:

- **Fingerprint dedup.** Re-ingesting identical bytes is a no-op at the same version, which makes bulk re-ingest of a directory cheap.
- **Structure at ingest, not at query time.** Documents stream in 1024-byte tiles. Headings detected at line starts push a heading stack (joined as `A > B` chains); each heading-bounded run inside a tile becomes a **segment** belonging to the current section, and each tile carries a quantized byte-trigram signature (256 dimensions).
- **Scope metadata is mandatory.** Collection, owner, and tags ride in the manifest, so queries scope by `collection:`, `owner:`, `tag:`, `doc:`, `after:`, and `before:` tokens (parsed by `Query::parse`) without scanning.

## Tokenization, stemming, expansion

The tokenizer emits lowercased tokens plus case-preserved tokens, in one pass (`tokenize_both`): Unicode combining marks (U+0300 to U+036F) are composed onto the previous character, so accented text tokenizes the same decomposed or composed; the ASCII fast path borrows slices instead of allocating. Tokens include underscores, so snake_case handles stay whole.

Index expansion per segment: each surface token, its stem, and each underscore part of 2+ characters, with term frequencies merged when a stem or part collides with a surface form. The stemmer is a light deterministic suffix stripper for ASCII alphabetic words of 4+ letters (`ies` to `y`, doubled-consonant trimming after suffix removal, and similar rules); because it runs identically at index and query time, a query for `painting` and a document containing `paint` share a stem. The same expansion runs on the query side.

## The seven channels

Channels score **segments** (or tiles, or sections): BM25 keeps only the best segment per section before fusion, while the other channels add every hit's rank (field, date, and learned already score sections directly). Interning is global: one owned string per distinct term in `vocab.bin`, postings keyed by u32 term id.

| Channel | Mechanism |
|---|---|
| BM25 | Postings pack `(seg_id, tf)` into one u32 (22-bit segment id, 10-bit tf; segment tf is at most 512 by construction). `k1` 1.5, `b` 0.75, idf `ln(1 + (n - df + 0.5) / (df + 0.5))`, per-segment length norms precomputed. Near-universal terms (df above 0.90 of segments) are pruned when a rarer term (df at most 0.50) carries the query. Top 30 segments. |
| Exact (case) | Case postings hold segment ids once per distinct case-bearing token (only tokens containing an uppercase letter are indexed). Matches prefer uppercase-bearing query tokens. Top 20. |
| Field | Field postings weight document-id tokens three times on every section and header tokens twice (plus stemmed forms), so `title:` and section paths are searchable directly. Top 20. |
| Date | Dates are extracted at ingest behind a cheap separator gate (`-`, `/`, `.`), interned as `YYYYMMDD` ids, and also maintained as per-section min/max ranges used by scope filters. Top 20. |
| Byte trigram | Quantized 256-dim trigram signature per 1024-byte tile, integer dot product. Cosine floor 0.15. Top 20 tiles, admitted through the gate below. |
| Learned selector | Optional. Tokens embed by hashed buckets (512 buckets, 32 dims) summed into a query vector; per-section keys are precomputed at ingest and scored by dot product against a trained threshold. Top 20 above threshold. |
| Entity-passage PPR | Optional (`REBAR_PPR=1`, off by default). Sections and entity keys form a bipartite graph; the query's entities seed a personalized PageRank (damping 0.85, L1 tolerance 1e-6) weighted by HippoRAG node specificity `1/degree`, and L1-normalised section mass becomes an RRF contribution. Per-shard CSR graphs persist in `index/ppr-<nn>.bin` (magic, version, live-document-set fingerprint, FNV checksum); a missing, stale, corrupt or older-version sidecar is rebuilt from that shard's documents. Top 50. |

PPR is the only channel that can bridge two sections sharing an entity but
no query term. Entities are the folded, stemmed spellings of content
tokens, capitalised spans, link-target segments and their multilingual
variants, so `München`/`Munchen`, `running`/`run` and `New York`/`new-york`
meet in one node. Nodes are keyed by `(owner, alias)`: two tenants that both
mention "Alice" get two nodes, so mass never crosses an owner boundary.
Seeds are capped and taken most-specific-first, only from entities with an
in-scope section, and the walk itself is masked to live, in-scope sections.
The graph is derived state: it opens lazily, is capped by explicit entity,
edge and iteration budgets, and a failed rebuild disables the channel rather
than failing the query.

**The trigram admission gate** is the subtle part: trigram hits are held back until fusion knows whether any lexical or learned channel fired. They are admitted only if a lexical (or learned) hit exists, or the best dot product clears a higher bar (0.35 of the maximum integer dot). At scale, exact-hash collisions make a trigram-only result set mostly noise; the gate makes the tolerance channel a tiebreaker and a rescue, never the sole witness.

## Shard routing and parallelism

`search_scoped` first selects shards (`router_select`): per-shard centroid cosine against the query's sparse vector (weight 2.0), plus presence bonuses when the shard holds any expanded term in BM25 postings (+1.0), case postings (+0.5), field postings (+0.5), or date postings (+0.5). `max_shards` caps the fan-out; the default searches all.

Shard work runs on scoped threads when total tiles plus segments reach 3000, serially below that (thread spawn would dominate a 50 µs query). A failed worker loses its shards and the merge proceeds with the rest: degraded recall, never a hang or a panic across the boundary. A global vocabulary and cached thread-count mean per-query allocation stays out of the hot path.

## Fusion and scope semantics

Channels fuse by reciprocal rank fusion, `1 / (60 + rank)` per channel, summed per section, with channel bits recorded on each hit (`bm25`, `trigram`, `exact`, `field`, `date`, `learned`, `ppr`). Ties break on `(doc_id, section_start)`, a total order, so parallel search cannot produce run-dependent ordering. Hits are `SourceRef`s (doc id, version, byte start/end, section header chain) plus score and channel list.

Scope matching is per section against its document metadata: doc-id list, collections, owners, any-of tags must match; `after:` requires the section's maximum date to be at or after the bound, `before:` requires its minimum date to be at or before the bound (a section with no dates fails a date bound). Out-of-scope sections contribute nothing, whatever their score.

Recorded shape on a natural corpus (AMD Ryzen 7 5800X; recorded figures, documented 15/12/26, not re-measured on 17/12/2026): about <!--m:retrieval.114mb.sidecar_mb-->67<!--/m--> MB of sidecars for a 114 MB archive, ingest peak RSS about <!--m:retrieval.114mb.ingest_rss_mb-->105<!--/m--> MB, search medians in the low hundreds of microseconds at 11 MB and about <!--m:retrieval.114mb.rust_search_ms-->1.1<!--/m--> ms at 114 MB. Bare-metal host specifications and per-machine tables are in [Inference tiers](tiers.md); ingest at 114 MB recorded <!--m:retrieval.114mb.rust_ingest_s-->0.68<!--/m--> s wall.

## Consumer-facing guarantees

- **Doc-id scope.** The consumer passes the ids it may cite; retrieval outside the scope returns nothing (see [Consumer and resolution](consumer.md)).
- **Exact span fetch.** `sections` lists section refs; `fetch` returns the stored bytes of a byte range, so Layer 4 assembles evidence from originals, not summaries.
- **Joins stay in the organ.** `join_on_record` matches sections across documents sharing stemmed anchor terms, in one call, and the match carries the consumer's trailing-e tolerance (`leave`/`leav`) and its 4096-byte window: a relationship must be attested inside one window, not merely somewhere in one long section. The Python span scan stays as the fallback for what the archive cannot see (the `### file (kind)` header line the consumer prepends), and it is the parity reference for the Rust rule. Measured on 200 documents / 1400 sections, the fallback path went from <!--m:retrieval.join_fallback_before_ms-->6.2<!--/m--> ms to <!--m:retrieval.join_fallback_after_ms-->0.39<!--/m--> ms per query and the mixed join set from <!--m:retrieval.join_mixed_before_ms-->1.62<!--/m--> ms to <!--m:retrieval.join_mixed_after_ms-->0.08<!--/m--> ms per query (see `perf/README.md`).
- **Daemon transport.** The Python consumer talks to a long-lived `serve` process (JSON-lines operations listed in [The Rust boundary](rust-boundary.md)); if the daemon dies, the adapter falls back to spawning the CLI per call.
## Reference: from document bytes to segments

```text
report.md (bytes)
  # Finance
  ## Q3
  sales rose in june...
  # People
  Marta manages the ledger...
        |  stream in 1024-byte tiles; headings at line starts push a stack
        v
tiles:        t0 (1024 B, section "Finance > Q3")   t1 (.. "People")
segments:     heading-bounded runs inside tiles, each owned by one section
sections:     (start, end, header chain, date_min, date_max) per heading run
postings:     term -> packed (seg_id, tf) u32 entries, per shard
tile keys:    quantized 256-dim trigram signature per tile
```

Segment formation is mechanical: inside one tile, heading positions are the bounds; each run between bounds is one segment under the heading stack as it stood when its first line was read. A heading at byte 0 renames the opening (nameless) section instead of creating an empty one at the front. Field postings are then added per section: document-id tokens at weight three on every section, header tokens at weight two, stems included.

## Reference: BM25 as implemented

```rust
// organ-rs/src/lib.rs (trimmed): k1 = 1.5, b = 0.75 via precomputed norms
let df = post.len() as f64;
let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
if present.iter().any(|(post, _)| (post.len() as f64) <= 0.5 * n) {
    present.retain(|(post, _)| (post.len() as f64) <= 0.90 * n);  // prune near-universal terms
}
// per posting entry: packed (seg_id, tf)
let s = idf * ((tf_f * (K1 + 1.0)) / (tf_f + K1 * norm));
```

The pruned terms are the stopwords of natural text: at df above 0.90 their idf is about 0.1 against about 6 to 9 for a rare term, while their posting lists are the longest the scan touches. The guard (a term at df at most 0.50 must be present) keeps a query made only of common words honest.

## Reference: fusion and the trigram admission gate

```rust
// organ-rs/src/lib.rs (trimmed): RRF delta per channel add is 1.0 / (60.0 + rank)
macro_rules! add {
    ($sec:expr, $rank:expr, $bit:expr) => {
        out.adds.push((((si as u64) << 32) | ($sec as u64),
                        1.0 / (60.0 + $rank as f64), $bit));
    };
}
// trigram hits are held back until we know whether any lexical
// (or learned) channel fired: trigram-only results must clear a
// higher bar, else hash collisions at scale produce false hits.
let tri_threshold = (0.35f32 * 127.0 * 127.0).ceil() as u32;
if lexical_any || learned_any || max_dot >= tri_threshold {
    for (key, rank, _) in pending_trigram { /* add with bit 2 */ }
}
```

Channel bits recorded on hits: 1 bm25, 2 trigram, 4 exact, 8 field, 16 date, 32 learned. Per-channel caps before fusion: BM25 keeps its best 30 segments (collapsed to best segment per section), trigram/exact/field/date/learned keep 20 each. Final order: fused score descending, then `(doc_id, section_start)`.

## Scope syntax examples

| Query | Meaning |
|---|---|
| `quarterly sales` | Plain text query, all shards. |
| `sales collection:finance` | Restrict to documents whose manifest collection is `finance`. |
| `sales owner:emiliano tag:work` | Owner must match; any-of tags must intersect. |
| `sales doc:ledger-q3` | Only that document id (the consumer's doc-id scope uses the structured form). |
| `sales after:2026-01-01 before:2026-04-01` | Section must contain a date on each side of the bounds (max date at or after `after:`, min date at or before `before:`); undated sections fail a date bound. |

Shards are selected before channels run (`router_select`): centroid cosine of the query sparse vector (weight 2.0) plus presence bonuses for BM25 (+1.0), case (+0.5), field (+0.5), and date (+0.5) postings. `--shards N` / `max_shards` caps the fan-out; the default searches every shard.

## Measured shape (recorded figures)

These are recorded figures from host A (AMD Ryzen 7 5800X), documented 15/12/26 and not re-measured on 17/12/2026:

| Corpus | Machine | Rust ingest | Rust search (median) | Python search | Index RSS class |
|---|---|---|---|---|---|
| 11 MB | AMD Ryzen 7 5800X | <!--m:retrieval.11mb.rust_ingest_s-->0.16<!--/m--> s | <!--m:retrieval.11mb.rust_search_us-->307<!--/m--> µs | <!--m:retrieval.11mb.python_search_us-->38,952<!--/m--> µs | about <!--m:retrieval.11mb.ingest_rss_mb-->20<!--/m--> MB at ingest |
| 114 MB | AMD Ryzen 7 5800X | <!--m:retrieval.114mb.rust_ingest_s-->0.68<!--/m--> s wall (after the Dec 14 batch; the earlier table recorded 1.35 s) | about <!--m:retrieval.114mb.rust_search_ms-->1.1<!--/m--> ms | <!--m:retrieval.114mb.python_search_us-->410,552<!--/m--> µs | about <!--m:retrieval.114mb.ingest_rss_mb-->105<!--/m--> MB at ingest, <!--m:retrieval.114mb.sidecar_mb-->67<!--/m--> MB of sidecars |

The two ingest figures differ because the later run includes the parallel fingerprint pre-pass and single-pass trigram quantization; the 0.68 s figure is the changelog's Dec 14 entry, and the earlier 1.35 s is the prior table's. Per-machine tables (including the low-power laptop used for cross-checks) are in [Inference tiers](tiers.md), under its bare-metal host specifications.

## Failure modes worth knowing

- A failed parallel worker loses its shards for that query only; the merge proceeds. Recall degrades silently for that call, which is acceptable for search and unacceptable everywhere else in the system, so search is the only place this policy exists.
- A stale sidecar is rebuilt from that shard's documents on open, streaming, so a large archive does not need a full re-ingest to repair one shard.
- Trigram-only queries below the admission bar return nothing rather than weak hits. If a misspelled query returns empty, the cause is usually this gate combined with zero lexical overlap, not a missing document.
- Date scope bounds compare against section date ranges, not document dates: a long document with one dated section scopes that section in and the rest out.
## Deletes, versions, and re-ingest

`delete(doc_id)` removes **every version** of the document (slugifying the id first when the exact id is unknown), rewrites the manifest, deletes any sheet sidecars for it, and rebuilds the one affected shard by streaming its remaining documents. Deleting a nonexistent id is an error (`no such document`), surfaced through the daemon as an `{"error": ...}` reply the adapter turns into a fallback attempt and then a failure. Re-ingesting changed bytes under the same id creates version `n+1`; identical bytes dedup by FNV fingerprint and do not create a version. `fetch` and `SourceRef`s always pin `(doc_id, version)`, so a hit taken before a re-ingest still resolves to the bytes it was scored on, and `ContextPackage` conflict detection (same doc and section, two versions) exists precisely because old and new versions can co-occur in one package.

## The spreadsheet organ

Sheet documents (`kind=1`) bypass text sections entirely. At ingest the workbook is stored structured (`sheets/`), and `find_tables(query, k)` scores candidate tables (header inference in `sheet.rs:infer_table`: header row, column index, typed cells with A1 addressing) returning `TableHit`s with the table range. The consumer then reads cells through the sheet API rather than spans: sales sums over sheets resolve through the same multisource machinery as CSV files (see [Consumer and resolution](consumer.md)), with the sheet file cited per source in the rationale. Deleting a sheet document removes its structured sidecars with the manifest entry, in the same operation as text documents.

## The event/timeline organ

`organ-rs/src/events.rs` turns the archive's turn sections into typed
events and answers structured memory questions from them. Extraction is
closed-class: a speaker from the section header, a said date from the turn
header, an event date from an absolute date or a relative expression
resolved against the said date, an attribute from possessive/state shapes
("my phone number is ...", "I live in ..."), a preference from stance
markers, a quantity from a number plus unit, and entities from the value.
Month names come from the language packs; nothing matches a benchmark, a
question id or an answer.

The index is keyed by the archive identity and persisted at
`index/events.bin` (magic, schema version, identity, events, per-document
scope). Open reads the sidecar only when the version and identity match;
otherwise the index is rebuilt from the archive. Ingestion changes the
identity, so the next read rebuilds. The write is temp-file + rename.

Queries: `search` ranks events by stem overlap with the question;
`profile` groups by attribute key and returns history, latest value,
validity intervals and contested values; `aggregate` computes count, sum,
difference, average or interval when the question asks for one;
`timeline` is the chronological profile; `claims` is the person's own
deduped claims newest first; `conflicts` filters to groups still contested;
`check` judges a candidate answer. `as_of` (YYYYMMDD) bounds every read to
what was known by that date.

Validity is not re-implemented here: the profile feeds the shared
`TemporalLedger` (`memory_organs.rs`) and reads its history and current
view. A later value closes the older edge at its own start, an older fact
inserted late is kept as history, and two values at one instant stay open
and contested instead of a silent pick.

Isolation is the scope every read takes: `doc_ids`, `collections`,
`tags_any`, `owners`, `after`/`before`. An empty filter means all documents
in this archive. A tenant is one archive root, an owner is the manifest
owner, and a space maps to a collection. Budgets: events per document,
events per archive, index terms per event, entities per event, and batched
section reads.

## Training the learned channel

`rebar-organ train-learned <archive> <pairs.tsv> [--epochs N] [--lr F]` trains the selector over (query, document) pairs: tokens embed through 512 hashed buckets into 32 dimensions, section keys are precomputed per shard at ingest or training time, and the decision threshold is stored in `learned.bin` alongside the weights. At query time the channel only fires above threshold, and its hits pass through the same trigram admission logic as lexical channels (a learned hit can admit held trigram hits). With no `learned.bin` in the archive the channel is absent, not zero-weighted: `search` results differ by the channel list on each hit, which makes A/B comparisons of the channel honest by construction.
## Ingest pipeline, step by step

1. **Fingerprint pre-pass (parallel).** `ingest_many` hashes every input file on scoped worker threads before any worker copies bytes, so dedup decisions are made once, up front, instead of per worker.
2. **Copy and version.** New bytes write `documents/<id>.v<n>.bin`; identical fingerprints reuse the existing version. Blobs arriving through the daemon (`ingest_blobs`) take the same path from memory.
3. **Index per shard.** Each shard streams its documents tile by tile: headings form sections, heading-bounded runs form segments, tiles carry trigram signatures, and postings (BM25 packed, case, field, date) are built per segment with sort-count tokenization. Learned per-section keys are computed for the new range when a learned model is present.
4. **Persist.** `flush()` writes dirty shards (`index/shard-<nn>.bin`), the global `vocab.bin`, sheet sidecars, and the manifest. The daemon's `ingest` op defers the save across the file loop and flushes once at the end, so a directory ingest is one manifest write, not one per file.

`archive.cfg` holds exactly one line, `shards=<n>` (default 16, written at `init`). Shard assignment is FNV of the document id modulo the shard count, so changing the count after ingest is a re-init plus re-ingest, not a migration.

## Delete and version semantics

`delete(doc_id)` resolves the id (slugifying when the exact id is unknown), removes **all versions** of the document from the version map, rewrites the manifest, drops in-memory sheet workbooks for the id, deletes sheet sidecar files prefixed `<id>.`, and rebuilds the affected shard by streaming its remaining documents. Deleting a nonexistent document errors (`no such document: <id>`), which the daemon returns as `{"error": ...}`. There is no soft delete and no trash: forget means forget, behind the engine's confirm gates on the Python side.

`SourceRef`s pin `(doc_id, version)`, so hits taken before a re-ingest still fetch the bytes they were scored on. That pinning is what makes `ContextPackage` version-conflict detection meaningful: two versions of one section in one package is a reportable conflict, not a deduplication.

## Sheet inference rules

`sheet.rs:infer_table` decides the header row mechanically: row 1 is the header exactly when it has at least one non-empty cell and every non-empty cell is text (numbers in row 1 mean headerless, column names fall back to letters `A`, `B`, ...). Column types are inferred from the data values below the header (`infer_type` per column). `TableData` then exposes data rows only (header excluded when present) with **absolute** sheet row numbers, so a cited row number is the spreadsheet's row, not the table-relative index. Formula cells keep their formula text on `Cell.formula` beside the cached value; aggregates read computed/display values through the same `CellValue` API the multisource reader uses.
## The stemmer, rule by rule

`token::stem` is a light deterministic suffix stripper, identical at index and query time. Words shorter than 4 bytes, non-ASCII words, and words containing non-alphabetic bytes are returned unchanged. Otherwise, in order:

| Rule | Condition | Result |
|---|---|---|
| `ies` -> `y` | stem at least 2 chars | `parties` -> `party` |
| strip `ing` | stem at least 3 chars | `painting` -> `paint`, then doubled-consonant trim (`running` -> `run`) |
| strip `ed` | stem at least 3 chars | `painted` -> `paint`, same trim |
| strip `sses`, `xes`, `zes`, `ches`, `shes` | suffix present | `caresses` -> `caress` pattern (stem returned as-is) |
| strip `es` | stem at least 3 chars, word does not end `ss` | `wishes` handled above; `boxes` covered by `xes` |
| strip final `s` | stem at least 3 chars, not ending `ss` or `us` | `sales` -> `sale`, but `business` and `status` keep their `s` |

`strip_double` removes one of a doubled final consonant (not a vowel) after `ing`/`ed` stripping. The point is not linguistic correctness; it is that query and document sides run the same function, so `painting` and `paint` collide by construction while `status` never stem-breaks into a different token than the one indexed.

## Heading stack semantics

`index_stream` walks the document in 64 KiB reads accumulated into 1024-byte tiles, tracking line starts across tile boundaries. Headings are detected per tile; `apply_heading` either renames the current section when it is still empty at exactly the heading's byte offset (the document-opener case: no leading empty section is created), or closes the current section at the heading offset and opens a new one. A stack of `(level, text)` yields the joined header chain (`Finance > Q3 > Sales`), and that chain is both the `section` field on every `SourceRef` and the field-postings input (header tokens at weight two). Sections with no heading keep an empty header; segments before the first heading belong to that initial section with its date range computed from their own contents.

## Tokenizer details worth knowing

- `tokenize_both` returns `(lowercased, case-preserved)` token lists in one pass. Combining marks U+0300..U+036F compose onto the previous character, so decomposed and composed accented text tokenize identically.
- Tokens may contain underscores and digits; the ASCII fast path (`tokenize_ascii_cows`) tracks whether a token bore any uppercase letter, which is how case postings decide indexability without a second scan.
- Index-side expansion merges counts: surface form, stem, and underscore parts (2+ chars) land in one sorted merge, so a term that is both a surface form and another token's stem gets summed tf, not two postings.
- `py_stems` (daemon `py_stems` op) runs `py_token_stem` over every vocabulary term into a sorted set; the Python consumer's stem gate is therefore the Rust stemmer's vocabulary, not a Python reimplementation that could drift.

## Sheet parsing

Spreadsheet inputs parse through `sheet.rs`: delimited text via `parse_delimited(bytes, delim)`, XLSX via `parse_xlsx`, and `parse_workbook_bytes(bytes, id, version, hint_name)` dispatching on the hint. Cells carry `CellValue` (empty, text, number, bool, error) plus an optional formula string on `Cell`, with display conversion and A1 addressing (`parse_a1`, `col_letters`). At ingest, sheet documents store the workbook structured and register manifest entries with `kind=1`; no text sections, tiles, or postings are built for them, which is why text search never returns a sheet as a passage and sheet questions resolve through `find_tables` plus the multisource reader instead.

## Definition lookup mechanics

`find_definition(name)` scans stored bytes for definition headers only: the byte-level `text_defines` check looks for `def ` or `class ` keywords followed by the target name as a word (word characters are `[A-Za-z0-9_]`), case-insensitively over ASCII. Usage sites, mentions, and prose about the name do not count. The daemon returns the defining section's `SourceRef` plus its full section text; the consumer's `_answer_doc` additionally prefers sections whose headers define the name, which is how a definition query beats topical retrieval over the same words.
## Ingest pipeline, as implemented (`Archive::ingest_many`)

Single-item ingests take the serial path. Multi-item ingests run four phases:

1. **Parallel fingerprint pre-pass.** When there are more than 8 items and more than one worker (`par_workers(16)` capped by item count), files are grouped round-robin by index (`i % workers`) across scoped threads, each computing `(len, FNV hash)` via `fingerprint_of`. The reads are page-cache hot by the time workers re-read them for copying, which is why the pre-pass costs wall time but little total IO. Any worker error or panic aborts the whole ingest with that error.
2. **Dedup and prep.** Each item's id is the explicit `doc_id` or the file stem, slugified (`slugify`, fallback `"doc"`). Dedup requires an existing latest version with **all** of: same id, same length, same fingerprint, text kind, and sanitized collection/owner/tags equal to the request. A hit reuses that `DocMeta` and skips copying entirely. If the id already has versions, or the same id appears twice in one batch, the whole batch falls back to serial ingest (`fallback_serial`): version assignment under concurrency is not worth the race.
3. **Parallel indexing.** Distinct new documents enter `finish_preps` with preassigned `(id, version)` pairs (`next_version`), so workers never negotiate versions.
4. **Persist.** Shards touched are marked dirty and saved by `flush()` together with the manifest and vocabulary. The daemon `ingest` op defers saving across a whole path list and flushes once.

`ingest_blobs` runs the same dedup/fingerprint semantics over in-memory bytes (the consumer's decoded formats), with the source held in `PrepSource::Bytes` instead of a path.

## Tokenizer and stemmer reference

`tokenize_both(text)` returns `(lowercased, case_preserved)` in one pass. Combining marks (U+0300..U+036F) compose onto the previous character, so decomposed and composed accented spellings tokenize identically. Tokens may contain underscores and digits. The ASCII fast path (`tokenize_ascii_cows`) borrows slices (`Cow`) and tracks per-token uppercase presence, which case postings need; the Unicode path composes first, then splits the same way.

The stemmer matches query and document sides exactly, which is the only correctness property it needs:

| Rule | Condition | Example |
|---|---|---|
| Identity | length < 4, non-ASCII, or any non-alphabetic byte | `status`-length guard aside, `café` untouched |
| `ies` -> `y` | stem at least 2 chars | `parties` -> `party` |
| strip `ing`, then doubled-consonant trim | stem at least 3 chars | `painting` -> `paint`; `running` -> `run` |
| strip `ed`, then doubled-consonant trim | stem at least 3 chars | `painted` -> `paint` |
| strip `sses`/`xes`/`zes`/`ches`/`shes` | suffix present | `watches` -> `watch` |
| strip `es` | stem at least 3 chars, word does not end `ss` | `goes` -> `go` pattern |
| strip final `s` | stem at least 3 chars, not ending `ss` or `us` | `sales` -> `sale`; `business`, `status` unchanged |

Index expansion merges surface, stem, and underscore parts (parts of 2+ chars) into one posting with summed tf when forms collide; query expansion (`expand_terms`) builds the same set (surface, underscore parts, stem, deduplicated). `py_stems` runs `py_token_stem` over every vocabulary term into a sorted set, so the Python consumer's stem gate is the Rust stemmer's vocabulary by construction, not a reimplementation that can drift.

## Open-time validation

`Archive::create` writes `archive.cfg` (`shards=<n>`, floored at 1) and an empty manifest when absent, then opens. `open` reads the shard count back, parses the manifest (id, version, len, fingerprint, collection, owner, tags, kind per line), and validates: every document file's size must equal its manifest length (a mismatch is a hard error naming the file), the manifest fingerprint is computed over the doc set, and stale sidecars from older formats (the pre-vocab v7 shape) force a full rebuild because they cannot be trusted without their vocabulary. Surviving sidecars parse in parallel; missing or stale ones rebuild serially per shard by streaming that shard's documents. The practical consequence: deleting `index/` is a safe repair operation, and copying an archive directory works without any registration step.
## Persistence mechanics (`save_shard`, `flush`, rebuild)

Shard writes are atomic by construction: `save_shard` serializes the shard with the manifest fingerprint and the shard's document-set fingerprint, writes `shard-<nn>.tmp`, then renames over `shard-<nn>.bin`. A crash mid-write leaves either the old sidecar or the new one, never a torn file, and the fingerprint check on open routes the torn case (should it ever occur) into a rebuild. The global vocabulary saves only when its length changed since the last save (an atomic counter tracks the saved length), so steady-state shard saves do not rewrite `vocab.bin`.

`persist_shard` is the deferred-save valve: with `defer_save` set (the daemon `ingest` op sets it for a whole path list), shards accumulate in `dirty_shards` and `flush()` saves exactly those, once, at the end. Without the deferral, each finished shard persists immediately. Rebuilds (`rebuild_shard`) follow a fixed order: stream the shard's documents back through `index_stream`, then `compute_avgdl()`, `compute_norms()`, `compute_centroid_sum()`, learned keys when a model is present, and finally `persist_shard`. Norms and centroids are therefore always consistent with the postings they were computed from, in the same operation that rebuilds them.

Learned keys update incrementally: `compute_learned_keys_range(si, from_sec)` embeds only sections from `from_sec` onward (fetching each section's stored bytes and tokenizing them), zero-padding the key table when it is shorter than `from_sec` so indices stay aligned with section order. A shard whose learned-key count no longer equals its section count simply contributes no learned hits for that query (`shard_search` checks `learned_keys.len() == sections.len()`), which is the failure mode of a stale key table: silence in one channel, never wrong scores in others.

## `sections()` and the consumer's lazy view

`sections()` returns `SourceRef`s for the latest version of every text document, sorted by `(doc_id, start)`, skipping sheet documents. That list is the unit the Python consumer cites and fetches: `VirtualDoc` materializes it lazily (see [Consumer and resolution](consumer.md)), and diff-widening scans the same ranges. Because refs pin versions, a `sections()` snapshot taken before a re-ingest keeps resolving to the bytes it described; the manifest rewrite on ingest never mutates files that existing refs point at.
## finish_preps: parallel indexing with a serial merge

After dedup and prep assignment, `finish_preps` indexes new documents on scoped worker threads (`par_workers(16)` capped by prep count, round-robin groups `i % workers`). Each worker, per document: copies or writes the versioned blob (`copy_stream` for paths, direct write for blobs, both returning `(len, fnv)`), sanitizes collection/owner/tags into the `DocMeta`, builds a single-document fragment shard (`Shard::default` plus `index_stream` into it with a fragment-local vocabulary), and sends `(prep_idx, meta, fragment, term_list)` over an mpsc channel. The main thread receives in arrival order: inserts the version, records the result at the prep's original index, and merges the fragment (`merge_fragment`) into the live shards while tracking affected shard ids for later persistence. A worker error is collected and returned after the channel drains; a panicking worker surfaces as `fingerprint worker panicked` style errors in the prep pass and as a failed build result here. Result order is the caller's input order regardless of completion order, because results are slotted by prep index, not push order.

Two consequences: vocabulary interning during parallel indexing is fragment-local and merged centrally (no lock contention on the global vocab in workers), and shard persistence happens for affected shards through the same `persist_shard` deferral valve the daemon uses, so a bulk ingest ends with one flush, not one save per document.

## join_on_record, as implemented

The consumer's join gate runs entirely inside the organ. `join_on_record(stems)` (Python stems) first consults a lazily built stem index (`py_stem_index`, built once: for every vocab term, its Python stem plus underscore-part stems, each mapping to term ids). For each requested stem it collects the distinct `(shard, section)` pairs its term ids touch via postings, and picks the stem with the fewest sections as the candidate set (smallest-first verification). Each candidate section is then fetched and re-stemmed in full (surface tokens plus underscore parts, Python stem form); the join holds only when one section's stem set covers **every** requested stem. Empty stem lists return `true` vacuously; a stem absent from the index returns `false` immediately. This is verification by fetching, not by posting intersection alone: postings can nominate, only the stored bytes can confirm co-occurrence in one section.

## Training the learned selector (`train_learned`)

`rebar-organ train-learned <archive> <pairs.tsv> [--epochs N] [--lr F]` reads a TSV: six fields per row, `query, pos_doc, pos_section, neg_doc, neg_section, grade` (extra fields are ignored; grade parsed as i32; blank and `#` lines skipped; short rows and bad grades are hard errors naming file and line). Sections resolve through `section_tokens(doc, section)`: doc ids slugify the same way ingest does, a `*` or empty doc id yields no tokens, a `*` or empty section matches the document's first section, and a missing section is an error naming the row. Pos/neg token lists are materialized at load, the model starts from the existing `learned.bin` when present or from `LearnedModel::new_seeded(42)` otherwise, trains for the given epochs at the given rate, saves back to `learned.bin`, then recomputes learned keys for **every** shard and persists them (plus a final flush). Empty pair files are an error (`no training pairs`): a selector trained on nothing would otherwise ship a threshold over noise.
## Sheet ingest (`Archive::ingest_sheet`)

Sheet ingest is a separate path from text ingest, with its own limits and dedup:

1. **Size cap.** Files over 256 MiB are refused (`sheet file ... exceeds ... bytes`) before any read.
2. **Dedup by latest only.** The latest doc with the slugified id dedups only when length, FNV fingerprint, **and** `kind=sheet` all match; a text doc with the same id and bytes does not satisfy a sheet dedup.
3. **Parse.** `parse_workbook_bytes(bytes, id, version, hint_name)` parses from memory (same bytes as the dedup hash), and the workbook id/version are stamped onto the parsed structure.
4. **Store originals.** The original file bytes are written as the versioned document blob (`kind=sheet`), so `fetch` over a sheet doc returns the source file, and the manifest records it like any other version.
5. **Persist structured form.** The parsed workbook saves to `sheets/<id>.v<version>.sheet`; any in-memory workbook with the same id is retired and the new one pushed. The document's shard is rebuilt (sheet docs contribute no text postings, so the rebuild mostly revalidates the shard around them).

The serial fallback in `ingest_blobs` stages blob bytes through `<archive>/.ingest_tmp/<slug>.bin` files (write, `ingest_with`, remove) when the batch must go serial, so blob ingest and path ingest share exactly one indexing code path; the temp files are removed per item and never become archive documents.

## find_tables scoring

`find_tables(query, k)` tokenizes the query into a set (empty or `k=0` returns nothing), keeps only the latest workbook per document id, and scores each sheet by token overlap against a bag built from: the sheet name, every inferred column name, named ranges whose range text contains the sheet name, and **every cell's display text**. Score is the raw count of distinct query tokens present in the bag. Hits sort by score descending, then doc id, then sheet name (a total order, like text search), truncated to `k`. There is no IDF and no position weighting: table finding is a recall device for the consumer and multisource reader, which do their own matching over the returned tables' rows.

## Delete: orphaned originals

`delete` removes all versions from the manifest and version map, rewrites the manifest, drops in-memory sheet workbooks for the id, deletes `sheets/` files prefixed `<id>.`, and rebuilds the document's shard. The original `documents/<id>.v<n>.bin` files are **not** unlinked: the code states it plainly ("Original files remain orphaned on disk but unfetchable (versions gone)"). Forget therefore means unfindable and unservable, with disk reclamation left to archive maintenance, not a cryptographic erase. Unknown ids error (`no such document: <id>`) after the slugify fallback misses too.
