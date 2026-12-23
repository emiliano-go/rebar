# rebar-organ (Rust)

Out-of-core document archive + hybrid retrieval for the Rebar organ.
Std-only Rust, no dependencies.

## Why

The Python consumer (`organ/consumer/ingest.py`) joins the whole corpus
into one in-memory byte string (`doc = b"".join(parts)`) and keeps it
resident beside the indexes. This crate is the replacement shape:

- **Layer 1 (source of truth on disk):** every document version is an
  immutable file; a TSV manifest v2 maps `(doc_id, version)` → byte
  length, FNV-1a fingerprint, collection, owner, tags, kind (text/sheet).
  Evidence is fetched by byte range: `fetch` seeks and reads only
  `[start, end)`; `verify_ref` additionally rechecks the fingerprint
  and that the range is an indexed section.
- **Layer 2 (retrieval):** six channels fused with reciprocal rank
  fusion (`1 / (60 + rank)`), returned as sections with provenance
  (`SourceRef`) and the channels that fired:
  1. BM25 (K1=1.5, B=0.75) over unicode tokens, surface + light stems.
  2. Byte-trigram tile keys (256-dim hashed bag, L2-normalised, u8
     quantised flat keys, sparse integer dot) with an abstention gate:
     trigram-only hits must clear cosine 0.35, else the organ abstains.
  3. Exact case-sensitive channel (ids, numbers, dates-as-digits).
  4. Field channel: doc-id/filename tokens (×3) + section headers (×2).
  5. Date channel: `YYYY-MM-DD` / `YYYY/MM/DD` / `DD.MM.YYYY` normalized.
  6. Learned selector (optional): hashed two-tower token embeddings
     trained on question→evidence pairs (see below); absent until trained.

  BM25/exact/date index *segments* (tile ∩ heading-section runs),
  trigram indexes whole tiles, field/learned index sections.

- **Sharding + routing:** documents are assigned to shards by id hash
  (default 16, `--shards N` at init). Retrieval state persists as an
  append-only segment log: each ingest writes an immutable run under
  `index/shard-<nn>/`, the `manifest.journal` records it, and a periodic
  checkpoint rewrites `manifest.tsv` plus a normalized journal atomically.
  A shard snapshot (`base-<gen>.bin`) is written by compaction, not by
  every ingest; older `index/shard-<nn>.bin` snapshots (format v8/v9) still
  load. `search_routed(q, k, max_shards)` scores shards by trigram
  centroid + term presence and searches only the best shards.
- **Structured sheet organ:** CSV/TSV and XLSX (zip + DEFLATE + XML-lite
  parser, shared strings, styles/number formats, formulas, named
  ranges) ingest as kind=sheet documents with geometry preserved.
  `find_tables` locates tables; deterministic whole-table ops
  (filter/group/sum/compare/missing/reconcile, formula evaluation)
  report `complete_population` with rows considered; aggregates never
  silently sample.
- **Typed context package:** `context::ContextPackage` carries task,
  evidence (exact excerpts + SourceRefs, budget-bounded, deduped),
  computed values kept separate, and verification flags (versions
  valid, arithmetic reconciled, conflicts, abstention). Unverified
  computed values are labelled, not promoted to facts.
- **Engram + sparse-attention logic:** Rust analogs of
  `EngramStepper` (fixed-slot 8-gram PersistentIndex, admission
  all/first/needle, topk + recency tail) and masked block selection
  (recent + anchors always in, top-k by score; `kv_bytes` sizing).
  These are CPU reference logic, not SM100 kernels; 32K-window model
  training remains a separate experiment (master's window above the
  trained 128 is extrapolated).

## Usage

```bash
cargo build --release
B=target/release/rebar-organ
$B init archive/ --shards 16
$B ingest archive/ notes.md contract.txt --collection finance --tag q1
$B ingest archive/ sales.xlsx quarterly.csv        # sheet organ (auto-detected)
$B stats archive/
$B search archive/ "supplier late delivery penalty" --k 5
$B search archive/ "collection:finance supplier penalty" --k 5
$B search archive/ "請求書の合計" --json
$B search archive/ "timetable" --shards 2           # routed search
$B fetch archive/ contract@1 103 161               # exact stored bytes
$B delete archive/contract
$B compact archive/                                # merge runs + rewrite base snapshots
$B train-learned archive/ pairs.tsv --epochs 80     # query<TAB>pos_doc<TAB>pos_section<TAB>neg_doc<TAB>neg_section<TAB>grade
$B sheet-info archive/ quarterly-sales
$B context archive/ compare_supplier "supplier penalty" --budget 8192
```

Library use: `Archive::create/open`, `ingest_with`, `ingest_sheet`,
`delete`, `search` / `search_query` / `search_routed`, `fetch`,
`verify_ref`, `find_tables`, `load_sheet`, `train_learned`, `stats()`.

Archive layout:

```
archive/
  manifest.tsv                 # 1<TAB>id<TAB>version<TAB>len<TAB>fp<TAB>collection<TAB>owner<TAB>tags<TAB>kind
  manifest.journal             # append-only DOC/DEL/TOMB/SEG/BASE records (checksummed)
  archive.cfg                  # shards=N, epoch=<archive identity>
  documents/<id>.v<n>.bin      # immutable source bytes per version
  index/shard-<nn>/seg-*.run   # immutable fragment runs (one per ingest batch)
  index/shard-<nn>/base-*.bin  # compacted shard snapshot (format v10; v8/v9 still read)
  index/shard-<nn>.bin         # legacy snapshot, still read, removed after a base lands
  vocab.bin / vocab.log        # vocabulary snapshot + append-only new terms
  sheets/<id>.v<n>.sheet       # parsed workbooks for sheet documents
  learned.bin                  # learned selector weights (when trained)
```

Ingest appends a segment and a journal record instead of rewriting a
shard: replacing a version tombstones the old rows and appends the new
one, deleting tombstones every version, and queries skip dead rows until
compaction rebuilds the shard. `compact` merges runs and rewrites base
snapshots; a shard with more than 30% dead rows or more than 8 runs is
compacted automatically. Opening an archive replays the journal over the
snapshot (a torn tail is cut at the last complete record); no corpus
streaming on the fast path.

## Structured event memory

Besides lexical retrieval, the archive carries an event/timeline organ
(`events.rs`). Every turn section is read once into typed events - speaker,
said date, event date, subject, attribute, value, unit, number, polarity,
entities and the exact provenance span - and indexed by document and stem
under the document's owner/collection/tags. It answers the questions a
window search cannot: the latest value of an attribute, its history, the
sum/count/difference of the amounts, the interval between two dated events,
and whether a candidate answer is outdated.

```
rebar-organ events <archive> <op> <query...> [--k N] [--as-of DATE]
  ops: search | profile | aggregate | timeline | claims | conflicts | check
```

`profile` groups by attribute and reports the chronological values, the
validity intervals and whether two values are contested at one instant;
`conflicts` returns only the contested groups. Validity is the same
bi-temporal `TemporalLedger` the memory organs use (`memory_organs.rs`): a
newer value closes the older edge at its own start instead of deleting it,
so `--as-of` reads what was believed on a day. `check` takes `--answer` and
returns a verdict with an optional better value and its provenance refs.

The index persists as `index/events.bin`: magic `RBEVENT1`, a schema
version, the archive identity (doc ids/versions/lengths/fingerprints/
collections/owners/tags) and the events. A sidecar from another version or
another document set is refused whole and rebuilt from the archive; the
write is temp-file + rename. Budgets bound a document (`MAX_EVENTS_PER_DOC`),
the archive (`MAX_EVENTS`), the terms per event and the entities per event,
and sections are read in batches so a build never assembles the corpus in
memory. A read always names a scope: `doc_ids`, `collections`, `tags_any`,
`owners`, `after`/`before`; a tenant is an archive root and a `space` is a
collection. Nothing in the extractor knows a benchmark, a question id or an
answer text.

## Set-level tool selection

`toolset.rs` scores a *set* of tools jointly instead of ranking tools one by
one.  A tool co-invocation hypergraph is built from observed trajectories
(a call to `{a,b,c}` is one hyperedge; every pair and triple inside it is
counted), and a candidate set is scored as

```
score(q,S) = sum unary(q,t) + pair_w[k]*mean pair + triple_w[k]*mean triple
           + hyper_w[k]*<q,set_repr(S)> + card_bias[k] + supp_w*ln(1+support(S))
```

`k = |S|`; every interaction weight is cardinality-specific.  Tools enter
through a fixed hashed token space (name, description, parameters, enums), so
a tool never seen in training is still scored from its own schema text
(zero-shot transfer); training only re-weights interactions and cardinalities.

Training is in-crate (pairwise margin + unary BCE over menu-sampled
negatives), and the model persists as `RBSET1` (embeddings, sparse pair/
triple support, scalar weights).  The C ABI in `ffi_toolset.rs`
(`rb_toolset_new`/`intern_tool`/`add_hyperedge`/`add_example`/`train`/
`rank`/`select`/`score_set`/`save`/`load`/`free`) is consumed by
`organ/toolset_select.py`, whose pure-Python fallback reads the same saved
model and is parity-tested against the Rust kernel.

## Fact-object memory store

`factstore.rs` keeps memory as first-class fact objects instead of prose:
a canonical tuple `(entity, relation, value, date, source, precedence)` plus
the verbatim sentence it came from. Identity is a 64-bit FNV-1a hash of the
canonical tuple, so a lookup, a duplicate check and an `(entity, relation)`
slot read are one hash probe each.

- **Dedup**: the same identity from another source merges provenance into
  the existing object (one row, many sources).
- **Supersession**: a different value in one slot closes the older object
  (`valid_to`, `superseded_by`) when the newer has more authority -
  precedence first, then date, then insertion order. A fact inserted late
  but dated earlier stays history and never becomes "current".
- **Recency**: equal authority breaks by date and then sequence, so
  "latest value" is defined without deleting anything.
- **Query time**: BM25 over the fact text plus entity-token and
  relation-token channels; history is hidden unless asked for. The store
  never selects at write time, it ranks when the question arrives, and it
  returns the verbatim text as evidence.
- **Serialization**: `portable` is UTF-8 JSON (any text channel), `packed`
  is a varint length-prefixed binary (measured 305 vs 1033 bytes on a
  5-object store). Both round-trip objects, history links, provenance and
  precedence.
- **FFI**: `rb_factstore_*` in `ffi.rs`, consumed by
  `organ/consumer/fact_store.py`; the memory path falls back unchanged
  when the library is absent.

## Verified behavior (cargo test, 197 tests)

- Unicode tokenization (accents NFC/NFD unified, Cyrillic, ids), CJK bigrams.
- Search → fetch round-trip exact bytes; fetch bounds; tamper verification.
- Exact number/date disambiguation; filename field channel; stemming.
- Scope filters (collection/owner/tag/date); shard routing finds needle.
- Versioning: search sees latest only; old versions stay fetchable; delete removes.
- Abstention: absent-token queries return no hits (also at 11k-tile scale).
- Persisted sidecars: reopen loads them; deleting them rebuilds identical hits.
- Event organ: attributes/preferences/money extracted with dates, latest
  value wins a profile, owner scope isolates documents, the persisted index
  survives reopen and rebuilds when the document set or schema version
  changes, supersession closes an interval, two values at one instant are
  contested, `check` prefers the newer value and recomputes an aggregate.
- Sheet organ: CSV/XLSX geometry, formats, named ranges, formulas,
  group/compare/reconcile ops with completeness, persistence round-trip.
- Learned selector: abstains untrained; after training ranks synonym
  evidence (automobile→car) first; persists across reopen.
- Fact store: canonical tuple identity, dedup merges provenance, newer value
  supersedes and the old one stays history, late older fact is history,
  precedence beats recency, hash lookup is exact, BM25/entity/relation
  retrieval, history visibility, both serialization modes round-trip
  (Unicode included), and a foreign payload is refused.
- Engram admission/selection, sparse masked attention ≡ dense restricted,
  KV sizing (32768×8×2×128×2 B = 128 MiB).

## Chart geometry organ

`chartgeom.rs` reads a chart image instead of only its OCR text. The Python
visual organ passes a decoded RGB buffer plus Tesseract word boxes through
`rb_chart_analyze` (JSON out, freed with `rb_free_u8`); the Rust side does the
per-pixel work:

- preprocess: content crop (OCR boxes included), box downscale, skew estimate
  from thin horizontal structure, bilinear deskew;
- axis and tick detection from long runs, then the plot frame;
- colour clustering over quantized RGB, connected components, and OCR-box
  filtering so text is never mistaken for a mark;
- bar / line / pie recovery, y and x calibration from tick labels or, when the
  axis is unreadable, from data labels (with plausibility gates);
- category/legend/series pairing (swatch colour, end-of-line labels, literal
  colour words) and numeric reasoning (max/min/difference/ratio/median/
  sum/average/count/value-of-named).

The organ is behind `REBAR_CHART_GEOM=1` and the old OCR pairing in
`organ/visual_chart.py` stays the fallback when the library, the flag or a
grounded answer is missing.

## Limits

- Fingerprint is FNV-1a (damage detection), not a cryptographic hash;
  identity is `(doc_id, version)`.
- Sections are `#`-heading delimited; tokens crossing a 1024-byte tile
  boundary are lost (same floor as the Python tile index). Sheet
  documents are served by the sheet organ (`find_tables`/`load_sheet`),
  not the text channels.
- XLSX parser is XML-lite: rich-text shared strings, array formulas,
  and chart parts are not fully supported. Sheet files are capped at
  256 MiB (parsed in memory).
- Learned selector false positives are possible on tiny corpora; it is
  one RRF channel; exact-byte fetch/verify remains the authority.
- Deleted documents' files stay orphaned on disk (unfetchable);
  garbage collection of orphans is future work.
