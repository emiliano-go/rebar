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
- **Owner-scoped salience:** per-section access evidence (`last_access`,
  `accesses`, bounded `strength`, kind-prior `importance`, correction
  `pinned`) in a versioned sidecar. It multiplies already-fused RRF keys by
  at most `1 + beta` (`ORG_SALIENCE=1`, `ORG_SALIENCE_BETA` clamped to
  `[0, 0.1]`), so it can break a near-tie but never introduce a section no
  channel retrieved. Updates are bounded and per-owner capped; decay is a
  sleep-time pass, never a query.
- **Sleep-time extractive consolidation:** merges duplicate sections by
  normalized text (keeping every `SourceRef`), clusters sections by shared
  entities with Jaccard-weighted label propagation, and writes dated
  community cards whose lines are verbatim excerpts tagged `[doc#start]`.
  Cards are owner-scoped, capped (`ORG_CONSOLIDATE_MAX`, default 2000 per
  owner), byte-bounded, persisted atomically, and rebuildable: a crash
  leaves the previous sidecar, and the same archive always writes the same
  bytes. No model rewrites text.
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
$B salience archive/ stats                       # sidecar health
ORG_SALIENCE=1 $B search archive/ "supplier penalty"   # salience-aware RRF tie-break
$B consolidate archive/ --json                  # sleep-time card extraction
$B consolidate archive/ --dry-run               # same work, no sidecar write
$B cards archive/ --owner alice --k 20          # owner-scoped cards
```

Library use: `Archive::create/open`, `ingest_with`, `ingest_sheet`,
`delete`, `search` / `search_query` / `search_routed`, `fetch`,
`verify_ref`, `find_tables`, `load_sheet`, `train_learned`, `stats()`,
`consolidate` / `consolidate_with(persist)`, `consolidation_cards(owner, n)`,
`salience_stats` / `salience_decay` / `salience_rebuild`.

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
  salience.json                # owner-scoped access evidence (versioned)
  consolidation.json           # owner-scoped community cards (versioned)
```

Ingest appends a segment and a journal record instead of rewriting a
shard: replacing a version tombstones the old rows and appends the new
one, deleting tombstones every version, and queries skip dead rows until
compaction rebuilds the shard. `compact` merges runs and rewrites base
snapshots; a shard with more than 30% dead rows or more than 8 runs is
compacted automatically. Opening an archive replays the journal over the
snapshot (a torn tail is cut at the last complete record); no corpus
streaming on the fast path.

## Verified behavior (cargo test, 182 tests)

- Unicode tokenization (accents NFC/NFD unified, Cyrillic, ids), CJK bigrams.
- Search → fetch round-trip exact bytes; fetch bounds; tamper verification.
- Exact number/date disambiguation; filename field channel; stemming.
- Scope filters (collection/owner/tag/date); shard routing finds needle.
- Versioning: search sees latest only; old versions stay fetchable; delete removes.
- Abstention: absent-token queries return no hits (also at 11k-tile scale).
- Persisted sidecars: reopen loads them; deleting them rebuilds identical hits.
- Sheet organ: CSV/XLSX geometry, formats, named ranges, formulas,
  group/compare/reconcile ops with completeness, persistence round-trip.
- Learned selector: abstains untrained; after training ranks synonym
  evidence (automobile→car) first; persists across reopen.
- Engram admission/selection, sparse masked attention ≡ dense restricted,
  KV sizing (32768×8×2×128×2 B = 128 MiB).
- Salience: priors rank a user fact above assistant filler and pin a
  correction; updates saturate; decay is monotone and prunes only past
  retention; owners are isolated in reads and eviction; the RRF factor is
  bounded by `1+beta` and identity for an absent record; v0 sidecars migrate
  and a future version is read-only.
- Consolidation: duplicate text merges into one memory with every source
  kept; shared-entity sections cluster and unrelated ones do not; output is
  identical under input permutation; per-owner caps and oversized
  communities split without losing provenance; every excerpt resolves to a
  `SourceRef`; a dry run writes nothing and a second pass writes identical
  bytes; corrupt/future/stale sidecars are quarantined or rebuilt.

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
- Salience is per archive and per owner: it learns from what that archive
  returned, so a one-shot question gains nothing and a shared archive must
  not be assumed to transfer user facts between owners.
- Consolidation is a sleep-time digest, not a retrieval channel: cards are
  stored and readable through the CLI/daemon, and nothing in the answer path
  consults them unless a caller does.
- Deleted documents' files stay orphaned on disk (unfetchable);
  garbage collection of orphans is future work.
