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
- **Layer 2 (retrieval):** seven channels fused with reciprocal rank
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
  7. Entity-passage PPR (optional, `REBAR_PPR=1`): a deterministic
     entity graph (folded/stemmed tokens, capitalised spans, link-target
     segments, multilingual aliases) walked by personalized PageRank
     (damping 0.85, tolerance
    1e-6) with HippoRAG node specificity `1/degree` on the seeds. It is
     the only channel that can bridge two sections sharing an entity but
     no query term. Shard graphs persist in `index/ppr-<nn>.bin` and are
     merged into one cross-shard view per query; entities are keyed by
     `(owner, alias)` so tenants never share a node.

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
REBAR_PPR=1 $B ppr archive/ "Alice" --k 5          # PPR channel alone
REBAR_PPR=1 $B ppr-info archive/                   # knobs, counters, shard state
REBAR_PPR=1 $B ppr-rebuild archive/                # force sidecar rebuild
```

The `serve` daemon exposes the same surface as JSON ops: `ppr_info`,
`ppr_rebuild` and `ppr_search` (advertised in its `ping` reply), so the
Python adapter (`organ/consumer/rust_organ.py`) can call them without a
CLI round trip.

Library use: `Archive::create/open`, `ingest_with`, `ingest_sheet`,
`delete`, `search` / `search_query` / `search_routed`, `fetch`,
`verify_ref`, `find_tables`, `load_sheet`, `train_learned`, `stats()`.

### PPR channel knobs (`REBAR_PPR=1`)

| Variable | Default | Meaning |
|---|---|---|
| `REBAR_PPR` | `0` | Enable the entity-passage PPR channel. |
| `REBAR_PPR_W` | `100` | RRF weight (the lexical section channel uses 1000). |
| `REBAR_PPR_DAMPING` | `0.85` | PageRank damping, clamped to `0..0.99`. |
| `REBAR_PPR_ITERS` | `20` | Power-iteration cap (at most 100). |
| `REBAR_PPR_TOL` | `1e-6` | L1 convergence tolerance. |
| `REBAR_PPR_SEEDS` | `32` | Query entity seeds kept, most specific first. |
| `REBAR_PPR_TOP` | `50` | Sections the channel contributes before RRF. |
| `REBAR_PPR_MAX_ENTITIES` | `48` | Entity keys per section/query (at most 512). |
| `REBAR_PPR_MAX_EDGES` | `2000000` | Edge budget per shard graph. |
| `REBAR_PPR_MAX_GLOBAL_EDGES` | `8000000` | Edge budget of the merged query view. |
| `REBAR_PPR_PERSIST` | `1` | Write per-shard sidecars. |

`ppr_info` (CLI or daemon op) reports the gate, every knob, load/build/
corrupt/query counters, the graph byte size and the process RSS
(`rss_kb`) plus the last walk time (`last_query_us`), so CPU and memory are
measured numbers rather than estimates.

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
  index/ppr-<nn>.bin           # entity-passage graph per shard (versioned)
```

Ingest appends a segment and a journal record instead of rewriting a
shard: replacing a version tombstones the old rows and appends the new
one, deleting tombstones every version, and queries skip dead rows until
compaction rebuilds the shard. `compact` merges runs and rewrites base
snapshots; a shard with more than 30% dead rows or more than 8 runs is
compacted automatically. Opening an archive replays the journal over the
snapshot (a torn tail is cut at the last complete record); no corpus
streaming on the fast path.

## Verified behavior (cargo test, 156 tests)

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
- PPR channel: cross-shard two-hop bridge, owner/doc/date scope on seeds
  and output, hub down-weighting, multilingual extraction, deterministic
  byte-identical sidecars, stale/corrupt/old-version sidecar rebuild,
  empty archive, tombstoned sections, and a bounded 20k-section walk.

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
- PPR is a ranking aid, not a recall guarantee: entity extraction is
  heuristic (no NER model), the merged view is capped by
  `REBAR_PPR_MAX_GLOBAL_EDGES`, and the channel is off until
  `REBAR_PPR=1`. Load/rebuild counters are per process.
