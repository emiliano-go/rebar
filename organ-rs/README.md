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
`verify_ref`, `find_tables`, `load_sheet`, `train_learned`, `stats()`,
`consolidate` / `consolidate_with(persist)`, `consolidation_cards(owner, n)`,
`salience_stats` / `salience_decay` / `salience_rebuild`.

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
  salience.json                # owner-scoped access evidence (versioned)
  consolidation.json           # owner-scoped community cards (versioned)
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

## Round-level memory (`rounds`)

A section is a retrieval unit, but a question is usually about an
exchange: what the user said and what answered it. `rounds.rs` derives a
second, additive layer on top of the same archive - nothing in the shard
format changes, and an archive without a sidecar behaves exactly as
before.

- **Rounds.** Sections of one document are grouped into rounds: a user
  turn starts one and the following turns belong to it; headings that
  only carry numbers pair turns (`turn / 2`); plain documents keep one
  round per section. Each round stores `turn_range`, `date_min/date_max`
  (heading dates folded with dates written in the text) and its byte
  span, so a hit cites the round *and* the member turns.
- **Deterministic expansion postings.** Keys and facts are extracted
  from the round text alone - content n-grams, proper-noun runs, quoted
  spans, number/date keys, and user facts (`my X is Y`, `I live in Z`)
  whose copulas/possessives cover the shipped language packs. No model,
  no oracle, no benchmark text: the same rules run for every language.
- **Query expansion.** A query resolves through the same rules: its
  keyphrases and fact keys/values look up rounds, and a time expression
  ("April 2023", "3 days ago", "last month", "yesterday") becomes a date
  window via the existing interval helpers, adding rounds whose range
  overlaps it.
- **Search.** `search_rounds` folds ordinary section hits into rounds,
  adds expansion candidates and neighbour rounds (one or more on each
  side, decaying score) under a byte budget, and reports the counters
  (`neighbors_added`, `neighbor_bytes`, `dropped_by_budget`,
  `matched_keys`, `matched_facts`, `window`). Every derived candidate is
  checked against the caller's `QueryScope` mask, so owner/collection/
  tag/doc and date isolation is the same as section search.
- **Sidecar.** `index/rounds.bin` is versioned (format + rules version),
  checksummed, and validated against the archive epoch and a doc-set
  fingerprint. A changed rule set or an old format rebuilds from the
  stored documents; a new ingest rebuilds only the documents whose
  fingerprint changed. `rounds-info` reports docs/rounds/keys/facts/
  bytes/loaded/rebuilt, `rounds-rebuild` forces a rebuild.

```bash
$B rounds-info archive/
$B rounds-search archive/ "what is my dog named" --neighbors 2 --budget 8192
$B search archive/ "dog name" --rounds        # same query, round granularity
```

All of it is gated and off by default: the ordinary `search` path uses
rounds only with `--rounds` (or `REBAR_ROUNDS=1` as its default gate),
and the round layer's derived extras follow the same flag. `REBAR_ROUNDS_EXPAND`, `REBAR_ROUNDS_TIME`,
`REBAR_ROUNDS_NEIGHBORS`, `REBAR_ROUNDS_NEIGHBOR_BUDGET`,
`REBAR_ROUNDS_MAX` and `REBAR_ROUNDS_POOL` tune it without a rebuild.
The daemon exposes the same three operations as `{"op":"rounds",
"action":"info"|"rebuild"|"search", ...}` and advertises `rounds` in its
ping capability list; the Python adapter (`organ/consumer/rust_organ.py`)
has `rounds_info()` / `rounds_search()` with the CLI as fallback.
Measured with `python3 tool_system/lme_rounds_eval.py` on all 500
LongMemEval oracle cases (one archive per case, section search and round
search paired on the same daemon, k = 10): session recall is 1.000 for
both, turn recall rises from 0.521 (sections) to 0.960 (rounds), round
precision is 1.000, 1.5 neighbour rounds (3.7 KB) are added per case and
0.17 are refused by the byte budget. At k = 3 the same run gives turn
recall 0.183 -> 0.653 with session recall 0.979 for both. The neighbour
budget is a curve (100-case sample): at 512 bytes turn recall is 0.881
with 1.39 rounds refused per case, at 4 KiB 0.920 with 0.83, at 16 KiB
0.960 with 0.17. Median query latency is 1.5 ms (3.9 ms under a loaded
machine), sidecar build 67-162 ms, daemon peak RSS 6 MB. With the layer
off (the default), `qa_bench --split heldout --repeat 2 --compare --gate`
is unchanged and passes: 85 cases, EM 0.1807 -> 0.1807, zero field flips.

## Verified behavior (cargo test)
## Verified behavior (cargo test, 182 tests)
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

## Verified behavior (cargo test, 54 tests)
## Verified behavior (cargo test, 156 tests)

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
- Engram admission/selection, sparse masked attention ≡ dense restricted,
  KV sizing (32768×8×2×128×2 B = 128 MiB).
- Round layer: grouping (user turns, numbered turn pairs, plain documents),
  turn refs stay inside the round span, expansion respects owner/collection/
  tag/doc/date scope, sidecar round-trip + incremental rebuild + version
  migration, neighbour byte budget, time windows, deterministic
  multilingual key/fact extraction.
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
- Round metadata is derived from heading structure: turn numbers come from
  the `NN Role` heading chain, and a transcript without them falls back to
  speaker runs (or turn pairs when no speaker is known). A time-window
  expansion walks every round of the index per query - fine at LongMemEval
  scale, but a large archive would want a date posting.
- The round sidecar is a derived cache: it is rebuilt (per changed document)
  when the archive epoch, the doc set or the rules version changes, so a
  read-only archive answers but cannot persist the rebuild.
- Salience is per archive and per owner: it learns from what that archive
  returned, so a one-shot question gains nothing and a shared archive must
  not be assumed to transfer user facts between owners.
- Consolidation is a sleep-time digest, not a retrieval channel: cards are
  stored and readable through the CLI/daemon, and nothing in the answer path
  consults them unless a caller does.
- Deleted documents' files stay orphaned on disk (unfetchable);
  garbage collection of orphans is future work.
- PPR is a ranking aid, not a recall guarantee: entity extraction is
  heuristic (no NER model), the merged view is capped by
  `REBAR_PPR_MAX_GLOBAL_EDGES`, and the channel is off until
  `REBAR_PPR=1`. Load/rebuild counters are per process.
