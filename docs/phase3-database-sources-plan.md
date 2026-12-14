# Phase 3: configured sources, cross-source reasoning, and mismatch warnings

Status: plan (not implemented). Builds on Phase 2's unified source
reader (`tools/multisource.py`) and the multihop resolver
(`tools/learn_cmd.py::_multihop_answer`).

## Goal

In a constrained deployment the operator configures sources **once**:
a documents tree and a set of databases. Users then ask questions in
plain words — never naming paths or tables — and the system searches
**all** configured sources, cross-references what it finds, reasons
about disagreements, and warns the user when sources conflict,
are stale, or were unreadable. No silent guessing, ever: every hop
in the rationale cites where it was read, and every conflict is
surfaced, not averaged away.

## Current state (what exists to build on)

| Piece | Today |
|---|---|
| Memory records (facts/invoices) | Read by the resolver directly; taught facts win edges, ambiguity abstains |
| Files (CSV/JSON/MD/TXT/PDF/SQLite under `documents/`) | `multisource.scan()` → edges + sales rows + entity universe, cited by file |
| Connected databases | `tools/db_tool.py::DatabaseLayer`: per-owner manifest (`databases.json`), `connect(path)` registers SQLite files and imports CSVs to SQLite, `introspect()` roles (date/measure/dimension), read-only `ask()` for compare/total/growth/single aggregates |
| Docs archive search | `tools/docs_layer.py` ingest + consumer QA over spans (prose questions) |
| Reasoning trace arm | `_reason_*` intercepts with echo gates; battery 169/170, precision 18/18 |

Gaps this plan closes:

1. **Connected DBs are invisible to the resolver.** A database
   registered with `connect()` lives at an arbitrary path and never
   enters `_multihop_answer`'s universe; a provider relation or sales
   table inside it is unreachable from a chain query.
2. **Two aggregate engines.** `DatabaseLayer.ask()` answers totals
   per dimension; the resolver sums invoices/files itself. The same
   question can be answered two ways depending on phrasing.
3. **No conflict surface.** Cross-source disagreement today collapses
   into the generic ambiguous abstain (identity edges) or is silently
   summed (sales). The user is not told *which* sources disagreed,
   by how much, or how old each is.
4. **Rescanning per query.** `scan()` re-walks and re-parses the tree
   on every sales-shaped turn; PDFs are the expensive case.

## Target architecture

### 1. Configured source registry (setup-time, not query-time)

One manifest per owner, extending the existing `databases.json`
pattern — no new config format:

```
<data>/sources.json
{
  "documents": ["<data>/documents"],          // trees to scan
  "databases": [ { "name": "ops", "path": "/srv/data/ops.sqlite" },
                 { "name": "crm", "path": ".../crm.db" } ],
  "disabled": []
}
```

- Setup (admin turn or deploy script) calls the existing
  `DatabaseLayer.connect()` / drops files in the documents tree.
  The resolver never accepts paths from user text; anything in
  query text that looks like a path is treated as data, not access.
- Policy gate (existing `policy.allowed`) still vets every path at
  connect time; read-only SQLite URIs everywhere downstream.

### 2. One source interface

`tools/multisource.py` gains a `Source` result bundle and keeps its
current file readers. New adapters:

| Adapter | Produces | Citation |
|---|---|---|
| `memory` (facts/invoices via `_read`) | edges, sales | `facts.json`, `invoices.json` |
| `files` (existing scan) | edges, sales, names | `providers.csv`, `notes.txt`, `report.pdf`, `ops.db#sales` |
| `database` (manifest entries) | edges, sales, names | `<db>#<table> row: …` |
| `archive` (docs consumer spans) | prose edges only | `<file> p.<n>: “…”` span quote |

All adapters emit the same normalized `{"cite", "texts", "amount"}`
sales entries and `(entity, relation, value, cite)` edges the
resolver already consumes. Column roles reuse `db_tool.introspect`
(date/measure/dimension) plus the resolver's header names
(entity/provider/money) — one classification, two consumers.

### 3. Cross-referencing and mismatch policy

Edges merge across sources with provenance (each candidate carries
its cite). Resolution policy by edge kind:

- **Identity edges** (provider/parent/owner): disagreement →
  abstain (current behavior), but the abstain now carries
  `warnings: [{kind: "conflict", sources: [...], values: [...]}]`
  and the rationale lists each source's claim.
- **Sales records**: identity = (normalized title/entity, amount,
  date) when present. The same record in two sources counts **once**
  (highest-trust copy wins: invoices > database > file); the same
  identity with a *different amount* sums once and warns with both
  figures. Distinct records sum across sources as today.
- **Staleness**: each source contributes its mtime (files) or
  max-date (tables); a source older than the newest source by >90d
  that contributed to the answer adds a `stale` warning naming it.
- **Coverage**: unreadable/oversized/skipped sources are listed in
  `warnings: [{kind: "unreadable", source}]` so "0 records" never
  silently means "couldn't read the file that had them".
- Trust order for tie-breaks only (never for hiding conflicts):
  taught facts > connected database > documents files > fuzzy
  inference (labelled, as today).

### 4. Query flow

```
turn ─ hostile screen ─ multihop (sales/chain shapes, all sources)
                     └─ resolver (REBAR_RESOLVE) entity expansion
                     └─ DatabaseLayer.ask (aggregate shapes)
                     └─ docs consumer QA (prose questions)
                     └─ rules/decode fallback (as today)
```

Precedence stays: multihop owns chain/sales-of shapes; `ask()` owns
single-table aggregates it can justify (`justify()` already names
the missing column); prose falls to the archive. The resolver's
sales sum and `ask()`'s total must agree where both apply — pinned
by a cross-engine parity gate (same question, both paths, same
number or a warning explaining the difference).

### 5. Performance

- Scan cache keyed by (path, mtime, size) inside `multisource`;
  PDF text cached separately (the expensive parse). Cache lives
  per-process with mtime invalidation — no stale-after-edit risk
  beyond one turn.
- Per-source budgets: existing caps (200 files / 5 MB / 10k rows)
  plus a per-turn deadline; sources that blow it degrade to a
  `warnings: [{kind: "timeout"}]` entry, never a hung turn.

## Phases

1. **DB adapter + registry** — `multisource.scan_databases(manifest)`
   feeding edges/sales/names; resolver merges with facts/files.
   Gates: connected-SQLite provider+sales chain; CSV-connected-via-
   `connect_csv` chain (the generated `.db` under `dbimports/` is
   just another manifest entry).
2. **Warnings contract** — `warnings` field on multihop results:
   conflict, duplicate-with-different-amount, stale, unreadable,
   timeout. Gates per kind; battery + rigidity regression.
3. **Dedupe + parity** — record identity across sources; resolver
   vs `ask()` parity gate on shared questions; scan cache.

## Non-goals

- No user-supplied paths at query time, ever (setup-time only).
- No writes to connected databases (read-only URIs stay).
- No semantic/fuzzy matching beyond the current morphological
  rules; prose inference stays pattern-explicit («X's provider
  is Y»), archive spans are cited, not paraphrased into facts.
- No new model training required: this is resolver/tooling work;
  the trace arm's entity resolution (fuzzy alias step) already
  consumes the same universe.

## Risks

- **Double-counted sales** when the same sale is exported twice
  (invoices.json + CSV): mitigated by identity dedupe + visible
  per-source counts, not eliminated for identity-less rows.
- **Registry drift**: new tools' archives break naive seeders
  (seen twice this session); the registry-derived seeding in
  `multihop_test.fresh()` is the pattern to keep.
- **Latency on huge trees**: caps + cache + deadline; a slow source
  degrades to a warning, never blocks the turn.
