# The Rust boundary

Three Rust crates carry the hot paths. Python owns policy, assembly, and judgement; Rust owns the loops that run per token, per posting, and per candidate. Every crossing is explicit, versioned, and measured, and every Rust path has a Python reference it is parity-tested against.

## The crates

| Crate | Owns | Loaded as |
|---|---|---|
| `organ-rs` | Archive, ingest, sidecars, search channels, daemon (`serve`), spreadsheet ingest, `ContextPackage` | Long-lived subprocess (daemon), one-shot CLI, or `librebar_organ.so` over ctypes for the pure-text kernels |
| `decoder-rs` | Neural serving: Cactus CQ kernels, pointer-copy head, vision encoder, call grammar | Shared library over ctypes (`REBAR_DECODER_SO`) |
| `core-rs` | Routing kernels (`rb_route_core` and friends), catalogue scoring, schema binder (`rb_bind_arguments`) | Shared library over ctypes (`REBAR_FASTPATH_LIB`) |

## Archive layout on disk

```text
<archive>/
  manifest.tsv            id, version, len, FNV fingerprint, collection, owner, tags, kind (v2)
  archive.cfg             shard count and archive configuration
  documents/
    <doc_id>.v<n>.bin     immutable versioned source bytes
  index/
    shard-00.bin ...      per-shard sidecars (vocab, postings, segments, tiles, headings)
    shard-15.bin
  vocab.bin               global term interning (one owned string per distinct term)
  learned.bin             optional learned selector model (magic ORGLEARN, version 1)
  sheets/                 structured spreadsheet storage (kind=1 documents)
```

Rules that follow from the layout:

- `fetch` reads exact byte ranges from `documents/<id>.v<n>.bin`; the corpus is never assembled in memory.
- Sidecars are validated against the manifest and the shard's document-set fingerprint on open. A missing or stale sidecar is **rebuilt** by streaming only that shard's documents; there is no refuse-to-load path and no silent stale index.
- Text documents (`kind=0`) and sheet documents (`kind=1`) share the manifest. Sheet documents carry no text sections and are served by the sheet organ (`find_tables`, A1 addressing), never by the text channels.
- The learned selector is optional. With no `learned.bin`, the learned channel simply does not fire; search results are otherwise identical in shape.

## CLI surface

```text
rebar-organ init <archive> [--shards N]
rebar-organ ingest <archive> <file>... [--id ID] [--collection C] [--owner O] [--tag T]...
rebar-organ delete <archive> <doc_id>
rebar-organ search <archive> <query...> [--k N] [--json] [--shards N]
                   [--collection C] [--tag T] [--owner O] [--after DATE] [--before DATE]
rebar-organ fetch <archive> <doc_id>[@<version>] <start> <end>
rebar-organ stats <archive>
rebar-organ train-learned <archive> <pairs.tsv> [--epochs N] [--lr F]
rebar-organ sheet-info <archive> <doc_id>
rebar-organ context <archive> <intent> <query...> [--budget N] [--k N]
rebar-organ find-definition <archive> <name>
rebar-organ py-stems <archive>
rebar-organ serve <archive>
```

Example session:

```bash
rebar-organ init ~/.local/share/rebar/organ
rebar-organ ingest ~/.local/share/rebar/organ notes.md specs/report.pdf \
    --collection personal --owner emiliano --tag work
rebar-organ search ~/.local/share/rebar/organ "quarterly sales" --k 3 --json
rebar-organ stats ~/.local/share/rebar/organ
```

A `--json` search returns hits with the section text attached (truncated at 2000 characters, flagged):

```json
[{"doc_id":"report","version":1,"start":4096,"end":5120,"section":"Finance > Q3","score":0.031250,"channels":["bm25","field"],"truncated":false,"text":"..."}]
```

## The daemon protocol

`rebar-organ serve <archive>` opens the archive once and answers one JSON object per line on stdin with one JSON response per line on stdout. Startup is a ping handshake; the Python adapter (`organ/consumer/rust_organ.py`) sends `{"op":"ping"}` and requires `ok` in the first reply line before trusting the process:

```python
p = subprocess.Popen([binary, "serve", archive],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     text=True, bufsize=1)
p.stdin.write(json.dumps({"op": "ping"}) + "\n"); p.stdin.flush()
assert "ok" in p.stdout.readline()
```

One request in flight per daemon (the adapter serializes with a lock); other threads wait rather than interleaving lines. Errors return `{"error":"..."}` and the adapter treats any error, closed pipe, or malformed line as daemon death.

### Operations

| Op | Request keys | Response | Notes |
|---|---|---|---|
| `ping` | (none) | `{"ok":true}` | Startup handshake. |
| `search` | `query`, `k` (default 10), optional `scope` object, optional `max_shards` | JSON array of hits (same objects as CLI `--json`) | `scope` keys: `doc_ids`, `collections`, `tags_any`, `owners`, `after`, `before`. With `max_shards`, runs `search_scoped` with shard routing; without it, `search_query` over all shards. |
| `context` | `query` or `refs` (array of `{doc_id, version, start, end, section, score}`), optional `k`, `scope`, `budget`, `intent` | `ContextPackage` JSON (same shape as the `context` CLI) | One daemon round trip assembles exact evidence bytes with dedup, budget, per-item cap, version-conflict detection and ref re-verification. Advertised in the `ping` reply's `ops` list, so an older adapter falls back to `search` instead of sending an unknown op. |
| `ingest` | `paths` (array), optional `collection`, `owner`, `tags`, `doc_id` | `{"ok":true,"ingested":["<id>@v<n> (<len> bytes kind=<k>)", ...]}` | Sheet paths route to `ingest_sheet` per file; text paths go through parallel `ingest_many` under a deferred save with one flush at the end. |
| `ingest_blobs` | `items`: `[{doc_id, content_b64, collection?, owner?, tags?}]` | Same `ingested` line shape | How the consumer ingests bytes it already holds (uploads, generated text) without staging files. Result lines: `<id>@v<n> (<len> bytes kind=<k>)`. |
| `delete` | `doc_id` | `{"ok":true,"removed":N}` | Removes all versions of the document from the index; see capture rules in the archive code before relying on persistence semantics. |
| `sections` | (none) | `{"sections":[{doc_id, version, start, end, section}, ...]}` | Lazily materialized sources: the consumer slices bytes itself instead of fetching through the daemon (see `VirtualDoc`). |
| `join_on_record` | `stems` (array) | `{"ok":true,"join":true\|false}` | Whether the stem combination is on record together anywhere in the archive. |
| `fetch` | `doc_id`, `version` (default 1), `start`, `end` | `{"bytes_b64":"..."}` | Exact stored bytes for one byte range; base64 because the line protocol is text. |
| `stats` | (none) | `{"ok":true,"documents":N,"sections":N,"tiles":N,"key_bytes":N,"shards":N}` | Archive shape without opening results. |
| `py_stems` | (none) | `{"ok":true,"stems":[...]}` | The Python-compatible stem vocabulary of the whole archive, used to pre-populate the consumer's stem gate. |
| `find_definition` | `name` | `{"found":false}` or `{found:true, doc_id, version, start, end, section, text}` | The section that defines a name (a `def`/`class` header), used by the consumer's definition handler. |

Unknown ops return `{"error":"unknown op ..."}`. Search request example, as the consumer sends it:

```json
{"op":"search","query":"quarterly sales","k":10,"scope":{"doc_ids":["report","ledger-q3"]}}
```

Ingest-blobs request example (bytes travel base64, one line):

```json
{"op":"ingest_blobs","items":[{"doc_id":"shopping-note","content_b64":"bWlsawpjZmdn","collection":"personal","tags":["home"]}]}
```

### Fallback: daemon first, CLI second, never Python search

`RustOrgan._call` is the whole policy:

```python
def _call(self, obj):
    """Daemon request -> parsed response, or None to use CLI fallback."""
    with self._lock:
        p = self._daemon()
        if p is None:
            return None
        try:
            p.stdin.write(json.dumps(obj) + "\n"); p.stdin.flush()
            resp = json.loads(p.stdout.readline())
            if isinstance(resp, dict) and "error" in resp:
                raise RuntimeError(resp["error"])
            return resp
        except Exception:
            self._daemon_failed = True   # kill, forget, fall back
            ...
            return None
```

Once the daemon has failed, `_daemon_failed` latches: every later call goes straight to the CLI (`search --json`, `ingest`, `py-stems`, `find-definition` as one-shot subprocesses). The degradation is latency (process spawn plus archive reopen per call), never correctness: the same binary answers. There is deliberately no third tier: if the binary itself is missing, `RustOrgan.from_env()` returns `None` and the consumer abstains.

```text
consumer.ranked_spans
  -> RustOrgan.search_hits(query, k, doc_ids)
       -> _call({"op":"search", ...})
            -> daemon alive?  yes: parsed hits
            -> no/error:      CLI fallback (same binary, --json)
       -> binary missing?    ctx has no organ -> abstain
```

## FFI transports

### core-rs (routing and span kernels)

`core_py/route_rs.py` declares every signature once at load (`argtypes`/`restype` per function) and tries candidate paths in order (see the load-order reference below). `REBAR_FASTPATH=0` disables the whole layer and returns to the Python reference implementations, which is how parity is tested: same inputs, same hits, both paths.

| Export | Role |
|---|---|
| `rb_route_core` | One-call route evidence: exact scores plus slip evidence per tool (the primary path, see [Router](router.md)). |
| `rb_route_score` | Exact-stage scores only, for builds without the core entry point. |
| `rb_slip_batch` | Slip (edit-distance) checks for many token/keyword pairs at once. |
| `rb_slip_strings` | Same matching, returning matched query strings so identical slips compute once. |
| `rb_route_match`, `rb_route_match_idx` | Keyword match sets and matched indices (indexed gram-hash table; only matches materialize). |
| `rb_free_*` | Ownership release for returned buffers (`rb_free_u8`, `rb_free_f32`, `rb_free_u32`); every allocation crossing the boundary has a named free. |

Span candidate enumeration (`organ/spanselect.py`) uses the same library (`candidates()` prefers the Rust enumerator, falls back to the Python one); catalogue scoring and the schema binder (`rb_bind_arguments`, `rb_catalogue_score`) follow the same declare-once pattern in their respective loaders.

### organ-rs (pure-text kernels)

Not every organ kernel needs the archive. `organ-rs/src/ffi.rs` exports the
ones that only take text and return positions, so the Python consumer calls
them in-process through ctypes instead of paying a daemon round trip per
span: `rb_anchor_scan` (the anchor regex plus `py_token_stem`, returning
character positions), `rb_matches_near` (the `near`/`closest` selection over
match offsets), and `rb_stem_hits_many` (batched stem sequences as indices
into the caller's term list). They use the same `token` module the archive
indexes with, so there is exactly one copy of the stem rule; `rb_free_u32`
releases every returned buffer. The memory reader adds
`rb_mem_stem_sets_many`: `_idf` and `rank_evidence` rebuilt the distinct stem
set of every archive sentence on every question, and one call returns them all
(interned vocabulary plus per-sentence indices) for both. Its stem rule is
`memory_evidence._stem`, which is not the archive stem rule, so it lives in
`ffi.rs` beside its Python reference, parity-tested by
`tool_system/memory_stem_rs_test.py`. The consumer loads
`librebar_organ.so` from the build output beside `REBAR_ORGAN_RS_BIN` (or the
repo default) and falls back to the Python rule when it is absent or
`REBAR_FASTPATH=0`.

### decoder-rs (CQ, pointer-copy, vision, call grammar)

`decoder-rs` is the zero-PyTorch serving library for the 150M stack. Its modules are the Cactus CQ kernels (`cq.rs`, `cq_encoder.rs`), the pointer-copy generative head (`pcg_decoder.rs`), the vision encoder (`vision_cq.rs`) and the schema call grammar (`call_grammar.rs`); the `abi_*` modules expose them as `rb_cq_*`, `rb_pcg_*`, `rb_vision_*` and `rb_grammar_*`.

Three Python runtimes load it with ctypes: `organ/cq_core_backend.py` (the ModernBERT CQ encoder), `organ/pointer_copy_runtime.py` (the 5th head) and `organ/vision_cq_runtime.py` (vision). `model/call_grammar_rust.py` loads the grammar entry points. Each locates `decoder-rs/target/{release,debug}/librebar_decoder.so` unless `REBAR_DECODER_SO` names another path. The library carries no weights: an `RBCQ1` / `RBCQPCG1` file is loaded per model, and a missing or mismatched file fails loudly instead of falling back to a smaller model.

## Environment switches

| Variable | Effect |
|---|---|
| `REBAR_ORGAN_RS` | On by default when the `rebar-organ` binary exists; `0`/`false`/`no` opts out (ingest then refuses: there is no Python index) and `1`/`true`/`yes` forces it on. Setting `REBAR_ORGAN_RS_ARCHIVE` alone also enables it while the switch is unset. |
| `REBAR_ORGAN_RS_BIN` | Path to the `rebar-organ` binary; default is the repo build output. |
| `REBAR_ORGAN_RS_ARCHIVE` | Archive root; default `~/.local/share/rebar/organ`. Setting it enables the organ even without `REBAR_ORGAN_RS`. |
| `REBAR_FASTPATH` | `0` disables all `core-rs` kernels (routing and span candidates fall back to Python). |
| `REBAR_FASTPATH_LIB` | Explicit path to `librebar_core.so`. |
| `REBAR_ROUTE_DEBUG` | Re-raise Rust route-core load failures instead of degrading silently; a development switch. |

The generated [environment reference](../reference/env.md) is the full catalogue; this table lists only the switches that change which code runs.

## Failure behaviour, summarized

| Failure | Behaviour |
|---|---|
| Daemon dies mid-session | Adapter latches the failure, kills the corpse, and serves via one-shot CLI calls from then on. Latency degrades; answers do not. |
| Organ binary missing | `from_env()` returns `None`; the consumer abstains on document questions. Record tools are unaffected. |
| Stale sidecar (manifest or doc-set changed) | Rebuilt by streaming that shard's documents. No manual index maintenance exists. |
| Search worker thread fails | That worker's shards are lost for that query; the merge proceeds with the rest. Degraded recall, no hang. |
| `core-rs` library unloadable | Python reference scoring serves, unless `REBAR_ROUTE_DEBUG` is set, which raises. |
| Decoder dump stale or foreign | `fresh()` is false; torch serves. No approximate stepper ever runs. |

## Versioning

- Manifest format v2: `id, version, len, FNV fingerprint, collection, owner, tags, kind` per line. Fingerprints make dedup and sidecar validation cheap; version increments only when bytes change.
- Learned model: `learned.bin`, magic `ORGLEARN`, version 1, 512 buckets by 32 dims, threshold stored in-file.
- Decoder dump: RBW1 binary plus JSON sidecar keyed by checkpoint `(size, mtime_ns)`. Re-dump on every bootstrap; never hand-edit either file.
- Context packages: JSON shape fixed by `ContextPackage::to_json` (see [Context package](context-package.md) for the exact field order).

## Building

```bash
scripts/bootstrap.sh                                     # venv, arm download+hash, organ-rs + decoder-rs, weights dump, demo
cargo build --release --manifest-path core-rs/Cargo.toml     # fastpath library (not built by bootstrap)
cargo build --release --manifest-path organ-rs/Cargo.toml
cargo build --release --manifest-path decoder-rs/Cargo.toml
cargo build --release --manifest-path core-rs/Cargo.toml
cargo test    --manifest-path organ-rs/Cargo.toml        # ranking, archive, context gates
```
## Reference: transport selection at a glance

```text
ToolCtl.route(text)
  -> _rust_route_core(low, toks)            [core-rs, one FFI call]
       ok        -> _route_finish over core hits
       lib absent -> _rust_kw_matches, then python scoring
       all absent -> python scoring (reference implementation)

consumer.ranked_spans
  -> RustOrgan.search_hits(query, k, doc_ids)
       -> daemon _call({"op":"search", ...})
            ok        -> hits
            any error -> CLI fallback, same binary, --json (latched)
       -> binary missing -> ctx["rust"] is None -> abstain

decoder.decode(text)
  -> backend(): forced name > think/copygate/pointer/trace/sampling guards
                > fresh dump? rust : torch
```

## Bootstrap, step by step

`scripts/bootstrap.sh` is the reproducible path from a bare checkout and stops at the first failure: check Python 3.10+, create `.venv`, install CPU torch (training and the offline reference only), install `rebartools` from the `rebar-mcp` repo, and build `organ-rs` and `decoder-rs` with cargo when present. Re-running skips completed steps; `--force` redoes everything. Nothing installs system-wide.

Two consequences worth internalizing:

- The `core-rs` library is **not** built by bootstrap. Without it (and without `REBAR_FASTPATH_LIB` pointing at a manual build), routing and span candidates use their Python reference implementations; behaviour is identical, latency is not.
- `decoder-rs` is built but carries no weights: the exported `RBCQ1` / `RBCQPCG1` files are loaded per model at run time.

## Archive configuration file

`archive.cfg` is a one-line `shards=<n>` file written at `init` (default 16, floored at 1) and read back on open; it is the only persisted archive setting. Changing shard count after ingest is a re-init plus re-ingest operation, because shard assignment is by document id hash and every sidecar is per-shard.
## Reference: library load order (`core_py/route_rs.py`)

`_route_lib()` tries candidates in this exact order and caches the outcome (including failure) for the process:

```python
if os.environ.get("REBAR_FASTPATH", "1") == "0":
    return None
cands = [os.path.join(os.path.dirname(here), "core-rs", "target",
                      "release", "librebar_core.so"),
         os.environ.get("REBAR_FASTPATH_LIB", "").strip()]
for cand in cands:
    if not cand or not os.path.exists(cand):
        continue
    try:
        lib = ctypes.CDLL(cand)
        lib.rb_route_match.restype = ctypes.c_int
        ...  # every export's argtypes declared once, here
        return lib
    except Exception:
        continue
return None
```

Note the order: the conventional build output under the repo's `core-rs/target/release/` is tried **before** `REBAR_FASTPATH_LIB`, so an explicit env override only wins when the conventional path is absent or fails to load. Set `REBAR_FASTPATH=0` to bypass Rust entirely (the parity reference path), which is how the fastpath suites A/B the kernels.

## Daemon lifecycle

- **Start:** `serve` opens the archive (`Archive::create(root)`, which builds or validates sidecars), then reads request lines until EOF.
- **Ensure:** the Python adapter's `ensure()` runs `init` first when `manifest.tsv` is absent, so a fresh archive path self-creates on first use.
- **Handshake:** one `ping` round-trip gates trust; a reply without `ok` kills the process and latches `_daemon_failed`.
- **Failure latch:** once latched, `_daemon()` returns `None` forever in this process and every op uses the CLI fallback. The latch is per-`RustOrgan` instance, so restarting the service (or constructing a new adapter) retries the daemon path. This is deliberate: a flapping daemon would pay spawn-plus-crash per turn instead of settling into the slower-but-stable CLI path.
- **Concurrency:** one lock serializes `_call`; the archive itself is single-writer by construction (one daemon process owns it).

## Python-side contracts

| Adapter method | Returns | Fallback |
|---|---|---|
| `search_hits(query, k=10, doc_ids=None)` | List of hit dicts (`doc_id`, `version`, `start`, `end`, `section`, `score`, `channels`, `truncated`, `text`) | CLI `search --json` with `--doc` per scoped id. |
| `ranked_spans(query, k=10, doc_ids=None)` | `[(text, doc_id)]` pairs (archive slug, not a path) | Built on `search_hits`. |
| `ingest(*paths)` | List of `"<id>@v<n> (<len> bytes kind=<k>)"` lines | CLI `ingest`. |
| `ingest_blobs(items)` | Same line shape, from `[(doc_id, bytes)]` | `ensure()` plus CLI ingest of staged items. |
| `py_stems()` | `set[str]` of Python-compatible stems | CLI `py-stems`. |
| `find_definition(name)` | `{doc_id, version, section, text}` dict, or `None` when `found` is false | CLI `find-definition`. |

Errors inside a daemon reply (`{"error": ...}`) raise in `_call` and are converted to the fallback path exactly like a dead pipe: the caller never sees transport errors, only slower answers or abstentions.
## FFI signatures, as declared

`core_py/route_rs.py` declares every symbol once at load, per-function guarded: an older library missing `rb_route_core` sets that attribute to `None` and the Python side falls back per feature, never per process crash. The shapes (u32 id arrays `[_U32, _SZ]`, float score arrays, u8 out-params, size outs):

| Export | Inputs (declared) | Outputs |
|---|---|---|
| `rb_route_match` | three `(u32*, size)` id arrays | `u8**` match buffer + count |
| `rb_slip_batch` | token ids, keyword ids, counts | `u8**` slip buffer + count |
| `rb_route_score` | keyword ids with weights, punctuation hits | `f32**` scores + optional `f32**` punct weights; `rb_free_f32` releases |
| `rb_route_match_idx` | gram-hash u64 array plus id arrays | `u32**` matched indices + count |
| `rb_slip_strings` | token/keyword id arrays | `u8**` matched-query strings + count |
| `rb_route_core` | six input groups (keyword ids, slip pairs with u32/f32 weights, gram hashes, token ids) | score arrays (`f32*`, `u8*` flags), slip u32 arrays, matched-string buffers, u64 digests |
| `rb_free_u8` / `rb_free_f32` / `rb_free_u32` | pointer + count | `None` |

Return convention is `c_int` status everywhere (`1` means the call produced results the Python side may consume, following the loaders' checks); buffers cross as raw pointers with sizes, and the matching `rb_free_*` is the only correct way to release them. The decoder library follows the same conventions through the ctypes runtimes (`organ/cq_core_backend.py`, `organ/pointer_copy_runtime.py`, `organ/vision_cq_runtime.py`, `model/call_grammar_rust.py`).

## CLI fallback command shapes

When the daemon is unavailable the adapter spawns the same binary with fixed argument shapes (from `rust_organ.py`):

| Op | CLI form |
|---|---|
| search | `rebar-organ search <archive> <query> --k <k> --json [--doc <id>]...` |
| ingest | `rebar-organ ingest <archive> <path>...` (after `ensure()` runs `init` when the manifest is absent) |
| py_stems | `rebar-organ py-stems <archive>` |
| find_definition | `rebar-organ find-definition <archive> <name>` |

`ensure()` is the only writer of implicit state in the adapter: if `<archive>/manifest.tsv` does not exist it runs `init` (which writes `archive.cfg` with the shard count and creates the manifest), so pointing a fresh deployment at a new archive path needs no separate provisioning step.

## What bootstrap does not build

`scripts/bootstrap.sh` builds `organ-rs` and `decoder-rs` and dumps decoder weights; it deliberately does not build `core-rs`. To enable the Rust fastpath (route core, span candidates, catalogue/binder kernels):

```bash
cargo build --release --manifest-path core-rs/Cargo.toml
# library lands at core-rs/target/release/librebar_core.so
# REBAR_FASTPATH_LIB can point anywhere else; candidate order is in
# the load-order reference above (conventional path first)
```

Without the library, routing and span enumeration use the Python reference implementations. Behaviour is parity-tested to match; only latency differs, which is exactly the trade the tier ladder in [Inference tiers](tiers.md) prices.
