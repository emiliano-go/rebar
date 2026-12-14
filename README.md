<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/rebar-logo-dark.svg">
    <img src="docs/rebar-logo.svg" alt="Rebar" width="380" height="152">
  </picture>
</p>

<p align="center">
  <b>Personal AI on a machine you own.</b>
</p>

# REBAR

Rebar answers questions about what you actually have on file: what you spent,
who you met, what you were told, which pages you kept. It runs on your own
computer, against your own files, with no account to sign into and no service
holding a copy.

The answers are computed rather than guessed. A deterministic rules layer routes
each request by grammar and vocabulary, validates it against sixteen typed record
tools, and writes a value only when that value appears in your own words. A
3,079,954-parameter byte-level network repairs only the requests the rules cannot
parse, and never answers in their place. The retrieval organ and the decoder both
have Rust implementations (below); the weights are 11.8 MB, CPU only, MIT.

When it cannot answer, it names the step that stopped it instead of producing
something plausible. That is what owning the layer rather than renting it buys
you: you can read what it did.

## Architecture

Rebar has more than one kind of context, and the layers are deliberately
separate systems:

```
 request ──► rules router ──► organ retrieval ──► evidence package ──► answer
                │                    │                    │
                │ (unparsed)         │ Layer 2            │ Layer 4 (bounded
                ▼                    ▼                    ▼  working set)
          byte decoder ──repair──► typed tools ──► record store (Layer 1)
                                     (16 tools)       JSON files on disk
```

| Layer | Holds | Implemented in |
|---|---|---|
| **1. Persistent source of truth** | Original documents (immutable, versioned), records, tables, provenance | Record store (JSON files); Rust organ archive (`documents/<id>.v<n>.bin` + manifest) |
| **2. Organ retrieval** | Indexes over Layer 1: locate the relevant passage, cell or table without loading everything | `organ-rs`: BM25 + exact + field + date + byte-trigram + learned channels, RRF fusion, exact-span fetch |
| **3. Compressed memory** | Recurrent summaries carried across tiles; guides retrieval, never replaces evidence | Model slow path (torch) / Rust decoder slow state; engram-style selection logic in `organ-rs/src/engram.rs` |
| **4. Active context** | The bounded working set for one operation: request, evidence, computed values, verification flags | `organ-rs/src/context.rs` typed `ContextPackage`; the Python consumer's span assembly |

The organ and the model's active context are separate systems on purpose.
Increasing the model's window does not load the archive into it, and the archive
can grow to hundreds of megabytes while the working set stays small. The model
window itself is still its trained 128 bytes: configuration allows larger
windows (`REBAR_WINDOW`, `RB_WINDOW`), explicitly labelled *extrapolated*, and
nothing below claims 32K as a trained property.

A turn, end to end:

1. **Rules first.** The deterministic router tries tools by grammar/vocabulary.
   Most requests end here.
2. **Retrieval.** Document questions go through organ retrieval (`ranked_spans`:
   Python BM25+trigram indexes, or the Rust organ when wired — see below).
   Hits are sections with provenance (`doc_id@version [start:end] section`).
3. **Repair.** Only if the rules abstain, the byte decoder proposes a repaired
   request under a constrained grammar (see *The decoder, in Rust*). The proposal
   re-runs the whole pipeline: secret scan, validators, confirm gates, journaling.
4. **Tools.** Sixteen typed record tools (`rebar-mcp` repo) compute the answer
   from records. Values are copied from the user's own words; the model never
   invents a field value.
5. **Answer.** A record with a status and, when a value was copied, its source.
   Refusals name the gate that stopped them.

## The organ, in Rust (`organ-rs/`)

`organ-rs` is a std-only Rust crate implementing Layer 1+2 of the organ:
an out-of-core archive plus hybrid retrieval. It replaces the Python consumer's
in-memory monolith (`doc = b"".join(parts)` in `organ/consumer/ingest.py`,
kept as the fallback path) with:

- **Archive store.** Immutable versioned document files plus a TSV manifest
  (`id, version, len, fingerprint, collection, owner, tags, kind`). Evidence is
  fetched by byte range; `verify_ref` rechecks fingerprint and bounds.
  Documents are sharded by id hash (default 16 shards); each shard's index
  persists in `index/shard-<nn>.bin`, validated against a doc-set fingerprint,
  and rebuilds by streaming only that shard if missing or stale.
- **Retrieval channels** (RRF-fused, `1/(60+rank)`): BM25 over unicode tokens
  (surface + light stems + underscore sub-tokens), exact case channel,
  field channel (doc-id ×3, headers ×2), ISO-date channel, 256-dim byte-trigram
  tile keys (u8-quantised, AVX2 dot, abstention floor), and an optional
  **learned selector** (hashed two-tower embeddings trained on validated
  question→evidence pairs; retrieval-only, fetched bytes stay authoritative).
  A shard router (centroid + term presence) can search a subset of shards.
- **Structured spreadsheet organ.** CSV/TSV and XLSX (own ZIP/DEFLATE/XML
  parser: geometry, formulas, number formats, named ranges) ingest as typed
  workbooks; deterministic whole-table ops (filter/group/sum/compare/reconcile)
  report `complete_population` with rows considered — aggregates never sample.
- **Context builder.** `ContextPackage` (task / evidence / computed /
  verification) with budget-bounded exact excerpts; unverified computed
  values are labelled, never promoted to facts.
- **Engram + sparse-attention logic**: Rust analogs of `EngramStepper`
  selection and masked block selection (recent + anchors + top-k), as CPU
  reference logic — not SM100 kernels; 32K training remains separate work.

```bash
cargo build --release --manifest-path organ-rs/Cargo.toml
B=organ-rs/target/release/rebar-organ
$B init archive/ --shards 16
$B ingest archive/ notes.md contract.txt --collection finance --tag q1
$B ingest archive/ sales.xlsx                 # sheet organ (auto-detected)
$B search archive/ "supplier late delivery penalty" --k 5
$B search archive/ "collection:finance supplier penalty" --json
$B serve archive/                             # daemon: JSON-lines, archive held open
```

Wiring into Python serving is opt-in and falls back to the Python indexes on
any Rust failure:

```bash
REBAR_ORGAN_RS=1 .venv/bin/python scripts/demo.py "add mlik to my shopping list"
# binary: REBAR_ORGAN_RS_BIN or organ-rs/target/release/rebar-organ
# archive: REBAR_ORGAN_RS_ARCHIVE or ~/.local/share/rebar/organ
```

With it on, `ingest_files` mirrors plain-text inputs into the Rust archive
(fingerprint-deduped), `ranked_spans` serves from Rust, `ctx["_stemvocab"]` is
pre-populated from the Rust `py_stems` op, and `_answer_doc` definition lookups
go through the Rust `find_definition` op — instead of per-query subprocesses
or rescanning the in-memory corpus. Full contracts and limits:
[`organ-rs/README.md`](organ-rs/README.md).

## The decoder, in Rust (`decoder-rs/`)

The 3.08M-parameter byte network (d=128, 8 layers, vocab 260 =
bytes 0–255 + EOT/BOS/EOS/PAD, window 128 trained) has a Rust port served
through ctypes (`organ/decoder_rs.py`): the cdylib owns the KV window
(ring-buffer carry), tile bank and delta-rule memories; Python keeps the
grammar, cache and repair loop. Backend selection
(`REBAR_DECODER_BACKEND=rust|torch`, auto when unset) picks Rust only when a
weight dump is fresh for the checkpoint (sidecar size+mtime match — a
retrained checkpoint silently falls back to torch rather than answering from
stale arithmetic). Dumping needs torch once:

```bash
.venv/bin/python tool_system/dump_decoder_weights.py models/rebar-intent-v3d.pt
cargo build --release --manifest-path decoder-rs/Cargo.toml
REBAR_DECODER_BACKEND=rust REBAR_INTENT_CKPT=models/rebar-intent-v3d.pt \
  .venv/bin/python scripts/demo.py "add mlik to my shopping list"
# library path override: REBAR_DECODER_RS_LIB (default decoder-rs/target/release/librebar_decoder.so)
```

Correctness gate: prefill logits vs torch within `5e-2` with identical
argmax at every position, and battery proposals identical
(`tool_system/decoder_rs_test.py`). Bench tools: `decoder-rs` `bench`
(prefill/decode at a chosen `RB_WINDOW`) and `logits`
(stream u16 tokens, emit logits); `specbench` records why speculative
decoding is not used — prompt-lookup drafting measured 0.72–0.92× local
and ~breakeven on solsticio (acceptance ~52%/token cannot amortize
per-chunk GEMM packing), though the `step_all` + snapshot/rollback
verification substrate is in place if a learned draft ever exists.

## Measured performance

Two machines, same corpora and harnesses (synthetic word-salad corpus with a
planted needle section; decoder bench on `rebar8_intent` weights). Absolute
numbers move with machine load — ratios are the signal. Both implementations
are CPU-only: **VRAM use is 0** on both (no GPU libraries linked).

**Organ search (median, k=10) and ingest:**

| Corpus | Machine | Rust ingest | Python build | Rust search | Python search | Rust RSS (ingest) |
|---|---|---|---|---|---|---|
| 1.1 MB | Ryzen 5800X (local) | 0.03 s | 0.10 s | 63 µs | 3,371 µs | 12 MB |
| 11 MB | Ryzen 5800X | 0.16 s | 0.99 s | 307 µs | 38,952 µs | 20 MB |
| 114 MB | Ryzen 5800X | 1.35 s | 12.5 s | 2,555 µs | 410,552 µs | 105 MB |
| 1.1 MB | solsticio i5-4210U | 0.08 s | 0.19 s | 202 µs | 5,367 µs | 12 MB |
| 11 MB | solsticio | 0.70 s | 1.95 s | 1,058 µs | 56,318 µs | 15 MB |
| 114 MB | solsticio | 6.94 s | 26.3 s | 5,097 µs | 766,982 µs | 98 MB |

Search speedup vs the Python reference: ~53×/127×/161× locally,
~27×/53×/150× on solsticio. Persisted-index open @114 MB: 98 ms (local) /
168 ms (solsticio) vs 4.7–9.8 s rebuild. Index size @114 MB: 67 MB on disk.
A 29-byte repair decode is ~17 ms of generation locally at the measured
rate above (the torch path measured ~190 ms for the same command).

**Decoder (byte-tokens/sec; the model's tokens are bytes):**

| Window | Local Ryzen decode | Solsticio decode | Resident (solsticio) |
|---|---|---|---|
| 128 (trained) | ~1,300–1,800 tok/s | 367–493 tok/s | 28 MB |
| 1024 (extrapolated) | ~500–920 tok/s | ~260 tok/s | 35 MB |

Correctness gates on this tree: frozen battery 159/170 recall, 18/18
precision (arm `v3d`); every suite in `run_suites.py` green in CI
(`model/ingest_test.py` has 3 pre-existing e2e failures on master,
identical with and without these changes).

## What stays on your machine

Every answer about your records is computed locally, by the engine and the
11.8 MB model. The only requests that leave this machine are the ones you ask
for: fetching a page you named, and a research run over the sources it finds.
The load tests and the command line talk to this same computer.

The weights are one file on the [release
page](https://github.com/emiliano-go/rebar/releases/tag/v0.1.0):
`rebar-intent-v3d.pt`, 11.8 MB, MIT. `bash scripts/bootstrap.sh` installs it
and runs a demo.

## Docs

The documentation set lives in [docs/index.md](docs/index.md): front page,
prose pages with one idea each, and a reference rendered from the code so it
cannot quietly drift (`tool_system/gen_docs.py`; `gen_docs_test.py` fails
when a page and the code disagree).

- [docs/index.md](docs/index.md) — front page · [docs/QUICKSTART.md](docs/QUICKSTART.md) — install, first answer, suites
- [docs/MODEL.md](docs/MODEL.md) — the network and what it refuses to do · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — pipeline end to end
- [docs/reference/tools.md](docs/reference/tools.md) · [fields.md](docs/reference/fields.md) · [reasons.md](docs/reference/reasons.md) · [cli.md](docs/reference/cli.md) · [settings.md](docs/reference/settings.md) · [env.md](docs/reference/env.md) · [api.md](docs/reference/api.md) · [suites.md](docs/reference/suites.md)
- [docs/limits.md](docs/limits.md) · [docs/glossary.md](docs/glossary.md) · [docs/operations/index.md](docs/operations/index.md) — runbook
- [organ-rs/README.md](organ-rs/README.md) — Rust organ contracts and limits

## Design constraints

- **No accelerator, no per-token cost.** Inference runs on a laptop CPU, so the
  tenth question of the day costs what the first one did.
- **Records are files.** The store is JSON in a directory, readable with `ls`
  and editable with an editor. Nothing leaves the machine unless a configured
  tool reaches out.
- **A tool is a declaration.** Shops, medications and expense categories are
  entries in `tools_registry.json`; routing follows without retraining.
- **Learning is stored as records.** A fact carries the wording it came from and
  who stated it. Credential-shaped text is refused before storage.
- **Answers are records, not prose.** Every reply carries a status and, when a
  value was copied, where it came from.
- **Context is a store, not a window.** `how much did I spend on coffee this
  year` is a lookup over every logged expense, not a context limit.
- **The loop is outside the model.** The network answers one step; the calling
  agent retries a refusal and keeps state in the store.

## Memory

Memory is written outside the weights, so a correction is an edit rather than a
fine tune:

| Mechanism | Holds | Source |
|---|---|---|
| Record store | Facts, items, expenses, schedules | Stated by the user, with provenance |
| `label_verdicts.json` | Whether a modifier names a separate line (`olive oil` beside `oil`) | One confirm or decline, reused afterwards |
| `phrasing.json` | Words a repair dropped where that repair was accepted | Repairs, without asking |
| `orgs/<org>/phrasing.json` | Value-free words an organisation agreed were phrasing | `rebar consolidate`, reviewed one word at a time |
| `routines.json` | Where a word gets filed, so a word the registry does not know still reaches its tool | Derived from records; the organisation half is written by `rebar consolidate` |
| Journal | Each decoder encounter and the verdict it earned | `REBAR_CAPTURE=journal.jsonl`, off by default |

Record-derived classes are computed at read time: a word the user's own records
use to name a kind counts as a material, so vocabulary comes from the data
rather than from a shipped list. A routine answers *which tool*, never *what a
field says*, and routing consults a routine only after every keyword, noun and
slip has failed. Precedence is records, then the person, then the organisation,
then the sets in code (`REBAR_ORG` / `org` in `state.json` names an organisation;
details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

Two related systems were prototyped and rejected, recorded here rather than
shipped: Sthiti-style fact neurons (52–66% recall vs 100% for a citable record;
its negative-score threshold survives in routing) and the Songe loop (journal →
`distill rows` → `rebar check` on held-out moments → promote only on a win;
wired and tested against a synthetic journal, training waits for a journal
with rows and a GPU).

## Quick start

```bash
git clone https://github.com/emiliano-go/rebar
cd rebar
bash scripts/bootstrap.sh
```

The script creates a virtual environment, installs a CPU build of torch,
fetches the tools from GitHub and the arm from the release page, checks its
sha256, and runs a demo that repairs a misspelt request into a command. Most
of the runtime is the 200 MB torch download; rerunning skips finished steps.
Torch is only needed for the Python decoder path and for dumping Rust
weights (once, above) — rules-only and Rust-decoder runs don't need it after
setup. Step by step in [docs/QUICKSTART.md](docs/QUICKSTART.md).

## How to use this

| Way in | Call |
|---|---|
| Python | `ToolCtl(user="default").handle("add milk to my shopping list")` |
| Command line | `.venv/bin/python scripts/demo.py "add mlik to my shopping list"` |
| HTTP | `POST /v1/chat/completions` on port 8791, OpenAI compatible |

Over HTTP, with `REBAR_API_KEY` set at launch:

```bash
REBAR_DECODER=1 REBAR_INTENT_CKPT=models/rebar-intent-v3d.pt \
  .venv/bin/python tool_system/rebar_api.py &

curl -s http://127.0.0.1:8791/v1/chat/completions \
  -H "Authorization: Bearer $REBAR_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"rebar","messages":[{"role":"user","content":"add milk to my shopping list"}]}'
```

The pipeline's own JSON is in `message.content`, the decision trace in
`reasoning_content`, and `"stream": true` emits the trace as it happens.
`GET /v1/models` lists the model, `GET /v1/rebar/records` returns the store;
an unset `REBAR_API_KEY` accepts any local request.

- **Your data is a directory.** Records live in `~/.rebar/data/users/<user>/`,
  one JSON file per tool. `REBAR_DATA_ROOT` moves the tree, `REBAR_CHAT_USER`
  selects the served user, `settings.json` holds switches such as `auto_web`.
- **Teaching it about you is one sentence.** `remember my sister's birthday is
  14 march` stores a fact with its source. Credential-shaped text is refused.
- **A new tool is a declaration.** Add an entry to `rebartools/tools_registry.json`
  in `rebar-mcp`: keywords, actions, fields, nouns, validators. Nothing retrained.
- **Nothing is silent.** Every reply carries a status, and when a value was
  copied, where from. Contract: [`tool_system/TOOL_API.md`](tool_system/TOOL_API.md).

Example turn (`ToolCtl.handle`, one call per line):

```text
> add olive oil to my shopping list
  {"status": "done", "tool": "shopping", "action": "create",
   "record": {"id": "s1", "item": "olive oil"}}

> add olive bread to my shopping list
  {"status": "pending_confirm", "tool": "shopping", "action": "create",
   "note": "'olive' already names a kind on your list - is 'olive bread' its
            own line? say confirm to add it as its own entry"}

> confirm
  {"status": "done", "tool": "shopping", "action": "create",
   "record": {"id": "s2", "item": "olive bread"}}

> what is on my shopping list
  {"status": "done", "tool": "shopping", "action": "query",
   "records": [{"id": "s1", "item": "olive oil"},
               {"id": "s2", "item": "olive bread"}]}
```

## How the network is built

| | |
|---|---|
| Parameters | 3,079,954 measured from the released file, plus optional index columns when enabled |
| Vocabulary | 260: bytes 0–255, EOT 256, BOS 257, EOS 258, PAD 259 (tokens *are* bytes) |
| Width, depth | d = 128, 8 layers, 4 heads × 32 |
| Feed forward | 512-wide gated SiLU, no bias; pooled MoE (4 experts, top-2) with trained gate values stored beside the weights |
| Attention | window of 128 bytes, keys carried across 64-byte bands/tiles (ring buffer in Rust) |
| Training | cross entropy over packed EOT-delimited byte streams, sequence 1024 |

Inference contains no sampling: decode is argmax under the constrained
grammar, so the same request produces the same command. Three design choices
follow from the repair-only role: **bytes, not tokens** (encoding cannot fail;
no vocabulary can be missing a word), **no feed-forward bias** (activations stay
a function of input direction, keeping copy behaviour honest), and **trained
gate values** (an arm can be rebalanced without retraining the trunk).

The repair loop, in order:

| Gate | Enforces |
|---|---|
| Abstain | The rules answer everything they can; the network never replaces them |
| Constrain | Decode runs under a finite state machine with strict UTF-8 continuation tracking, so malformed output is unrepresentable |
| Echo | Proposed values copy the user's words: numbers exact, words within edit distance 1 below six characters and 2 at or above |
| Replay | The proposal re-runs the pipeline: secret scan, validators, confirm gates, access rules, journaling |

Field filling is selection, not generation: a copy-only span tagger marks value
spans in the request and fields are filled from those spans, nearest anchor
first. Full design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Limits

- Not a general assistant. It repairs refusals for a fixed family of personal
  tools; action accuracy on external tool benchmarks is near a quarter of cases.
- Facts are single-topic. Multi-hop questions are outside the design.
- Multi-user isolation exists and is tested, but this is not a tenancy system.
- The trained window is 128 bytes; larger configured windows are extrapolation.
- The Rust organ's Python wiring covers plain-text inputs (decoded formats
  keep the Python retrieval path); sheet documents are served by the sheet
  organ, not the text channels. Fingerprints are FNV-1a (damage detection),
  not cryptographic hashes.
- This repository alone is not a working agent: the tools are in `rebar-mcp`.

## Repositories

| Repo | Contents |
|---|---|
| [rebar](https://github.com/emiliano-go/rebar) | This one: the network, the decoder, the grammars, the batteries |
| [rebar-mcp](https://github.com/emiliano-go/rebar-mcp) | The sixteen record tools, standard library only, no weights |
| [dsh-rebar](https://github.com/emiliano-go/dsh-rebar) | Harness fork with the chips, records drawer and trace view |

## Layout

| Path | Contents |
|---|---|
| `organ-rs/` | Rust organ: out-of-core archive, hybrid retrieval, spreadsheet organ, context builder, daemon/CLI ([README](organ-rs/README.md)) |
| `decoder-rs/` | Rust decoder port: model, weight reader, `bench`/`logits`/`specbench` bins, cdylib for Python |
| `core-rs/` | Rust FFI helpers for Python (`bind/`) |
| `organ/` | Serving layer: decoder backends (`decoder.py`, `decoder_rs.py` ctypes), KV steppers (`kvcache.py` incl. EngramStepper), consumer (`consumer_*.py`, `ingest.py`, `rust_organ.py` adapter) |
| `model/v2.py`–`model/v7.py` | The network lineage, each generation extending the last |
| `model/lexical_index.py`, `model/tile_index.py`, `model/index2.py` | Python lexical/trigram indexes and the optional anchor store |
| `model/rebarloop.py`, `model/rebar_system.py` | Generation loop and the assembled engine |
| `model/loader.py` | Loads an arm without knowing its shape; `python3 model/loader.py <file>` prints what it is |
| `training/` | `train_intent.py`, `train_slot.py`, `intent_data.py` |
| `tool_system/grammar.py` | Finite state machines for constrained decode |
| `tool_system/dump_decoder_weights.py` | Checkpoint → flat Rust dump (`.rs.bin` + sidecar) |
| `tool_system/*_test.py`, `model/*_test.py` | Regression suites (`run_suites.py` runs every suite) |
| `calc/business.py`, `calc/sources.py` | Business arithmetic over a table, and which table answers ([calc/README.md](calc/README.md)) |
| `scripts/bootstrap.sh` | Install and demo, from a bare checkout |
| `scripts/demo.py` | Text in, proposal out, and what the pipeline did with it |
| `research/` | The probes the record cites, and their artifacts |

## Configuration

| Variable | Effect |
|---|---|
| `REBAR_DECODER` | Enable the repair loop |
| `REBAR_DECODER_BACKEND` | `rust` / `torch` / unset (rust iff a fresh dump exists) |
| `REBAR_DECODER_RS_LIB` | Path to `librebar_decoder.so` (default `decoder-rs/target/release/`) |
| `REBAR_INTENT_CKPT` | Which decoder arm to load |
| `REBAR_DECODE_CACHE` | Decoder result cache entries, 512 by default, 0 disables |
| `REBAR_ORGAN_RS` | `1` wires the Rust organ into the Python consumer (fallback on failure) |
| `REBAR_ORGAN_RS_BIN` / `REBAR_ORGAN_RS_ARCHIVE` | Organ binary / archive dir (defaults: cargo release path, `~/.local/share/rebar/organ`) |
| `RB_WINDOW` | Rust decoder window override (default 128; >128 is extrapolation) |
| `REBAR_WINDOW` | Python-side window override, same caveat |
| `RB_GEMM=0`, `RB_POOL=0`, `RB_PROFILE=1` | Decoder kernel switches / per-section profiler |
| `REBAR_DATA_ROOT` | Where records live |
| `REBAR_TOTEM` | Mirror personal memory to a local Totem database |
| `REBAR_API_PORT`, `REBAR_API_KEY` | HTTP surface |

## Licence

MIT. See [LICENSE](LICENSE).
