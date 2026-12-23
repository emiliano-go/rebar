<!-- hand written -->

# Glossary

Every term the docs use, defined once. Where a term has an owning file, the file is named, because a definition that lives in two places drifts.

Paths beginning `tools/` name modules in the rebar-mcp repository, which owns the tool implementations and their server; `core_py/`, `organ/` and `model/` are in this checkout.

**abstain**: the result saying what stopped it: `{"status": "abstain", "reason": ...}` with one of the reasons listed in [reference/reasons.md](reasons.md). Not a refusal: `access_denied` is policy, `no_value` is a missing word.

**archive**: a persisted store on disk. Two senses: one tool's records, kept in the workspace SQLite store (`rebar.db`) under the `archive` name that tool declares in `tools_registry.json`, and the organ's document archive (`organ-rs`, rooted at `REBAR_ORGAN_RS_ARCHIVE`).

**arm**: a set of model weights on disk. The 150M stack serves exported `RBCQ1` / `RBCQPCG1` files through `decoder-rs`, and each runtime resolves the files it loads.

**battery**: a fixed, frozen set of cases run to measure one part of the system instead of describing it. The paraphrase battery (`tool_system/paraphrase_battery.py`) is the routing one, scored on recall and precision, and the promotion gate reads those two rates.

**capture**: the opt-in decoder journal of encounters and verdicts (`core_py/capture.py`, enabled by `REBAR_CAPTURE`): one JSONL row per event, with a closed verdict set (`accepted`, `rejected`, `copy_rejected`, `no_proposal`, `contract_rejected`, `name_disagreement`, `cross_tool`).

**carry**: recurrent state kept across tiles: carried keys and values, optionally compressed into summary tiles at the tile join (`compress_carry`), set by `--carry` and the arm's `carry`/`win_kv`.

**channel**: one retrieval scorer in the organ, fused by reciprocal rank fusion: BM25, exact, field, date, byte trigram, and the optional learned selector (`organ-rs/src/lib.rs`, channel bits on every hit).

**checkpoint**: a set of model weights on disk. The 150M stack serves exported `RBCQ1` / `RBCQPCG1` files through `decoder-rs`; the organ runtimes resolve their weight paths and a missing file is an error, never a smaller model.

**constituent**: a modifier that names what a product is made of or an actual different product, so a bare noun already on your list may be a second line and the engine asks: `olive` in `olive oil`. The code's word for it is `material` (`CONSTITUENTS` in `tools/wordbanks.py`, `tools/learning_words.py:_modifier_kind`).

**context package**: the typed Layer 4 working set for one operation: task, evidence items, computed values, and verification flags (`organ-rs/src/context.rs`, `ContextPackage`). The Python consumer assembles an equivalent shape without constructing the type.

**copy gate**: the check that a repair only echoes your words, never invents one and never drops one (`tools/learn_cmd_misc.py:_copy_ok`): numbers exact, words within edit distance 1 or 2, an adjacent transposition as one edit, with stop words, grammar tokens, and learned phrasing words exempt.

**daemon**: the long-lived `rebar-organ serve` process that owns an archive and answers one JSON object per line; the Python adapter (`organ/consumer/rust_organ.py`) talks to it and falls back to one-shot CLI calls when it dies.

**decoder**: the neural serving stack (`decoder-rs` and the organ runtimes) that scores, plans and generates over the 150M weights. It never writes records directly: a proposal is replayed through every gate, and the funnel counters on the controller record where proposals die (`funnel_counts`).

**doorman**: the deterministic router: it decides which tool, if any, a request names, from grammar and vocabulary in the registry plus learned routines (`core_py/routing.py`, with kernels in `core-rs`). Not a model.

**field**: a named slot on a record, with a type from [reference/fields.md](fields.md), declared per tool in `tools_registry.json`.

**gate**: a check that must pass before a proposal or a record counts. The docs name them individually: copy gate, confirm gate (`pending_confirm`), stem-presence and join gates in the consumer, and the family and confidence gates in the decoder funnel.

**grammar**: the finite-state constraint a constrained decode emits under (`organ/grammar.py`): `Grammar` for battery templates, `BenchGrammar` for cross-tool canonicals, `SegmentedFsm` for a free prefix and a constrained tail.

**hard field**: a field where an explicit mismatch excludes a record, so it is never inferred from prose; declared in a tool's `hard_fields` and enforced at resolve time.

**intent**: a request's meaning rather than its wording: the tool, action and slot values a planner reads out of a sentence, which the engine then executes as if you had typed the command.

**journal**: an append only record. Each record tool keeps a mutation journal of before and after states (`journal_<tool>.jsonl`); registry mutations go to `journal_registry.jsonl`; `REBAR_CAPTURE` adds the journal of encounters and verdicts, off unless set.

**label verdict**: your answer to whether a longer name is a second line, stored in `label_verdicts.json` as `separate` or `same`. A `kind:<word>` key records that the modifier itself means a separate line (`tools/learning_org.py:_label_settle`).

**layer**: one of the four kinds of context kept apart by owner and lifetime: 1 persistent source of truth, 2 organ retrieval, 3 compressed memory, 4 active context ([Architecture overview](../architecture/index.md), [Layers](../architecture/layers.md)). Prose says "Layer 1" or "Layer 4" for short.

**lineage**: the people whose use justified a promoted organisation word (`tools/learning.py`).

**manifest**: `manifest.tsv`, the organ archive's index of documents: id, version, length, FNV fingerprint, collection, owner, tags, kind (format v2, `organ-rs`).

**moment**: a journal row that carries a request, a proposal and a hard outcome, so it can be replayed and scored later (`tools/routines_jobs.py:moment_set`).

**near miss**: a candidate that came close without matching: a name one slip from a word you used, a table missing one column, a condition that almost holds. Reported so a person can choose or reword instead of guessing (`calc/sources.py` returns near misses with reasons; the decoder's near-name question is captured as `name_disagreement`).

**organ**: the serving layer between the network and the tools: decoder, grammar, KV stepper, span selection, hybrid repair and the document consumer, named by `organ/`; the Rust retrieval archive is `organ-rs`. Prose often says "the organ" for the running system as a whole; [Architecture overview](../architecture/index.md) owns the layer.

**organisation layer**: phrasing that crosses people in one organisation: a word needs three people and five uses (`ORG_MIN_USERS`, `ORG_MIN_USES`), expires after 180 days, and is promoted or revoked by review (`tools/wordbanks.py`, `tool_system/rebar_cli.py`).

**pointer**: the 5th head's distribution over source positions, which lets it copy a value out of the evidence instead of generating it from weights (`model/pointer_copy_gen_head.py`).

**promotion**: moving a reviewed organisation word into service.

**qualifier**: a modifier that says how much or what state of the same product rather than naming a different one, so it never earns a question of its own: `large` in `large eggs` (`QUALIFIERS` in `tools/wordbanks.py`, `core_py/shared_words.py:qualifier_word`).

**reach**: how far one position can attend: the trained window plus the sinks and the rest of its own tile, so effective reach sawtooths between the window and the window plus one tile. In training, reach is the ladder accounting of window, carry, and summary tiles.

**record**: one entry in an archive: the declared fields plus `id` (prefixed by the tool's `id_prefix`), `valid_from`, and, after corrections, the `was` history (`tools/crud.py`).

**repair**: the rewrite the decoder proposes for a request it could not parse, which must pass the copy gate. A learned repair is a stored one replayed first; hybrid repair re-picks an invented slot value as a verbatim span (`organ/hybrid.py`).

**replay**: running a proposal through the same engine path as a typed request (`_handle` end to end), so the proposal earns nothing a typed request would not get; a policy denial from replay is returned as the turn's answer.

**revocation**: removing a promoted word from the organisation layer (`rebar_cli` org revoke).

**routine**: where a word has been filed before, learned from records: at least three filings (`ROUTINE_MIN`), most evidence on one tool (`ROUTINE_SHARE` 0.6), fresh enough (180 days), newest filing agreeing with the majority, and consulted only where nothing else named a tool (`tools/routines_jobs.py:_routine_tool`).

**section**: a heading-bounded unit of a document, the unit a `SourceRef` names and retrieval returns; segments are the heading-bounded runs inside a tile that sections are built from (`organ-rs`).

**serving**: the live path that answers turns through the organ pipeline and the Rust library (`decoder-rs`), as opposed to training, benches, and shadow sampling.

**shard**: one partition of the organ archive with its own index sidecar, assigned by FNV hash of the document id modulo the shard count (`archive.cfg`).

**sidecar**: a persisted companion file that must match the data it describes: the organ's per-shard index (`index/shard-<nn>.bin`, validated against the manifest and rebuilt when stale).

**slip**: a typing error close enough to be read as the intended word, usually one Damerau edit with an adjacent transposition counting as one (`core_py/shared_words.py:_slip`).

**span**: a byte range of stored text with its section header, the unit retrieval returns and an answer cites (`SourceRef`: doc id, version, start, end, section). Span selection (`organ/spanselect.py`) also picks value spans inside a request.

**stem**: the light suffix-stripped form the organ indexes and matches (`token::stem` in `organ-rs`, exposed as `py_stems`), so `painting` and `paint` share one; the consumer's stem-presence gate compares against that same vocabulary.

**strong keyword**: a tool's signature keyword, weighted double a plain keyword in routing (`2.0 * len` against `1.0 * len`); its slip evidence counts only where the tool is otherwise named.

**tier**: one rung of inference: tier 0 is the engine alone, tier 1 adds the 150M neural stack ([Inference tiers](../architecture/tiers.md)).

**tile**: the fixed block a subsystem works in: 64 bytes for the model's attention tile (`block64`), 1024 bytes for organ ingest and its byte-trigram signature.

**tool**: a named capability with an archive, an action set and a field set, declared in `tools_registry.json` and listed in [reference/tools.md](tools.md).

**turn**: one request and its outcome: the dict `handle()` returns, whose `status` names the kind (`done` for a record or answer, `abstain`, `pending_confirm`, `plan_repair`, `ask`, `smalltalk`, `declined`).

**window**: two settings that are never interchangeable. The *attention window* (`REBAR_WINDOW_PROFILE`, `REBAR_ATTENTION_WINDOW`) is how far the model attends; a wider number than the weights were trained at is extrapolation unless explicitly allowed, always labelled. The *document context window* (`REBAR_DOC_CONTEXT_WINDOW`, 32k default, 16k selectable) is how much document a reader may be handed - a retrieval budget, not a reach.
