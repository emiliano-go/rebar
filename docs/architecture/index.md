# Architecture overview

Rebar is one system that takes text in and returns an answer. Three parts share the work. The **network** is a byte-level transformer, the only component trained as a language model. The **rules layer** is a deterministic controller that routes, validates, stores and journals. The **tools** are the record handlers the rules route to. Retrieval over your files sits beside them. The **organ** finds the passage, cell or table that carries the evidence. The answer is computed from that evidence, never from the model's memory of it.

The name is a backronym: Rules-first, Echo-gated, Byte-masked, Abstain-triggered Repair. The doctrine follows from it:

- rules decide everything they can;
- the network only repairs refusals, and every byte it emits is grammar-masked during decode;
- every value it proposes must echo the user's own words;
- every proposal replays through the same pipeline before it counts.

The network has no trusted path. A proposal that fails any gate leaves the original refusal standing, with the reason named. [The decoder](decoder.md) has the full gate order.

## The layers in the tree

| Directory | Holds |
|---|---|
| `model/` | The base network (`v6.py` over `v5.py`, loader, `v7.py` for copy-gate checkpoints) plus legacy consumer/ingest/KV-stepper files kept beside it. No tool implementations. |
| `organ/` | The serving organ between network and tools: decoder and grammar FSMs, KV stepper, span selection, hybrid repair, the document consumer. Imports nothing above it except one lazy `rebartools` import in `semantic_autotrain.py`, which the layering gate flags. |
| `calc/` | Business arithmetic over tables: the full named-metric catalogue (roi/margin/roas/share/growth/conversion/CAC/cohorts/inventory/win-rate/NPS/burn/runway/achievement and more) in exact decimal (standalone CLI/library for loose CSVs; the same catalogue is wired into DatabaseLayer ask inside turns). Proofs live in the sibling `rebar-math` repository. |
| `core_py/` | The tool-agnostic engine core: registry contract and API, routing, handle pipeline, fallback and repair, storage paths, policy, hooks, capture journal. Contract in `core_py/protocol.py`. |
| `tool_system/rebartools/` | Compatibility aliases at the pre-split module paths (each re-exports the `core_py` module that owns the code), the `ToolCtl` MCP proxy (`tool_ctl.py`), its stdio client (`mcp_client.py`), the access policy and the registry API. It holds no tool implementation, MCP server, registry or tool data. |
| `tool_system/` | The deployment surfaces: HTTP API, main MCP server, benches, suites, the MCP host and plan client, and the generator behind the reference pages. |
| rebar-mcp (sibling repository) | The tools layer: `tools/` capability implementations (CRUD, databases, docs layer, jobs, learning, research, routines, plan layer, goal reconciliation, wordbanks, multisource, calculator), `tools_registry.json` (the contract every tool declares, including routing vocabulary), `tool_data/`, and `rebar_mcp_server/` (the engine composition and the JSON-RPC server `rebar` calls over stdio). |
| `organ-rs/`, `decoder-rs/`, `core-rs/` | Rust implementations of retrieval, decoding, and routing kernels. See [The Rust boundary](rust-boundary.md). |

`ToolCtl` in this checkout is a proxy: it keeps the constructor and call shape every caller already imports, forwards a turn to `rebar_mcp_server.server` over MCP, and reaches everything else through `rebar_engine_attr` / `rebar_engine_call`. The mixin-assembled engine lives in rebar-mcp. To retarget the engine at a new tool set, replace the tools layer and its registry there, not the layers below them. The layering gate (`tool_system/layering_test.py`) enforces the crossings: the model imports nothing above it, the organ imports no tool implementations, the core imports no tools or MCP server, and training imports no deployment surface.

## One turn, with owners

1. **Screen and resolve** (`core_py/handle_core.py`): hostile-text screen first (unless a confirm is pending), then multihop and alias resolution, then clause splitting.
2. **Route** (`core_py/routing.py`, `core-rs`): keyword evidence becomes a tool verdict or a named abstention. See [Router](router.md).
3. **Execute or retrieve**: record tools run against the per-user workspace; document questions go to the consumer over the Rust organ. See [Consumer and resolution](consumer.md).
4. **Repair on abstention** (`core_py/fallback.py`): learned repair first, then the decoder under grammar, hybrid slot re-picking, the copy gate, and a full replay. See [The decoder](decoder.md).
5. **Journal**: mutations write before/after state; decoder encounters write capture rows when capture is on. See [Memory and records](memory.md).

## The mechanisms, page by page

- [Layers](layers.md): the four kinds of context and what may not leak across them.
- [Router](router.md): scoring weights, slip tiers, tie-breaking, and the single-call Rust route core.
- [Organ retrieval](organ-retrieval.md): archive and shard format, tokenizer and stemmer, the six channels, the trigram admission gate, RRF fusion, and scope semantics.
- [The decoder](decoder.md): the ordered gates before and after decode, backend selection rules, hybrid repair, span selection, the pointer head, and the hardwired copy bias.
- [Fusion defaults, measured](fusion-defaults.md): which fused modes are on by default, the full-set and heldout numbers behind that, and where the rejected candidates are recorded.
- [The model](model.md): the network itself: grafts with learned gates, the persistent index, and what is actually published.
- [Context package](context-package.md): the typed working set, its budget and conflict rules, and how the Python consumer relates to it.
- [Harness caps](harness-caps.md): the document context window (distinct from the attention window), the memory-store and retrieval-cache caps, their defaults and validation, and the versioned in-process model API.
- [Memory and records](memory.md): journals, facts, corrections as edges, the four memory systems, and the capture-to-training loop.
- [Tools and policy](tools-and-policy.md): the validated registry contract, registration rollback, confirm gates, and the argument policy for foreign catalogues.
- [Container argument binding](container-binding.md): JSON Schema on the tool record, the Rust binder for arrays, objects, tuples and `any`, and the split that keeps scalars in Python.
- [Reasoning under tools](reasoning.md): the checked plan policy (done criteria, bounded retry on a different call, honest stops), the reasoning suite that A/B-tests it, and the research it comes from.
- [Consumer and resolution](consumer.md): the question dispatcher, its handlers, the stem-presence and join gates, aggregate guards, and cross-source resolution.
- [Plan execution and evidence](plan-ledger.md): how a multi-step plan shares one search and keeps one typed evidence ledger.
- [Preference profiles and advice](preference.md): profile items and their slots, supersession and recency, question-conditioned selection, the rubric plan (including the no-positive case), the grounded composer and the preference judge proxy.
- [Diagrams in explanations](diagrams.md): the Mermaid families, the usefulness gate, validation and repair, and the measured quality of diagrams for multi-step answers.
- [The Rust boundary](rust-boundary.md): crates, FFI and daemon transports with the exact operation list, freshness rules, and failure behaviour.
- [Training](training.md): capture verdicts, the distill promotion gate, trainer flags grouped by mechanism, and checkpoint discipline.
- [Inference tiers](tiers.md): what each inference path costs, measured.
- [Hooks](hooks.md): observe or shape every turn.
- [Limits](limits.md): what the system cannot see or do, by component.

## Surfaces

- **HTTP API** (`tool_system/rebar_api.py`): OpenAI-compatible `/v1/models` and `/v1/chat/completions` (streaming and not), plus `/v1/rebar/*` endpoints for records, memory (read, export, recall, import), learning, aliases, capabilities, cost, verify, reconcile, canvas, connections, MCP profile, and proactive state. A chat turn is one `handle()` call; pending confirms complete as the next user message.
- **MCP server** (`tool_system/rebar_mcp.py`): JSON-RPC 2.0 over stdio (the protocol version is echoed from the client, defaulting to 2024-11-05) exposing `rebar_handle`, `rebar_status`, `rebar_reconcile`, `rebar_register_tool`, `rebar_unregister_tool`, `rebar_list_tools`, and `rebar_pipeline`.
- **Embedding**: `ToolCtl(user, data=, policy=, hooks=)` and its `handle()` return dicts are the Python surface suites and benches use.

Wiring any of these into another harness (provider registration, MCP client config, in-process embedding, foreign tool catalogues) is [Integrating a harness](../setup/harness-integration.md).

## Benchmarks that guard the architecture

- BFCL v3 simple and irrelevance and SNIPS custom-intent report the full ladder: route, then action, then arguments. LongMemEval runs the same `handle()` surface over the facts layer. In every case the doorman goes first, and decoder proposals pass through the same gates.
- The args wall is the open front. Argument accuracy on cross-tool benches is low, and hybrid span re-picking is the serving mechanism that keeps values grounded (see [The decoder](decoder.md)).
- The dense router experiment is recorded as a negative result. An untrained hashed n-gram retriever is calibrated but wrong on hundreds of near-duplicate tools at every threshold. That is why routing stays rules-first with a trained repair path instead of an embedding guess.
