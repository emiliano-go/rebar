# Architecture overview

Rebar is one system that takes text in and returns an answer. Three parts
share the work. The **network** is a byte-level transformer and the only part
with weights. The **rules layer** is a deterministic controller that routes,
validates, stores, and journals. The **tools** are the record handlers the
rules route to. Retrieval over your files sits between them: the **organ**
finds the passage, cell, or table that carries the evidence, and the answer
is computed from that evidence, never from the model's memory of it.

The name is a backronym: Rules-first, Echo-gated, Byte-masked,
Abstain-triggered Repair. The doctrine follows from it:

- rules decide everything they can;
- the network only repairs refusals, and every byte it emits is
  grammar-masked during decode;
- every value it proposes must echo the user's own words;
- every proposal replays through the same pipeline before it counts.

The network has no trusted path. A proposal that fails any gate leaves the
original refusal standing, with the reason named.

## The layers in the tree

| Directory | Holds |
|---|---|
| `model/` | The base network only (`v6.py`, loader). No serving logic. |
| `organ/` | The serving organ between network and tools: decoder, grammar FSMs, KV stepper, span selection, the document consumer. Imports no tool implementations. |
| `core_py/` | The tool-agnostic engine core: registry contract, routing, handle pipeline, fallback and repair, storage, policy, MCP surface. |
| `tools/` (under `tool_system/`) | Capability implementations (docs, plans, databases, research, CRUD, learning, routines, jobs), composed onto the core by `tool_system/rebartools/tool_ctl.py`. |
| `tool_system/` | The shipped deployment: HTTP API, benches, suites, compatibility shims at every pre-split module path. |
| `organ-rs/`, `decoder-rs/`, `core-rs/` | Rust implementations of retrieval, decoding, and routing kernels. See [The Rust boundary](rust-boundary.md). |

Retargeting the engine at a new tool set means replacing the tools layer
(and its registry), not the layers below it. The engine core imports no tool
implementations, and a gate test enforces that training code imports no
deployment surface either.

## The mechanisms, page by page

- [Layers](layers.md): the four kinds of context and what may not leak
  across them.
- [Router](router.md): how a request earns a tool, in Rust and in rules.
- [Organ retrieval](organ-retrieval.md): the archive format, the search
  channels, fusion, and what ingest guarantees.
- [The decoder](decoder.md): repair-only decoding under grammar, the copy
  gate, hybrid slot filling, and the pointer head.
- [The model](model.md): the network itself, its download, and limits that
  are measured rather than preferred.
- [Context package](context-package.md): the bounded working set one
  operation is allowed to see, with verification attached.
- [Memory and records](memory.md): the record store, the journal,
  corrections, and the four gated memory systems.
- [Tools and policy](tools-and-policy.md): the registry contract, confirm
  gates, and the default policy for tools rebar did not ship with.
- [Consumer and resolution](consumer.md): span assembly, aggregate and
  definition handlers, joins, and cross-source entity resolution.
- [The Rust boundary](rust-boundary.md): crates, transports (FFI and the
  daemon), environment switches, and failure behaviour.
- [Training](training.md): the Songe loop from journal to trainer, reach
  settings, and checkpoint discipline.
- [Inference tiers](tiers.md): what each inference path costs, and what
  the model buys over the rules alone.
- [Hooks](hooks.md): observe or shape every turn.
- [Limits](limits.md): what the system cannot see or do, by component.

## Surfaces

- HTTP API (`rebar_api.py`): OpenAI-compatible chat completions behind a
  Bearer key, production on 127.0.0.1:8791.
- MCP server (`rebar_mcp.py`): the same tools over the Model Context
  Protocol, including tool catalogues provided by the harness.
- The Python package surface used by suites and benches (see the
  [API reference](../reference/api.md)).

## Benchmarks that guard the architecture

- BFCL v3 simple and irrelevance, SNIPS custom-intent, and LongMemEval run
  the full ladder (route, then action, then arguments) with the doorman
  first and decoder proposals passed through the same gates.
- The args wall (trained slot extractor) is the open front: argument
  accuracy is low on cross-tool benches, and anchor-proximity filling is
  the serving mechanism (see [The decoder](decoder.md)).
- The dense router experiment is recorded as a negative result: an
  untrained hashed n-gram retriever is calibrated but wrong on hundreds of
  near-duplicate tools at every threshold, which is why routing stays
  rules-first with a trained repair path instead of an embedding guess.
