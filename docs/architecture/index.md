<!-- description: The REBAR pipeline and repository map: route, gather evidence, judge with heads, gate, and return a grounded answer. -->

# Architecture

REBAR answers by working through explicit stages: route the request, gather
evidence, let the learned parts judge it, apply the gates, and return a grounded
answer or a named abstention.

Every organ and organelle, with what the engine can actually load, is on the
[organ map](organ-map.md).

## How a request flows

![Architecture: heads and organs](architecture.svg)

The source is `architecture.dot`; rebuild with `dot -Tsvg architecture.dot -o architecture.svg`.

Green parts are loaded by the engine, amber parts are switched off, blue parts are in progress and grey parts are not connected. Each part's modules are on the [organ map](organ-map.md).

| Stage | What happens |
|---|---|
| Server | Accepts the request, identifies the user and sets the reply language. |
| Input head | Turns free phrasing into a typed request. Request understanding and acting are switched off in the public setup. |
| Visual head | Reads text, objects, charts and tables from pictures. |
| Deciding organs | Answer questions about the assistant, pick the tool, check it may run, and run several steps one at a time. |
| Gathering organs, memory and records | Gather the evidence or compute the value. |
| Judging and checking | Proposes a span, value or call, then checks that it is grounded, well typed and allowed. Changes wait for a yes. |
| Output head | Places the evidence unchanged inside wording from the language catalog. |

Every decision and call along the way is written to the trace and the journal.

See [Graph gates](graph-gates.md) and [Replies and languages](replies.md).

## The model

The model is the active heads plus the organs that run them. The core
discriminative head is a frozen bidirectional encoder with four tasks:
relevance, span selection, verification, and abstention. A pointer-copy head
turns verified spans into output. Vision/OCR heads read images, and tool-use
heads propose calls and bind arguments.

The model is not a single weight file, and the 150M encoder is one head, not
the whole system. See [The model](model.md) and [The Body](../body/index.md).

## Where the work lives

| Path | Responsibility |
|---|---|
| `organ/` | Organs and organelles: proof, document/consumer QA, web, visual, tool support, memory. |
| `core_py/` | Engine core: routing, gates, policy, guards, runtime state, and answer paths. |
| `model/` | Neural model definitions, heads, tokenizers, and loaders. |
| `decoder-rs/` | Rust inference runtime for the model and heads. |
| `organ-rs/` | Rust document archive and retrieval. |
| `core-rs/` | Rust routing and binding fast paths. |
| `calc/` | Exact arithmetic and symbolic calculation. |
| `training/` | Offline training and the optional Songe sleep cycle. |
| `tool_system/` | HTTP API, MCP server, harness adapters, and test campaigns. |

## Surfaces

- **HTTP API** (`tool_system/rebar_api.py`): question answering, verification,
  reranking, vision, capabilities, and chat completion.
- **`rebar-code` MCP server** (`tool_system/rebar_mcp.py`): stdio JSON-RPC for
  IDE and agent harnesses.
- **`dsh-rebar` UI**: workspace dashboard for records, citations, and visual
  queries.

## Deeper pages

- [The model](model.md): heads, pointer-copy, and visual/OCR.
- [Input head](input-head.md): free phrasing to a typed request.
- [Graph gates](graph-gates.md): assistant questions, memory and schedule.
- [The graph loop](loop.md): steps, exit gate and checks.
- [Reading long text](reading-long-text.md): many looks and carried state.
- [Replies and languages](replies.md): catalogs and the reply voice.
- [Tool-decision heads](tool-heads.md): conversation type, method choice, clause scope, reference source.
- [Actionability head](actionability-head.md): schema-conditioned call/no-call/missing-capability gate.
- [The body](../body/index.md): heads, organs, and organelles.
- [Organ retrieval](organ-retrieval.md): archive channels and scopes.
- [Consumer and resolution](consumer.md): document answer paths.
- [Memory and records](memory.md): facts, documents, and state.
- [Tools and policy](tools-and-policy.md): tool calls and gates.
- [Web reasoning](web-reasoning.md): multi-hop web reading.
- [The Rust boundary](rust-boundary.md): Rust crates and the serving path.
- [Limits](limits.md): explicit boundaries.
