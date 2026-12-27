<!-- description: The REBAR pipeline and repository map: route, gather evidence, judge with heads, gate, and return a grounded answer. -->

# Architecture

REBAR answers by working through explicit stages: route the request, gather
evidence, let the learned parts judge it, apply the gates, and return a grounded
answer or a named abstention.

## How a request flows

```mermaid
flowchart TB
    USER([You: text, files, pictures])

    SRV["Server: HTTP API and MCP<br/>identity, limits, reply language"]

    subgraph GATES["Gates, tried in order"]
        direction LR
        ABOUT["Assistant questions<br/>who, what, time, recap"]
        MEM["Memory<br/>save, recall, correct"]
        SCHED["Schedule<br/>meetings, reminders"]
        ABOUT --> MEM --> SCHED
    end

    subgraph DECIDE["Deciding what the request is"]
        direction LR
        ROUTE["Router and policy<br/>which tool, is it allowed"]
        PLAN["Plan layer<br/>several steps, one at a time"]
        ROUTE <--> PLAN
    end

    subgraph ORGANS["Organs: they gather and compute"]
        direction LR
        REC["Records<br/>lists, money, contacts"]
        DOC["Documents<br/>Rust archive search"]
        WEB["Web<br/>search and read"]
        SEE["Vision<br/>OCR, tables, charts"]
        FILES["Files and shell<br/>sandboxed"]
        CALC["Compute<br/>exact maths and dates"]
    end

    subgraph CHECK["Judging and checking"]
        direction LR
        HEADS["Heads<br/>relevance, span, verify, copy"]
        GATE["Deterministic checks<br/>grounding, types, confirmation"]
        HEADS --> GATE
    end

    subgraph REPLY["Reply"]
        direction LR
        COMPOSE["Composer<br/>catalog wording around the evidence"]
        OUT(["Answer with sources,<br/>a question, or a named abstention"])
        COMPOSE --> OUT
    end

    USER --> SRV --> GATES
    GATES -- "not theirs" --> DECIDE
    DECIDE --> ORGANS --> CHECK --> REPLY
    GATES -- "answered" --> REPLY
    CHECK -. "needs another step" .-> DECIDE
```

| Stage | What happens |
|---|---|
| Server | Accepts the request, identifies the user and sets the reply language. |
| Gates | A question about the assistant, a fact to save or recall, or a schedule request is answered here. Memory and schedule run their calls through the executor, which checks the schema and permission of each. |
| Router and policy | Picks the owning tool and whether it may run. A request with several steps is planned and run one step at a time. |
| Organs | Gather the evidence or compute the value. |
| Heads and checks | Propose a span, value or call, then check that it is grounded, well typed and allowed. Changes wait for a yes. |
| Composer | Places the evidence unchanged inside wording from the language catalog. |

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
