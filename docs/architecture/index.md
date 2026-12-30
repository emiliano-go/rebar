<!-- description: The REBAR pipeline and repository map: route, gather evidence, judge with heads, gate, and return a grounded answer. -->

# Architecture

REBAR answers by working through explicit stages: route the request, gather
evidence, let the learned parts judge it, apply the gates, and return a grounded
answer or a named abstention.

Every organ and organelle, including what is built but not connected, is on the
[organ map](organ-map.md).

## How a request flows

```mermaid
flowchart TB
    USER([You: text, files, pictures]) --> SRV["Server: HTTP API and MCP<br/>identity, limits, reply language"]
    SRV --> GATE["Memory gate<br/>runs before the loop"]
    GATE --> SPLIT

    subgraph LOOP["The big loop"]
        direction TB
        SPLIT["Split into parts<br/>by punctuation and joining words"] --> MOVES["Moves, tried in a fixed order<br/>each decides whether the part is its own"]
        MOVES --> GRAPH["Turn graph<br/>results recorded, writes staged"]
        GRAPH --> JUDGE{"Decision head<br/>is the request fulfilled?"}
        JUDGE -->|not yet, or repair| MOVES
    end

    subgraph INPUT["Input head (one of the moves)"]
        direction TB
        PICK["Record requests<br/>tool · action · values"] ~~~ CALCPICK["Calculation picker<br/>which operation, which words"]
    end

    subgraph ORGANS["Organs behind the moves"]
        direction TB
        REC["Records · memory<br/>schedule"] ~~~ ASK["Assistant<br/>questions"] ~~~ CALC["Reasoner<br/>and maths"]
        DOC["Documents<br/>Rust archive"] -.->|no answer| WEB["Web search<br/>page reading"]
        FILES["Files, code, shell<br/>sandboxed"] ~~~ VIS["Visual head<br/>text · objects · charts"]
    end

    subgraph OUTPUT["Output head"]
        direction LR
        SEG["Checked quoting<br/>evidence copied unchanged"] --> VOICE["Voice<br/>phrase tables per language"]
    end

    MOVES --> INPUT
    MOVES --> ORGANS
    JUDGE -->|finish, ask or abstain| OUTPUT
    OUTPUT --> OUT(["Answer with sources, a question, or a named abstention"])

    subgraph NEXT["Planned, not built"]
        direction LR
        STEPS["Input head, run first<br/>steps · kind · depends on"] -.-> RUN["Loop handler<br/>one ready step at a time"] -.-> RETRY["Failed step runs again<br/>differently, up to 3 times"]
    end

    SRV -.-> STEPS

    classDef default fill:#ffffff,stroke:#4a4a4a,color:#1a1a1a
    classDef head fill:#eef1fb,stroke:#3f51b5,color:#1a1a1a
    classDef organ fill:#fafafa,stroke:#b8b8b8,color:#1a1a1a
    classDef planned fill:#ffffff,stroke:#9a9a9a,color:#555555,stroke-dasharray:6 4
    class INPUT,OUTPUT head
    class LOOP,ORGANS organ
    class STEPS,RUN,RETRY,NEXT planned
```

Solid boxes run today. Dashed boxes are planned and not built.

| Stage | What happens |
|---|---|
| Server | Accepts the request, identifies the user and sets the reply language. |
| Memory gate | Answers or records memory statements before the loop starts. |
| The big loop | Splits the message, offers each part to the moves in order, records what they return and holds writes until the turn ends. |
| Input head | One move: picks the records tool, the action and the values. It also picks the calculation a maths question asks for. |
| Organs | Records, documents, web, files, maths and pictures: gather the evidence or compute the value. |
| Decision head | Decides whether to finish, try another move, ask, or give up. |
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
