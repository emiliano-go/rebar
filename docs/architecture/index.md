<!-- description: The REBAR architecture: CPU + RAM native Mixture of Organs, TurnGraph (State.known), big_loop.py, <1M Graph-JEPA encoder, Graph-Bound Writer, and Lean 4 proofs. -->

# Architecture

REBAR is a CPU + RAM native Mixture of Organs AI model. It starts as a blank slate with MCP-only external tools, records every observation in an append-only `TurnGraph` (`State.known`), and emits grounded output through a Graph-Bound Writer.

Every organ and organelle is listed on the [organ map](organ-map.md).

## How a request flows

```mermaid
flowchart TB
    USER([User: text, files, images]) --> SRV["Server: HTTP API and MCP<br/>identity, limits, reply language"]
    SRV --> PROF["User profile (user_profile.py)<br/>context-injection + CPU online head adaptation"]
    PROF --> LOOP

    subgraph LOOP["big_loop.py (append-only TurnGraph / State.known)"]
        direction TB
        JEPA["Shared &lt;1M Graph-JEPA encoder (jepa_organs.py)<br/>encodes State.known"] --> ORGANS["Mixture of Organs<br/>files, memory, vision, calc, MCP-only external tools"]
        ORGANS --> GRAPH["TurnGraph (State.known)<br/>append-only facts and tool results"]
        GRAPH --> JUDGE{"Exit / repair gate"}
        JUDGE -->|continue| JEPA
    end

    subgraph WRITER["Graph-Bound Writer (jepa_writer.py + decoder-rs)"]
        direction LR
        CQ["decoder-rs CQ3/CQ4<br/>+ llguidance grammar masks"] --> MODES["ANSWER · COMPUTE · CODE · BASH"]
    end

    JUDGE -->|finish or abstain| WRITER
    WRITER --> OUT(["Grounded output or named abstention"])

    classDef default fill:#ffffff,stroke:#4a4a4a,color:#1a1a1a
    classDef head fill:#eef1fb,stroke:#3f51b5,color:#1a1a1a
    classDef organ fill:#fafafa,stroke:#b8b8b8,color:#1a1a1a
    class WRITER head
    class LOOP organ
```

| Stage | What happens |
|---|---|
| Server | Accepts the request, identifies the user, and sets the reply language. |
| User profile (`user_profile.py`) | Applies per-user context-injection and CPU online head adaptation. |
| `big_loop.py` | Runs the Mixture of Organs over the append-only `TurnGraph` (`State.known`). |
| Graph-JEPA (`jepa_organs.py`) | Shared `<1M` parameter encoder that embeds `State.known` for organs and heads. |
| Organs and MCP tools | Gather evidence from local state, files, images, or MCP-only external tools and append to `State.known`. |
| Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`) | Generates `ANSWER`, `COMPUTE`, `CODE`, or `BASH` using CQ3/CQ4 quantization and `llguidance` grammar masks. |

Every decision and call along the way is written to the trace and the journal.

See [Graph gates](graph-gates.md) and [Replies and languages](replies.md).

## The model and writer

- **Shared Graph-JEPA encoder (`jepa_organs.py`)**: A `<1M` parameter encoder operating on `TurnGraph` (`State.known`) on CPU.
- **Per-user adaptation (`user_profile.py`)**: Context-injection and CPU online head adaptation personalize head behavior per user without modifying shared base weights.
- **Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`)**: Quantized Rust inference (`CQ3`/`CQ4`) paired with `llguidance` grammar masks constrains every generated token to valid `ANSWER`, `COMPUTE`, `CODE`, or `BASH` forms grounded in `State.known`.

See [The model](model.md) and [The Body](../body/index.md).

## Formal verification

Core loop termination, append-only `TurnGraph` monotonicity, and writer grounding invariants are proved in Lean 4:

- `RebarLoop.lean`: loop state transitions and `State.known` append-only invariants.
- `RebarWriter.lean`: grammar-masked writer binding and abstention invariants.

## Where the work lives

| Path | Responsibility |
|---|---|
| `organ/` | Organs and organelles: document/consumer QA, visual, tool support, memory, `jepa_organs.py`, `jepa_writer.py`. |
| `core_py/` | Engine core: `big_loop.py`, `TurnGraph` (`State.known`), `user_profile.py`, routing, gates, policy, guards. |
| `model/` | Neural model definitions, heads, tokenizers, and loaders. |
| `decoder-rs/` | Rust inference runtime (`CQ3`/`CQ4` quantization and `llguidance` grammar masks). |
| `organ-rs/` | Rust document archive and retrieval. |
| `core-rs/` | Rust routing and binding fast paths. |
| `calc/` | Exact arithmetic and symbolic calculation. |
| `training/` | Offline training and the optional Songe sleep cycle. |
| `tool_system/` | HTTP API, MCP server, harness adapters, and test campaigns. |

## Surfaces

- **HTTP API** (`tool_system/rebar_api.py`): question answering, verification, reranking, vision, capabilities, and chat completion.
- **`rebar-code` MCP server** (`tool_system/rebar_mcp.py`): stdio JSON-RPC for IDE and agent harnesses. External tools enter exclusively through MCP.
- **`dsh-rebar` UI**: workspace dashboard for records, citations, and visual queries.

## Deeper pages

- [The model](model.md): Graph-JEPA, heads, and Graph-Bound Writer.
- [Input head](input-head.md): free phrasing to a typed request.
- [Graph gates](graph-gates.md): assistant questions, memory, and schedule.
- [The graph loop](loop.md): `big_loop.py`, `TurnGraph`, and exit gates.
- [Reading long text](reading-long-text.md): many looks and carried state.
- [Replies and languages](replies.md): catalogs and the reply voice.
- [Tool-decision heads](tool-heads.md): conversation type, method choice, clause scope, reference source.
- [Actionability head](actionability-head.md): schema-conditioned call/no-call/missing-capability gate.
- [The body](../body/index.md): heads, organs, and organelles.
- [Organ retrieval](organ-retrieval.md): archive channels and scopes.
- [Consumer and resolution](consumer.md): document answer paths.
- [Memory and records](memory.md): facts, documents, and state.
- [Tools and policy](tools-and-policy.md): MCP-only external tools and gates.
- [The Rust boundary](rust-boundary.md): Rust crates (`decoder-rs`, `organ-rs`, `core-rs`) and the serving path.
- [Limits](limits.md): explicit boundaries.
