<!-- description: The three parts of REBAR: learned heads that judge, organs that own a job, and organelles that carry the specialized mechanisms. -->

# The Body of REBAR

REBAR is a CPU + RAM native Mixture of Organs. It has **heads** that judge, **organs** that do the work, and **organelles** that carry the specialized mechanisms inside an organ.

A request enters through a surface, loads per-user context (`user_profile.py`), and runs inside `big_loop.py` over an append-only `TurnGraph` (`State.known`). The shared `<1M` Graph-JEPA encoder (`jepa_organs.py`) embeds `State.known` for the organs and heads, and the Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`) produces grounded output or a named abstention.

## Three words

| Word | What it is | Example |
|---|---|---|
| **Head** | A learned component with weights. It attaches to an organ and scores or selects actions, with CPU online adaptation in `user_profile.py`. | Graph-JEPA heads, tool-use head, visual/OCR head |
| **Organ** | A subsystem that owns a job end to end and appends to `State.known`. It is composed of organelles. | Document QA, memory, MCP tool use, visual, Graph-Bound Writer |
| **Organelle** | A specialized mechanism inside an organ. | Query composer, grid reader, grammar mask, verification gate |

!!! note "The rule of the body"
    Organs are composed of organelles. Heads attach to organs; they are not organelles. A head is not an organ, and an organelle is not a head.

## At a glance

```mermaid
flowchart LR
    REQ[Request] --> SHELL[API / MCP / UI]
    SHELL --> PROF[user_profile.py]
    PROF --> LOOP[big_loop.py / TurnGraph]
    LOOP --> JEPA[Graph-JEPA &lt;1M]
    JEPA --> ORGANS[Mixture of Organs + MCP Tools]
    ORGANS --> STATE[State.known]
    STATE --> WRITER[Graph-Bound Writer: decoder-rs CQ3/CQ4 + llguidance]
    WRITER --> OUT[ANSWER / COMPUTE / CODE / BASH or Abstain]
```

## The organs

| Organ | Job |
|---|---|
| **Router and Policy** | Decide what the request is, which organ owns it, and whether it may run. |
| **Archive and Retrieval** | Find the right passages, sessions, and documents. |
| **Document and Consumer QA** | Turn evidence into an answer and know when it is missing. |
| **Memory and Records** | Keep durable facts, documents, procedures, and episodes. |
| **MCP Tool-Use** | Choose MCP-only external tools, bind arguments, and keep state across turns. |
| **Symbolic Calculation** | Do exact arithmetic and aggregation over evidence. |
| **Verification** | Decide whether evidence supports a claim and refuse when it does not. |
| **Visual** | Read images, documents, charts, and handwriting. |
| **Graph-Bound Writer** | Emit `ANSWER`, `COMPUTE`, `CODE`, or `BASH` via `jepa_writer.py`, `decoder-rs` CQ3/CQ4, and `llguidance` masks. |
| **Runtime Learning** | Apply per-user context-injection and CPU online head adaptation (`user_profile.py`). |
| **Safety and Contract** | Keep actions legal, confirmed, and inside the workspace. |

## How a turn moves through the body

1. **Surface.** The request arrives through the HTTP API, the `rebar-code` MCP server, or the `dsh-rebar` UI.
2. **User profile (`user_profile.py`).** Per-user context-injection and CPU online head state are loaded.
3. **Loop and Graph-JEPA (`big_loop.py`, `jepa_organs.py`).** The `<1M` Graph-JEPA encoder embeds `State.known` in `TurnGraph`.
4. **Organs act.** Organs gather evidence from local files, memory, images, or MCP-only external tools and append results to `State.known`.
5. **Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`).** `decoder-rs` (CQ3/CQ4) with `llguidance` grammar masks emits `ANSWER`, `COMPUTE`, `CODE`, or `BASH`, or returns a named abstention.

## Go deeper

- [Heads](heads.md): the learned parts and what each one decides.
- [Organs and organelles](organs.md): the organ map and the machinery inside.
- [Component evaluation](policy.md): how a new component is measured.
- [Architecture overview](../architecture/index.md)
- [The model](../architecture/model.md)
