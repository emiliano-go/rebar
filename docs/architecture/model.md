<!-- description: The REBAR model: Brain (<1M shared Graph-JEPA), Senses (specialist encoders + MCP-only tools), and Voice and Hands (350M Graph-Bound Writer). -->

# The model

REBAR separates reasoning, perception, and generation into three layers: **Brain**, **Senses**, and **Voice and Hands**. The model does not carry world knowledge in its weights; it encodes `TurnGraph` (`State.known`) and emits grounded output from observed evidence.

## Brain, Senses, and Voice and Hands

| Layer | Components | Role |
|---|---|---|
| **Brain** | `big_loop.py`, append-only `TurnGraph` (`State.known`), `<1M` shared Graph-JEPA (`jepa_organs.py`) | Encodes `State.known`, schedules organ calls, and enforces exit and repair gates. |
| **Senses** | Specialist retrieval, reader, NLI, vision, and HTR encoders + MCP-only external tools | Gathers evidence from local state, files, images, and MCP tools, appending facts to `State.known`. |
| **Voice and Hands** | 350M Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`) | Emits `ANSWER`, `COMPUTE`, `CODE`, or `BASH` constrained by `llguidance` grammar masks and `CQ3`/`CQ4` quantization. |

A head or encoder makes a judgment or proposes a value. The owning organ applies its contract, grounding, and safety gates before the value is committed to `State.known` or emitted.

## What a head is not

A head is not an organ and not an unconstrained narrative generator. It does not replace the retrieval that found the evidence, and it does not get the last word on whether an answer is adopted. A research artifact that is not on the shipped serving path is not a production head.

## The output path

1. `big_loop.py` encodes `TurnGraph` (`State.known`) with the `<1M` shared Graph-JEPA encoder.
2. Senses (specialist retrieval, reader, NLI, vision, HTR encoders, and MCP-only tools) gather evidence and append observations to `State.known`.
3. The 350M Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`) generates `ANSWER`, `COMPUTE`, `CODE`, or `BASH` under Rust `llguidance` grammar masks.
4. Contract, grounding, and safety gates verify the output against `State.known`.
5. If required evidence or arguments are missing, the engine abstains with a named reason.

## The body

Heads attach to organs. Organs own jobs end to end and are built from organelles. See [The Body](../body/index.md) for the full map and [Heads](../body/heads.md) and [Organs and organelles](../body/organs.md) for the directory.

## Runtime

The serving path runs the Brain, Senses, and Voice and Hands locally on CPU and RAM. The HTTP API, the MCP server, and the UI call the same engine through `ToolCtl`. The reference pages list the environment variables, CLI commands, and API endpoints.
describe the exact surfaces and configuration.

## Boundaries

The model reads what it can retrieve. Retrieval misses become abstentions, not
guesses. [Limits](limits.md) describes the operational boundaries.
