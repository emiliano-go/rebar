<!-- description: REBAR is a CPU + RAM native Mixture of Organs AI model. It starts as a blank slate with MCP-only external tools, records facts in an append-only TurnGraph, and produces grounded output through a Graph-Bound Writer. -->

# REBAR

**REBAR is a Pure-Rust, CPU-native Graph-JEPA Mixture-of-Organs AI model that delivers Lean 4 verified, zero-hallucination reasoning with infinite context and continuous on-device learning at 180+ tok/s, without a GPU or PyTorch.**

*Zero Hallucination · Infinite Context · 180+ tok/s CPU · Zero PyTorch · Mixture-of-Organs · Shared Graph-JEPA · Lean 4 Verified Provenance · MCP-Only Tools · Continuous On-Device Learning*

REBAR is a local-first AI model built to run on everyday CPU and RAM without a GPU. Instead of cramming the world into one giant weight matrix, it pairs deterministic organelles with tiny specialist neural heads inside one transactional loop, stores every observation in an append-only graph, and generates grounded answers, code patches, and proofs through a Graph-Bound Writer — or abstains cleanly when evidence is missing.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-10AC84?style=for-the-badge)](https://github.com/emiliano-go/rebar/blob/master/LICENSE)

## Three ways in

### Get started

Install REBAR, start the local server, and run a query.

- [Quickstart](start-here/quickstart.md)
- [What REBAR is](start-here/why-rebar.md)
- [A turn, end to end](start-here/the-turn.md)

### Understand the model

Learn how the Mixture of Organs, shared `<1M` Graph-JEPA encoder, and Graph-Bound Writer work together.

- [The Body](body/index.md): heads, organs, and organelles
- [Heads](body/heads.md)
- [Organs and organelles](body/organs.md)
- [The model](architecture/model.md)

### Run and extend it

Connect the HTTP API, an MCP harness, or the UI; then read the reference for the exact surfaces.

- [Setup](setup/index.md)
- [HTTP API](reference/api.md)
- [Reference](reference/index.md)
- [Contributing](contributing/index.md)

## How a turn runs

1. **Enter the loop (`big_loop.py`).** The request enters with an append-only `TurnGraph` (`State.known`) and per-user context (`user_profile.py`).
2. **Encode with Graph-JEPA (`jepa_organs.py`).** The shared `<1M` Graph-JEPA encoder embeds the graph state for the active organs and heads.
3. **Act through organs.** Organs gather evidence from files, memory, images, or MCP-only external tools and append results to `State.known`.
4. **Write with grammar masks (`jepa_writer.py`, `decoder-rs`).** The Graph-Bound Writer emits `ANSWER`, `COMPUTE`, `CODE`, or `BASH` using `decoder-rs` CQ3/CQ4 quantization and `llguidance` grammar masks, or abstains with a named reason.

## What it produces

- **Answers (`ANSWER`)** grounded in `State.known` with source citations.
- **Computations (`COMPUTE`)** for exact arithmetic and symbolic evaluation.
- **Code and shell actions (`CODE`, `BASH`)** constrained by grammar masks and workspace policy.
- **Named abstentions** when required evidence or tool capability is missing.

The loop and writer invariants are formally verified in Lean 4 (`RebarLoop.lean`, `RebarWriter.lean`). See [limits](architecture/limits.md) for explicit system boundaries.

## The body

REBAR has three kinds of parts:

- **Heads** are learned components that attach to organs and score or select actions.
- **Organs** own a job end to end and append facts to `State.known`.
- **Organelles** are the specialized mechanisms inside an organ.

See [The Body](body/index.md) for the full map.

## Go deeper

- [Runtime learning](start-here/learns-at-runtime.md): per-user context-injection and CPU online head adaptation (`user_profile.py`).
- [Songe sleep cycle](start-here/songe-loop.md): optional offline adaptation.
- [Architecture](architecture/index.md): `big_loop.py`, `TurnGraph`, Graph-JEPA, and `decoder-rs`.
- [Reference](reference/index.md): API, CLI, settings, environment, and abstention reasons.

## Contributing and project resources

- [Contributing](contributing/index.md)
- [Testing](contributing/testing.md)
- [Changelog](https://github.com/emiliano-go/rebar/blob/master/CHANGELOG.md) · [License](https://github.com/emiliano-go/rebar/blob/master/LICENSE)
