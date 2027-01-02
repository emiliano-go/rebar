# REBAR

**A local-first Mixture-of-Organs AI model that runs on CPU and RAM.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-10AC84?style=for-the-badge)](https://github.com/emiliano-go/rebar/blob/master/LICENSE)

REBAR is a local, CPU-native AI **model** built on a **Mixture-of-Organs** architecture rather than a single monolithic LLM. It does not store world knowledge in one giant weight matrix. It starts as a blank slate with only its structured memory, connects to external capabilities exclusively through MCP, and wakes only the small specialist organs needed for each turn.

## Core Principles

1. **Deterministic code first.** Arithmetic, calendars, formats, and schema checks run in exact code.
2. **Small specialist neural networks inside one loop.** Learned heads handle ambiguity, routing, extraction, and grounded writing; everything runs through `organ/graph/big_loop.py` with no silent fallbacks.
3. **Blank slate, MCP-only tools.** External tools (files, records, code, databases, calendars, bash, web) connect through MCP and are learned from their tool descriptions at runtime.
4. **Provenance by construction.** Every emitted name, number, date, and citation comes from a live node in `TurnGraph`. Reverted or missing nodes are blocked by a Lean 4 verified scope mask (`proofs/RebarLoop.lean`, `proofs/RebarWriter.lean`).

## How a Turn Runs

1. **Inject context.** Active per-user preferences and prior turns (`State.past`) join the append-only `TurnGraph`.
2. **Plan and gather.** `big_loop` runs specialist moves (documents, vision, HTR, web, memory, MCP tools) and scores the `TurnGraph` state with a shared Graph-JEPA encoder (`<1M` params) to decide what is ready and what is missing.
3. **Write and verify.** The Graph-Bound Writer emits fixed grammar/glue tokens and live `TurnGraph` node IDs under a mode-specific Rust grammar mask (`ANSWER`, `COMPUTE`, `CODE`, `BASH`). Unit checks (`attest`, deterministic math/SQL, no-network Python sandbox, or `safe_bash`) verify the output.
4. **Commit or rewind.** Passing results commit to `TurnGraph` with full parent lineage. Failures append an error node, rewind the KV-cache, and run another loop round or return a named abstention.

## Architecture

- **Big Loop (`organ/graph/big_loop.py`, `organ/graph/turn_graph.py`):** Git-like append-only commit graph (`request`, `call`, `evidence`, `value`, `miss`, `change`, `reply`) with transactional staging and rollback.
- **Shared Graph-JEPA (`organ/graph/jepa_organs.py`):** One `<1M` graph encoder over `State.known` powering loop readiness, move scoring, multi-hop web stopping, memory relations, and role-accurate tool binding.
- **Graph-Bound Writer (`organ/graph/jepa_writer.py`, `decoder-rs/`):** Pure-Rust CQ3/CQ4 GQA decoder with `llguidance`-style grammar and live-node scope bitmasks.
- **Specialist Organs (`organ/`, `model/`, `organ-rs/`, `encoder-rs/`, `htr-rs/`):** Dense retrieval (`embedder`, `me5`), reranking (`ranker`), extractive reading (`reader`), claim NLI (`claim_nli`), object detection (`dfine`, `owlv2`), vision tower (`vision_tower`), handwriting recognition (`trocr`), and deterministic business/math/calendar organelles.
- **Per-User Learning (`organ/graph/user_profile.py`):** Injects user preferences and aliases into `TurnGraph` and adapts tiny per-user linear heads on CPU (`<30 KB` delta, zero backbone drift) when corrected.

## Quickstart

REBAR requires Python 3.11 or newer and `uv`.

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
make install    # bootstraps Python env + builds decoder-rs and organ-rs
make doctor     # verifies Python, Rust, and model artifacts
make serve      # starts http://127.0.0.1:8791/v1 (OpenAI-compatible)
```

Connect **Concrete (`dsh-rebar`)**, OpenAI SDK, Aider, Continue, or OpenWebUI using [docs/setup/external-harnesses.md](docs/setup/external-harnesses.md).

Send a chat turn:

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "rebar", "messages": [{"role": "user", "content": "What was the Q3 cloud spend?"}]}' \
  http://127.0.0.1:8791/v1/chat/completions
```

## Documentation

- [Overview](https://rebar.emiliano-go.com/): what REBAR is and how it works
- [Quickstart](https://rebar.emiliano-go.com/start-here/quickstart/): install, run, and connect MCP tools
- [The Body](https://rebar.emiliano-go.com/body/): heads, organs, and organelles
- [Architecture](https://rebar.emiliano-go.com/architecture/): `TurnGraph`, `big_loop`, Graph-JEPA, and the Graph-Bound Writer
- [Reference](https://rebar.emiliano-go.com/reference/): API, CLI, settings, environment, and proofs
- [Contributing](https://rebar.emiliano-go.com/contributing/): development, tests, and releases

## License

MIT
