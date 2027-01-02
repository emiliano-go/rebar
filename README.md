# REBAR

**A local-first Mixture-of-Organs AI model that runs on CPU and RAM.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-10AC84?style=for-the-badge)](https://github.com/emiliano-go/rebar/blob/master/LICENSE)

REBAR is a local, CPU-native AI model built on a **Mixture-of-Organs** architecture instead of a single monolithic LLM. It starts as a blank slate with structured memory, connects to external tools exclusively through MCP, and wakes only the specialist organs needed for each turn.

## What REBAR Does

- **Grounded Answers & Research:** retrieves evidence from files, records, images, databases, and the web, and refuses cleanly when evidence is missing.
- **Coding & Self-Repair:** localizes symbols across repos, writes surgical patches, runs tests, and rolls back automatically on regressions.
- **Exact Math, Logic & Business Analysis:** solves algebra, formal logic constraints, financial tables, and ledgers deterministically with auditable outputs.
- **Multimodal & Private:** reads documents, charts, handwriting, audio, and 3D meshes locally on CPU and RAM — zero GPU required.
- **Learns Your Workflow:** adapts to per-user preferences and corrections on CPU without drifting the core model.

## High-Level Architecture

- **Mixture of Organs:** deterministic organelles + 14 tiny CPU-native specialist support NNs
- **Shared Graph-JEPA:** `<1M` parameter graph encoder over live turn state
- **Append-Only `CompactTurnGraph`:** transactional commit/rewind memory with zero quadratic context blowup
- **Graph-Bound Writer (CQ3):** pure-Rust CPU inference under Lean 4 verified scope & grammar masks
- **Single Transactional Loop:** zero silent fallbacks; verify, commit, or rewind
- **MCP-Only External Tools:** blank-slate runtime tool learning

## Quickstart

REBAR requires Python 3.11+, `uv`, and Rust `cargo`.

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
make install    # bootstraps Python env + builds native Rust runtime
make doctor     # verifies environment and model artifacts
make serve      # starts http://127.0.0.1:8791/v1 (OpenAI-compatible)
```

Connect **Concrete (`dsh-rebar`)**, OpenAI SDK, Aider, Continue, Cursor, or OpenWebUI using [docs/setup/external-harnesses.md](docs/setup/external-harnesses.md).

## Documentation

- [Overview](https://rebar.emiliano-go.com/): what REBAR is and what it does
- [Installation](https://rebar.emiliano-go.com/start-here/installation/): install, verify, and run locally
- [Components](https://rebar.emiliano-go.com/components/): dedicated pages for every organ, head, and support NN
- [Architecture](https://rebar.emiliano-go.com/architecture/): interactive architecture map and deep-dive
- [External Harnesses](https://rebar.emiliano-go.com/setup/external-harnesses/): Concrete, OpenAI SDK, and IDE setup

## License

MIT
