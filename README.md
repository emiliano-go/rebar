<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/rebar-logo-dark.svg">
    <img src="docs/rebar-logo.svg" alt="REBAR" width="380" height="152">
  </picture>
</p>

<h1 align="center">REBAR — Retrieval-Extractive Bidirectional Abstaining Reader</h1>

<p align="center">
  <strong>Local-first, zero-PyTorch grounded reader, verifier, and personal knowledge engine.</strong>
</p>

<p align="center">
  <a href="https://rebar.emiliano-go.com/">
    <img src="https://img.shields.io/badge/Docs-rebar.emiliano-go.com-2C7BE5?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Documentation">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge" alt="Python">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10AC84?style=for-the-badge" alt="License">
  </a>
</p>

---

REBAR answers questions, verifies claims, reranks passages, and inspects images strictly against local files and records. Every output is grounded in retrieved spans or abstains with a named reason. Serving runs on CPU in Rust (`decoder-rs` + `organ-rs`) with zero PyTorch runtime dependency.

## Architecture

```mermaid
flowchart LR
    Q[Query / Image / Claim] --> API[HTTP API / rebar-code MCP / dsh-rebar UI]
    API --> RET[organ-rs Multi-Channel Retrieval<br/>BM25 Prefilter + RRF Fusion]
    API --> VIS[SigLIP 2 Visual Organ<br/>CQ2 25 MB / CQ3 37 MB + Tesseract OCR]
    RET --> CORE[Frozen ModernBERT-base 4-Head Core<br/>decoder-rs Cactus CQ2/CQ3/CQ4]
    VIS --> CORE
    CORE --> GUARD[Deterministic Guards & Symbolic Calc<br/>Negation / Year / Conflict / Supersession<br/>argmax / sum / avg / diff]
    GUARD --> HEAD5[5th Head: Pointer-Copy Generative v2<br/>6.17 MiB + AllowedNumTrie]
    HEAD5 --> OUT[Grounded Answer + Citations<br/>or Named Abstention]
    OUT -.-> MEM[Runtime Memory + Opt-in Songe Sleep Cycle]
```

## Core Components

| Subsystem | Implementation | Key Specs & Guarantees |
|---|---|---|
| **Discriminative Core** | Frozen `ModernBERT-base` 4-head core in zero-PyTorch Rust (`decoder-rs`) | `64.8 MiB` CQ3 / `51.6 MiB` CQ2-QAT; Cactus CQ2/CQ3/CQ4 kernels; Lean 4 formal proofs in `proofs/RebarCqPerformance.lean` |
| **5th Head (Generative)** | Cross-Attention + Pointer-Copy Generative Head v2 | `6.17 MiB`; `p_copy = 0.9875` on facts; `0.00%` numeric hallucination via `AllowedNumTrie`; `84 ms` GPU / `152 ms` CPU with KV-cache |
| **Retrieval & Verification** | `organ-rs` multi-channel Rust archive + deterministic verifier | BM25 prefilter (`12.8x–15x` speedup); negation, year, conflict, and supersession guards; symbolic aggregation (`argmax`, `sum`, `avg`, `diff`); cross-source counting and MMR synthesis |
| **Visual Organ** | Apache-2.0 `SigLIP 2` + verify-first Tesseract OCR | `25 MB` CQ2 / `37 MB` CQ3; `96.2%–100%` zero-shot on 26 Wikimedia images; `33.9 ms` median; `240 KB` multi-concept bank; `0 MB` `left`/`center`/`right` spatial grid; foreground-aware OCR preprocessing |
| **Runtime Learning** | Zero-retrain runtime memory + opt-in `songe` offline trainer | Learned aliases, repairs, and records apply immediately with fixed weights; `training/songe_sleep_cycle.py` adds secret scrubbing, REM anchor rehearsal, and dual-veto rollback |
| **Tooling & Surfaces** | HTTP API (`rebar_api.py`), `rebar-code` 1.0 MCP server, `dsh-rebar` (Concrete) UI | OpenAI-compatible `/v1/chat/completions` plus `/v1/rebar/*` endpoints; JSON-RPC 2.0 MCP server |

## Measured Benchmarks

| Metric | Measurement | Notes |
|---|---|---|
| Discriminative core footprint | `64.8 MiB` (CQ3) / `51.6 MiB` (CQ2-QAT) | Zero-PyTorch Rust `decoder-rs` with Cactus CQ2/CQ3/CQ4 kernels |
| 5th Head footprint & latency | `6.17 MiB`, `84 ms` GPU / `152 ms` CPU | KV-cached Cross-Attention + Pointer-Copy v2 |
| 5th Head faithfulness | `p_copy = 0.9875`, `0.00%` numeric hallucination | Enforced by `AllowedNumTrie` during decode |
| BM25 prefilter speedup | `12.8x–15x` | `organ-rs` multi-channel prefilter before neural scoring |
| Visual Organ (`SigLIP 2`) | `25 MB` (CQ2) / `37 MB` (CQ3), `33.9 ms` median | `96.2%–100%` zero-shot accuracy on 26 Wikimedia images |
| Visual concept bank & spatial grid | `240 KB` concept bank, `0 MB` spatial grid | `left`/`center`/`right` spatial partitioning + verify-first Tesseract OCR |
| Rust archive ingest / search (`organ-rs`) | `0.16 s` / `307 us` (11 MB); `0.68 s` / `1.1 ms` (114 MB) | Ryzen 7 5800X, CPU only |

## Quickstart

### 1. Install and Build

Requires Python 3.10+ and a Rust toolchain (`cargo`) for `organ-rs` and `decoder-rs`.

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
bash scripts/bootstrap.sh
```

### 2. Start the HTTP Server

```bash
export REBAR_API_KEY=dev-secret
.venv/bin/python tool_system/rebar_api.py
# Listening on 127.0.0.1:8791
```

### 3. Query the API

```bash
# Health check (unauthenticated)
curl -s http://127.0.0.1:8791/health

# Inspect installed capabilities and tiers
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  http://127.0.0.1:8791/v1/rebar/capabilities

# Grounded Q&A over indexed documents
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the Q3 cloud spend?", "top_k": 5}' \
  http://127.0.0.1:8791/v1/rebar/ask

# Verify a claim against retrieved evidence
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"claim": "Q3 cloud spend exceeded $12,000", "evidence": ["Q3 cloud spend was $11,450."]}' \
  http://127.0.0.1:8791/v1/rebar/verify

# Rerank candidate passages
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "database failover policy", "passages": ["Failover takes 30s.", "Lunch menu."]}' \
  http://127.0.0.1:8791/v1/rebar/rerank

# Visual inspection (SigLIP 2 + spatial grid + verify-first OCR)
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image_path": "/path/to/photo.png", "question": "What is on the left?"}' \
  http://127.0.0.1:8791/v1/rebar/vision

# OpenAI-compatible chat turn
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "rebar", "messages": [{"role": "user", "content": "how much did I spend on coffee?"}]}' \
  http://127.0.0.1:8791/v1/chat/completions
```

## HTTP Endpoints

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | No | Liveness, model status, uptime, RSS, inflight count |
| `GET` | `/v1/rebar/capabilities` | Bearer | Installed tools, active model tiers, and feature flags |
| `POST` | `/v1/chat/completions` | Bearer | OpenAI-compatible turn execution (streaming and non-streaming) |
| `POST` | `/v1/rebar/ask` | Bearer | Grounded Q&A with citations, symbolic calc, and abstention reasons |
| `POST` | `/v1/rebar/verify` | Bearer | Deterministic + neural claim verification and receipt checks |
| `POST` | `/v1/rebar/rerank` | Bearer | Multi-channel + discriminative passage reranking |
| `POST` | `/v1/rebar/vision` | Bearer | SigLIP 2 zero-shot classification, spatial grid, and verify-first OCR |

## Ecosystem & Integrations

- **`rebar-code` 1.0 MCP Server**: JSON-RPC 2.0 over stdio exposing REBAR retrieval, verification, and workspace tools to IDE and agent harnesses.
- **`dsh-rebar` (Concrete) UI**: Local dashboard and workspace interface for records, citations, memory inspection, and visual queries.
- **`songe` Offline Sleep-Cycle Trainer**: Opt-in personal head adaptation via `training/songe_sleep_cycle.py` with secret scrubbing, REM anchor rehearsal, and dual-veto rollback.
- **Lean 4 Proofs**: Formal performance and quantization bounds for Cactus CQ2/CQ3/CQ4 kernels in `proofs/RebarCqPerformance.lean`.

## Documentation

| Section | Contents |
|---|---|
| [Overview](https://rebar.emiliano-go.com/) | System guarantees, quickstart, design rationale, and `songe` learning loop |
| [Setup](https://rebar.emiliano-go.com/setup/) | Installation, API integration, harness setup (`dsh-rebar`, `rebar-code`), operations |
| [Architecture](https://rebar.emiliano-go.com/architecture/) | ModernBERT-base 4-head core, 5th Head pointer-copy, `organ-rs`, SigLIP 2 vision, Rust boundary |
| [Reference](https://rebar.emiliano-go.com/reference/) | HTTP API, CLI, environment variables, settings, tools, abstain reasons, test suites |
| [Contributing](https://rebar.emiliano-go.com/contributing/) | Development workflow, test suites, release process |

## License

MIT
