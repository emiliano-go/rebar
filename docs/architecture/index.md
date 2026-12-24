# Architecture Overview

REBAR (Retrieval-Extractive Bidirectional Abstaining Reader) is a local-first grounded reading, verification, and knowledge engine. Every turn executes through explicit, auditable stages: retrieval, discriminative scoring, deterministic guards, constrained synthesis, and structured journaling.

## End-to-End Pipeline

```mermaid
flowchart TD
    REQ[Incoming Request<br/>HTTP API / rebar-code MCP / dsh-rebar UI] --> ROUTE[Deterministic Router & Policy Gate]
    ROUTE --> ORG[organ-rs Multi-Channel Archive<br/>BM25 Prefilter 12.8x-15x + RRF Fusion]
    ROUTE --> VIS[SigLIP 2 Visual Organ<br/>CQ2 25 MB / CQ3 37 MB + Spatial Grid + Tesseract OCR]
    ORG --> CORE[Frozen ModernBERT-base 4-Head Core<br/>decoder-rs Cactus CQ2/CQ3/CQ4]
    VIS --> CORE
    CORE --> GUARDS[Deterministic Guards<br/>Negation / Year / Conflict / Supersession]
    GUARDS --> SYM[Symbolic Aggregation & Synthesis<br/>argmax / sum / avg / diff + Cross-Source MMR]
    SYM --> HEAD5[5th Head: Pointer-Copy Generative v2<br/>6.17 MiB + AllowedNumTrie]
    HEAD5 --> RESP[Grounded Answer + Citations or Named Abstention]
```

## Subsystems

### 1. Discriminative Core (`decoder-rs` + `proofs/`)

- **Backbone**: Frozen `ModernBERT-base` with a 4-head discriminative architecture.
- **Quantization & Runtime**: Zero-PyTorch Rust serving in `decoder-rs` using Cactus CQ2/CQ3/CQ4 kernels (`64.8 MiB` CQ3 / `51.6 MiB` CQ2-QAT).
- **Formal Verification**: Kernel performance and quantization bounds are formally proved in Lean 4 at `proofs/RebarCqPerformance.lean`.

### 2. 5th Head: Cross-Attention + Pointer-Copy Generative Head v2

- **Footprint**: `6.17 MiB`.
- **Faithfulness**: `p_copy = 0.9875` on factual spans; `0.00%` numeric hallucination enforced at decode time via `AllowedNumTrie`.
- **Latency**: `84 ms` GPU / `152 ms` CPU with KV-cache.

### 3. Retrieval & Deterministic Verification (`organ-rs` + `core_py/`)

- **Archive**: `organ-rs` multi-channel Rust archive (BM25, exact, field, date, byte-trigram channels fused with RRF).
- **Prefilter**: BM25 prefilter delivers a `12.8x–15x` speedup before neural scoring.
- **Guards**: Deterministic negation, year, conflict, and supersession guards run prior to answer synthesis.
- **Aggregation**: Exact symbolic aggregation (`argmax`, `sum`, `avg`, `diff`) and cross-source counting / MMR synthesis over retrieved spans.

### 4. Visual Organ (`SigLIP 2` + Spatial Grid + OCR)

- **Encoder**: Apache-2.0 `SigLIP 2` quantized to `25 MB` (CQ2) or `37 MB` (CQ3), achieving `96.2%–100%` zero-shot accuracy on 26 Wikimedia images at `33.9 ms` median latency.
- **Concept Bank & Spatial Grid**: `240 KB` multi-concept bank paired with a `0 MB` `left`/`center`/`right` spatial grid.
- **OCR**: Verify-first Tesseract OCR with foreground-aware preprocessing.

### 5. Runtime Learning & `songe` Sleep Cycle

- **Runtime Memory**: Zero-retrain structured records, learned aliases, and accepted repairs take effect immediately on the next turn.
- **Offline Trainer**: Opt-in `training/songe_sleep_cycle.py` adapts a personal head offline with secret scrubbing, REM anchor rehearsal, and dual-veto rollback.

## Repository Layout

| Path | Responsibility |
|---|---|
| `decoder-rs/` | Zero-PyTorch Rust inference engine with Cactus CQ2/CQ3/CQ4 kernels |
| `organ-rs/` | Multi-channel Rust document archive and BM25 prefilter |
| `core-rs/` | Rust routing kernels |
| `proofs/` | Lean 4 formal proofs (`RebarCqPerformance.lean`) |
| `model/` | Neural architecture definitions, 5th Head pointer-copy, and loaders |
| `organ/` | Serving organ: span selection, visual organ (`SigLIP 2` + OCR), grammar FSMs, consumer |
| `core_py/` | Engine core: routing, deterministic guards, policy, hooks, capture journal |
| `calc/` | Exact decimal business arithmetic and symbolic aggregation |
| `training/` | Offline training and `songe_sleep_cycle.py` |
| `tool_system/` | HTTP API (`rebar_api.py`), `rebar-code` 1.0 MCP server (`rebar_mcp.py`), test suites |

## Surfaces & Integrations

- **HTTP API** (`tool_system/rebar_api.py`): `/v1/chat/completions`, `/v1/rebar/ask`, `/v1/rebar/verify`, `/v1/rebar/rerank`, `/v1/rebar/vision`, `/v1/rebar/capabilities`, and `/health`. See [API integration](../setup/api-integration.md).
- **`rebar-code` 1.0 MCP Server** (`tool_system/rebar_mcp.py`): JSON-RPC 2.0 over stdio for IDE and agent harnesses. See [Harness integration](../setup/harness-integration.md).
- **`dsh-rebar` (Concrete) UI**: Local workspace dashboard for records, citations, memory inspection, and visual queries.

## Deep Dives

- [The body](../body/index.md): heads, organs, organelles, and the rule for adding them.
- [The model](model.md): `ModernBERT-base` 4-head core, 5th Head pointer-copy v2, and `SigLIP 2` visual organ.
- [Organ retrieval](organ-retrieval.md): `organ-rs` archive format, channels, BM25 prefilter, and RRF fusion.
- [Decoding and serving](decoder.md): CQ, pointer-copy, vision and call-grammar ABI, and how a turn is served.
- [Schema-conditioned call decoder](schema-call-decoder.md): Pointer-Copy call generation for BFCL.
- [The Rust boundary](rust-boundary.md): Crates, FFI contracts, and freshness rules.
- [Memory and records](memory.md): Runtime memory stores, journals, and provenance.
- [Limits](limits.md): Explicit system boundaries by component.
