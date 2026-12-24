<!-- hand written; the generated pages under reference/ carry their own banner -->

# REBAR: Retrieval-Extractive Bidirectional Abstaining Reader

**Local-first, zero-PyTorch grounded reader, verifier, and personal knowledge engine.**

REBAR answers questions, verifies claims, reranks passages, and inspects images strictly against local files and structured records. Every output is backed by retrieved spans or returns a named abstention reason. Production serving runs in Rust (`decoder-rs` and `organ-rs`) on CPU with no PyTorch runtime dependency.

## System Overview

```mermaid
flowchart LR
    IN[Request: Text / Claim / Image] --> API[HTTP API / rebar-code MCP / dsh-rebar UI]
    API --> ORG[organ-rs Archive<br/>BM25 Prefilter + Multi-Channel RRF]
    API --> VIS[SigLIP 2 Visual Organ<br/>CQ2 25 MB / CQ3 37 MB + Tesseract OCR]
    ORG --> MB[ModernBERT-base 4-Head Core<br/>decoder-rs CQ2/CQ3/CQ4]
    VIS --> MB
    MB --> DET[Deterministic Guards & Symbolic Calc<br/>Negation / Year / Conflict / Supersession]
    DET --> GEN[5th Head: Pointer-Copy Generative v2<br/>6.17 MiB + AllowedNumTrie]
    GEN --> OUT[Grounded Answer + Citations or Abstention]
```

## Core Architecture at a Glance

| Component | Spec | Location |
|---|---|---|
| **4-Head Discriminative Core** | Frozen `ModernBERT-base`; `64.8 MiB` CQ3 / `51.6 MiB` CQ2-QAT; zero-PyTorch Rust `decoder-rs` with Cactus CQ2/CQ3/CQ4 kernels | `decoder-rs/`, `proofs/RebarCqPerformance.lean` |
| **5th Head (Generative)** | `6.17 MiB` Cross-Attention + Pointer-Copy Generative Head v2; `p_copy = 0.9875` on facts; `0.00%` numeric hallucination via `AllowedNumTrie`; `84 ms` GPU / `152 ms` CPU with KV-cache | `model/`, `organ/` |
| **Retrieval & Verification** | `organ-rs` multi-channel Rust archive; BM25 prefilter (`12.8x–15x` speedup); deterministic negation/year/conflict/supersession guards; symbolic aggregation (`argmax`, `sum`, `avg`, `diff`); cross-source counting and MMR synthesis | `organ-rs/`, `core_py/` |
| **Visual Organ** | Apache-2.0 `SigLIP 2` (`25 MB` CQ2 / `37 MB` CQ3, `96.2%–100%` zero-shot on 26 Wikimedia images, `33.9 ms` median); `240 KB` multi-concept bank; `0 MB` `left`/`center`/`right` spatial grid; verify-first Tesseract OCR with foreground-aware preprocessing | `organ/` |
| **Runtime Learning** | Zero-retrain runtime memory (records, aliases, repairs) + opt-in `songe` offline sleep-cycle personal head trainer with secret scrubbing, REM anchor rehearsal, and dual-veto rollback | `training/songe_sleep_cycle.py`, `core_py/` |
| **Surfaces & Tooling** | HTTP API (`/v1/chat/completions`, `/v1/rebar/*`, `/health`), `rebar-code` 1.0 MCP server, `dsh-rebar` (Concrete) UI | `tool_system/rebar_api.py`, `tool_system/rebar_mcp.py` |

## Enforced Guarantees

| Guarantee | Enforcement Mechanism | Verification |
|---|---|---|
| Zero numeric hallucination in generated answers | `AllowedNumTrie` constrains every numeric token during 5th Head decode | `0.00%` measured numeric hallucination |
| High factual copy fidelity | Cross-Attention + Pointer-Copy Generative Head v2 | `p_copy = 0.9875` on factual spans |
| Deterministic conflict, negation, and temporal safety | Negation, year, conflict, and supersession guards before synthesis | `hallucination_test.py`, `hallucination_measure_test.py` |
| Quantized kernel bounds | Formal proofs for Cactus CQ2/CQ3/CQ4 kernels | `proofs/RebarCqPerformance.lean` |
| Safe offline adaptation | Secret scrubbing, REM anchor rehearsal, dual-veto rollback | `training/songe_sleep_cycle.py`, `tests/test_songe_sleep_cycle.py` |
| Policy and argument gating | `REQ_FIELDS` validation, `mcp_client.allowed`, copy gate | `access_test.py`, `injection_test.py`, `mcp_client_test.py` |

## Navigation

- **Start Here**: [Quickstart](start-here/quickstart.md), [Why REBAR](start-here/why-rebar.md), [A turn, end to end](start-here/the-turn.md), [Runtime learning](start-here/learns-at-runtime.md), [Songe sleep cycle](start-here/songe-loop.md).
- **Setup**: [API integration](setup/api-integration.md), [Harness integration](setup/harness-integration.md) (`rebar-code` MCP and `dsh-rebar` Concrete UI), [Configuration](setup/configuration.md), [Operations](setup/operations.md).
- **Architecture**: [Architecture overview](architecture/index.md), [The model](architecture/model.md), [Organ retrieval](architecture/organ-retrieval.md), [The decoder](architecture/decoder.md), [The Rust boundary](architecture/rust-boundary.md), [Limits](architecture/limits.md).
- **The Body**: [The body](body/index.md), [Heads](body/heads.md), [Organs and organelles](body/organs.md), [What counts as a win](body/policy.md).
- **Reference**: [Reference index](reference/index.md), [HTTP API](reference/api.md), [CLI](reference/cli.md), [Environment variables](reference/env.md), [Abstain reasons](reference/reasons.md).
