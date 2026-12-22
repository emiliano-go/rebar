# The Four Layers of Context

REBAR isolates four distinct context layers, each with its own owner, lifetime, and proof standard. Separating storage, retrieval, scoring, and active working memory prevents ungrounded synthesis.

## Layer Architecture

| Layer | Responsibility | Implementation |
|---|---|---|
| **1. Persistent Source of Truth** | Immutable, versioned documents, structured SQLite records, tables, and provenance | SQLite `rebar.db`; `organ-rs` archive (`documents/<id>.v<n>.bin` + manifest) |
| **2. Organ Retrieval & Vision** | Out-of-core indexing and visual feature extraction without loading the full corpus | `organ-rs` (BM25 prefilter `12.8x–15x`, exact, field, date, byte-trigram channels + RRF); `SigLIP 2` visual organ (`25 MB` CQ2 / `37 MB` CQ3) + Tesseract OCR |
| **3. Discriminative & Guard Layer** | Passage scoring, extractive span selection, claim verification, and deterministic safety checks | Frozen `ModernBERT-base` 4-head core in `decoder-rs` (`64.8 MiB` CQ3 / `51.6 MiB` CQ2-QAT); negation, year, conflict, and supersession guards |
| **4. Active Context & Synthesis** | Bounded per-turn working set, symbolic aggregation, and constrained pointer-copy generation | Typed `ContextPackage`; symbolic calc (`argmax`, `sum`, `avg`, `diff`); 5th Head (`6.17 MiB`, `AllowedNumTrie`, `0.00%` numeric hallucination) |

## End-to-End Turn Flow

```mermaid
flowchart TD
    IN[User Query / Claim / Image] --> L4_IN[Layer 4: Policy & Hostile-Text Screen]
    L4_IN --> L2[Layer 2: organ-rs BM25 Prefilter + Multi-Channel RRF<br/>or SigLIP 2 Visual Organ + OCR]
    L2 --> L3[Layer 3: ModernBERT-base 4-Head Core in decoder-rs<br/>+ Deterministic Negation/Year/Conflict/Supersession Guards]
    L3 --> L4_OUT[Layer 4: Symbolic Calc + 5th Head Pointer-Copy v2<br/>AllowedNumTrie Constrained Decode]
    L4_OUT --> OUT[Grounded Answer + Citations or Named Abstention]
    L4_IN -.->|Record CRUD| L1[Layer 1: SQLite rebar.db + organ-rs Archive]
```

## Layer Boundary Contracts

| Boundary | Invariant | Enforced By |
|---|---|---|
| Layer 1 -> Layer 2 (Ingest) | Documents are immutable and versioned; identical bytes deduplicate by fingerprint. | `organ-rs` manifest v2 |
| Layer 2 -> Layer 3 (Retrieval) | Document-ID scopes are hard filters, never ranking hints. | `search_scoped` + consumer scope |
| Layer 3 -> Layer 4 (Verification) | Negation, year, conflict, and supersession mismatches block synthesis and trigger abstention. | Deterministic guards in `core_py/` |
| Layer 4 -> Output (Synthesis) | Numeric tokens must appear in retrieved spans or symbolic calc outputs (`0.00%` numeric hallucination). | `AllowedNumTrie` + `p_copy = 0.9875` |
| Layer 4 -> Layer 1 (Writes) | Mutations pass required-field validation, confirm gates, and before/after journaling. | `core_py/handle_exec.py` |
