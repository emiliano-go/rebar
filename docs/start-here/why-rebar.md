<!-- hand written -->

# Why REBAR

REBAR (Retrieval-Extractive Bidirectional Abstaining Reader) separates **storage**, **retrieval**, **discriminative verification**, and **constrained synthesis** into distinct, auditable components. Instead of loading a corpus into an opaque generative context window, REBAR keeps documents on disk, retrieves exact spans in Rust, verifies claims deterministically, and constrains any generated output to grounded tokens.

## Architectural Decisions

### 1. Frozen `ModernBERT-base` 4-Head Core in Zero-PyTorch Rust

- **Design**: Production serving runs a frozen `ModernBERT-base` 4-head discriminative core inside `decoder-rs` using Cactus CQ2/CQ3/CQ4 quantized kernels.
- **Footprint**: `64.8 MiB` (CQ3) or `51.6 MiB` (CQ2-QAT) with zero PyTorch runtime dependency.
- **Verification**: Quantization and kernel performance bounds are formally proved in Lean 4 (`proofs/RebarCqPerformance.lean`).
- **Tradeoff**: Optimized for low-latency batch-1 CPU serving on consumer hardware rather than high-batch datacenter GPU throughput.

### 2. 5th Head: Pointer-Copy Generative Head v2 with `AllowedNumTrie`

- **Design**: When natural-language synthesis is needed, a `6.17 MiB` Cross-Attention + Pointer-Copy Generative Head v2 generates directly from retrieved evidence with KV-caching (`84 ms` GPU / `152 ms` CPU).
- **Faithfulness**: Achieves `p_copy = 0.9875` on factual spans. Numeric tokens are constrained at decode time by `AllowedNumTrie`, yielding `0.00%` numeric hallucination.
- **Tradeoff**: Cannot invent ungrounded numbers or extrapolate beyond retrieved evidence; abstains when evidence is missing.

### 3. Out-of-Core `organ-rs` Retrieval + Deterministic Guards

- **Design**: Documents stay on disk in `organ-rs` multi-channel archives (BM25, exact, field, date, byte-trigram channels fused via RRF). A BM25 prefilter runs before neural scoring (`12.8x–15x` speedup).
- **Guards & Symbolic Calc**: Deterministic negation, year, conflict, and supersession guards run before answer assembly. Quantitative queries execute symbolic aggregation (`argmax`, `sum`, `avg`, `diff`) and cross-source counting / MMR synthesis over exact spans.
- **Tradeoff**: Retrieval misses become abstentions rather than plausible guesses; every answer carries provenance.

### 4. Compact Visual Organ (`SigLIP 2` + Spatial Grid + Verify-First OCR)

- **Design**: Visual understanding uses Apache-2.0 `SigLIP 2` quantized to `25 MB` (CQ2) or `37 MB` (CQ3), achieving `96.2%–100%` zero-shot accuracy on 26 Wikimedia images at `33.9 ms` median latency.
- **Spatial & Text**: Pairs a `240 KB` multi-concept bank, a `0 MB` `left`/`center`/`right` spatial grid, and verify-first Tesseract OCR with foreground-aware preprocessing.
- **Tradeoff**: Avoids multi-gigabyte VLM weights while covering classification, spatial queries, and document/receipt OCR locally.

### 5. Zero-Retrain Runtime Memory + Opt-in `songe` Sleep Cycle

- **Design**: Taught aliases, accepted repairs, and structured records take effect immediately as runtime data with fixed core weights.
- **Offline Adaptation**: When explicitly enabled, `training/songe_sleep_cycle.py` trains a personal head offline with secret scrubbing, REM anchor rehearsal (to prevent catastrophic forgetting), and dual-veto rollback.
- **Tradeoff**: No silent background weight drift; every promotion is gated and reversible.

## Summary Comparison

| Dimension | Typical Cloud LLM | REBAR |
|---|---|---|
| Serving runtime | Multi-GB GPU weights / PyTorch | Zero-PyTorch Rust (`decoder-rs` + `organ-rs`), CPU-first |
| Core footprint | Gigabytes | `51.6 MiB` (CQ2-QAT) / `64.8 MiB` (CQ3) + `6.17 MiB` 5th Head |
| Numeric hallucination | Non-zero | `0.00%` (enforced by `AllowedNumTrie` + symbolic calc) |
| Corpus handling | Stuffed into context window | Out-of-core `organ-rs` archive (`12.8x–15x` BM25 prefilter) |
| Missing evidence | Fluent guess | Named abstention reason |
| Visual inspection | Multi-GB VLM | `25 MB`–`37 MB` `SigLIP 2` + `0 MB` spatial grid + Tesseract OCR |
