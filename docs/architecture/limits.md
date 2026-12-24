<!-- hand written -->

# Limits

Explicit operational, architectural, and security boundaries of REBAR by component.

## Component Boundaries

| Component | Hard Limit | Reference |
|---|---|---|
| **Discriminative Core** | Frozen `ModernBERT-base` 4-head core (`64.8 MiB` CQ3 / `51.6 MiB` CQ2-QAT in `decoder-rs`). Optimized for batch-1 CPU serving; does not perform open-ended world reasoning. | [The model](model.md) |
| **5th Head (Generative)** | `6.17 MiB` Cross-Attention + Pointer-Copy v2 (`84 ms` GPU / `152 ms` CPU). `AllowedNumTrie` blocks any numeric token absent from retrieved spans or symbolic calc (`0.00%` numeric hallucination); cannot extrapolate ungrounded numbers. | [The model](model.md) |
| **Retrieval (`organ-rs`)** | Out-of-core multi-channel archive with BM25 prefilter (`12.8x–15x` speedup). Retrieval misses result in named abstentions rather than parametric guesses. | [Organ retrieval](organ-retrieval.md) |
| **Visual Organ** | Apache-2.0 `SigLIP 2` (`25 MB` CQ2 / `37 MB` CQ3, `33.9 ms` median) + `240 KB` concept bank + `0 MB` `left`/`center`/`right` spatial grid + verify-first Tesseract OCR. Not a general-purpose VLM; low-confidence OCR abstains. | [The model](model.md) |
| **Runtime Learning & `songe`** | Live turns never update core weights. Opt-in `training/songe_sleep_cycle.py` requires secret scrubbing, REM anchor rehearsal, and passing the dual-veto gate before promotion. | [Songe sleep cycle](../start-here/songe-loop.md) |
| **HTTP API** | Binds `127.0.0.1:8791` by default. `/health`, `/healthz`, `/.well-known/rebar`, `/v1/rebar/server`, `/ui`, and `/ui/aliases` are unauthenticated; the login/logout, OIDC, and SCIM routes authenticate themselves before the workspace gate. All other routes require Bearer auth (unless `REBAR_ALLOW_ANONYMOUS=1`). | [API integration](../setup/api-integration.md) |

## Behavioral Invariants

- **No invented values**: Required record fields must be stated by the user; numeric outputs must match retrieved spans or exact symbolic aggregation (`argmax`, `sum`, `avg`, `diff`).
- **Deterministic conflict handling**: Contradictory, negated, or superseded spans trigger deterministic guards rather than silent averaging.
- **No secret exfiltration**: Hostile document text cannot invoke privileged tools or print secrets; `songe` scrubs credentials before offline training.
- **Named abstentions**: Every failure returns a machine-readable reason code (see [Reasons reference](../reference/reasons.md)).
- **Local-first network boundary**: Nothing leaves the machine unless explicit web/research tools or external MCP servers are enabled and permitted by policy.
