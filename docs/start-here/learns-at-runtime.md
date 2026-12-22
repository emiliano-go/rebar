<!-- hand written -->

# What "Learns at Runtime" Means

REBAR separates **frozen serving weights** from **mutable runtime state**. Core neural weights (`ModernBERT-base` 4-head discriminative core, 5th Head pointer-copy generator, and `SigLIP 2` visual organ) do not take gradient steps during live turns. Instead, workspace specificity accumulates in inspectable, reversible runtime stores read on every turn, with an optional offline `songe` sleep-cycle trainer for personal head adaptation.

## Design Split

| Property | Frozen Core Weights | Runtime Memory Stores | Opt-in `songe` Sleep Cycle |
|---|---|---|---|
| Updated on live turns? | Never | Yes (immediate, next turn) | Never (offline only) |
| Inspectable & citable? | No (fixed parameters) | Yes (SQLite / JSON / `organ-rs`) | Versioned personal head artifact |
| Reversible? | N/A | Instant delete / forget | Dual-veto rollback + atomic pointer |
| Security boundary | Static binary | Confirm-gated writes; no secrets | Secret scrubbing before training |

## Runtime Stores (Zero-Retrain)

| Store | Backing Files | Trigger | Serving Effect |
|---|---|---|---|
| Taught names & phrasing | `learn.json`, `phrasing.json` | User confirmation | Applied before routing and retrieval |
| Learned repairs | `learned_repairs.json` (cap: 200) | Replay passes all gates | Exact-match phrasing bypasses decode |
| Label verdicts | `label_verdicts.json` | User yes/no verdict | Read on subsequent queries |
| Filing routines | `routines.json` | 3 consistent filings + promotion | Guides routing (180-day expiry) |
| Structured records & documents | SQLite `rebar.db`, `organ-rs` archive | Confirm-gated writes / ingest | Primary source of truth for answers |

## Opt-in Offline Adaptation (`songe`)

When explicitly enabled, `training/songe_sleep_cycle.py` trains a lightweight personal head against the frozen `ModernBERT-base` backbone:

1. **Secret scrubbing**: Strips credentials, API keys, and tokens from captured logs.
2. **REM anchor rehearsal**: Mixes personal workspace examples with base anchor examples to prevent catastrophic forgetting.
3. **Dual-veto gate**: Promotes only if the candidate improves workspace moments AND holds zero regression on the base battery; otherwise rolls back automatically.

See [Songe Sleep Cycle](songe-loop.md) for pipeline details and commands.

## Boundaries

- **No silent online weight drift**: Live conversations never train or mutate neural weights.
- **Inspectable provenance**: Every answer value is traceable to a record, document span, or user utterance.
- **Specificity, not generalisation**: Runtime memory makes REBAR more precise on your workspace data without changing its base reasoning boundaries.
