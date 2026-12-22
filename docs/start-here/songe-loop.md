<!-- hand written -->

# Runtime Learning and the Songe Sleep Cycle

REBAR separates **zero-retrain runtime memory** (always on, immediate) from **opt-in offline personal head adaptation** (`songe`, explicit and gated).

## 1. Zero-Retrain Runtime Memory (Default)

Core model weights remain frozen during normal operation. System specificity grows through structured runtime stores read on every turn:

- **Structured records & facts**: Typed SQLite records with provenance and required-field validation.
- **Learned aliases**: User-taught terms and entity mappings applied before routing and retrieval.
- **Accepted repairs**: Exact-match phrasing repairs cached in `learned_repairs.json` (capped at 200 entries) and replayed through the same validation gates on subsequent turns.

Runtime memory updates take effect immediately on the next turn without retraining or restarting the server.

## 2. Opt-in `songe` Offline Sleep-Cycle Trainer

For workloads that benefit from adapting a personal head to workspace-specific phrasing and concepts, REBAR provides an opt-in offline trainer at `training/songe_sleep_cycle.py`.

```mermaid
flowchart LR
    LOG[Captured Interactions] --> SCRUB[Secret Scrubbing<br/>Strip credentials & PII]
    SCRUB --> MIX[REM Anchor Rehearsal<br/>Mix personal data + base anchors]
    MIX --> TRAIN[Personal Head Training<br/>Frozen ModernBERT-base]
    TRAIN --> VETO{Dual-Veto Gate<br/>Personal Moments + Base Battery}
    VETO -->|Both Pass| PROMOTE[Atomic Pointer Promotion]
    VETO -->|Either Fails| ROLLBACK[Automatic Rollback<br/>Keep Incumbent]
```

### Safety Mechanisms

| Mechanism | Purpose |
|---|---|
| **Secret scrubbing** | Strips API keys, tokens, passwords, and credential-shaped strings before any interaction enters the training set. |
| **REM anchor rehearsal** | Interleaves base anchor examples with personal workspace examples to prevent catastrophic forgetting on general queries. |
| **Dual-veto rollback** | A candidate personal head is promoted only if it passes **both** (1) net improvement on workspace moments and (2) zero regression on the fixed base paraphrase/verification battery. Failure on either gate vetoes promotion and retains the incumbent. |

### Running & Inspecting

```bash
# Inspect captured interactions
.venv/bin/python -m core_py.capture report

# Export accepted repairs as JSONL
.venv/bin/python -m core_py.capture export out.jsonl

# Run opt-in offline sleep-cycle personal head training
.venv/bin/python training/songe_sleep_cycle.py --help
```

## Boundaries

- **No silent online weight updates**: Live turns never mutate neural weights.
- **Frozen backbone**: `ModernBERT-base` weights stay fixed; `songe` adapts only the lightweight personal head.
- **Reversible**: Every promotion writes an atomic pointer and retains the previous artifact for instant rollback.
