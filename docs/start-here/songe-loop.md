<!-- description: The optional Songe offline sleep cycle: how captured turns become a personal head, and the safety gates that decide whether it ships. -->

# Songe sleep cycle

Songe is the opt-in offline loop for personal adaptation. Normal runtime
learning needs no training: records, documents, names, and repairs take effect
as data. Songe is for the case where a personal head should adapt to the way
your workspace asks things.

## The loop

```mermaid
flowchart LR
    LOG[Captured interactions] --> SCRUB[Secret scrubbing]
    SCRUB --> MIX[REM anchor rehearsal]
    MIX --> TRAIN[Personal head training]
    TRAIN --> VETO{Dual-veto gate}
    VETO -->|Both pass| PROMOTE[Atomic promotion]
    VETO -->|Either fails| ROLLBACK[Keep incumbent]
```

1. **Capture.** Failed decode and abstention cases are recorded when capture is
   enabled.
2. **Scrub.** Credentials, API keys, tokens, and password-shaped strings are
   removed before any captured text enters training.
3. **Rehearse.** Personal examples are mixed with fixed base anchor examples so
   the personal head does not forget the general behavior.
4. **Train.** A lightweight personal head trains against the frozen backbone.
5. **Veto.** Promotion requires both a net improvement on the workspace moments
   and zero regression on the fixed base battery. Failure keeps the incumbent.

## Running it

```bash
# Inspect captured interactions
.venv/bin/python -m core_py.capture report

# Export accepted repairs as JSONL
.venv/bin/python -m core_py.capture export out.jsonl

# Run the offline sleep cycle
.venv/bin/python training/songe_sleep_cycle.py --help
```

## Boundaries

- Live turns never mutate neural weights.
- The base backbone stays frozen; Songe adapts the personal head.
- Every promotion writes an atomic pointer and keeps the previous artifact for
  rollback.
- Songe is off unless you run it. Runtime learning does not depend on it.

See [Runtime learning](learns-at-runtime.md) for the default path.
