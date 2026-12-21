# Prototypes - super-gap BFCL arguments/live/schema/parallel

Research-only code, CPU only, no product code. Everything scores through the
official `bfcl_eval` 2025.6.11 checker on the official BFCL v3 rows.

| file | what it is |
|---|---|
| `run_gap.py` | paired harness driver: runs one official category with a stack of research layers over the real Rebar harness and writes per-row results (`--layers merge,coerce,prune,snap,fallback,collapse,propose,transport,canon,vote,diag_count`) |
| `compare.py` | paired McNemar comparison of two arm files on the same row ids |
| `canon.py` | schema-mined value canonicalizers (date, time, SI units, currency, city-state, math expression) |
| `canon_probe.py` | measures each canonicalizer's precision on official gold alternatives |
| `transport_probe.py` | pure-rule typed-mention transport planner for parallel, scored by the official checker (no model) |
| `arm-*.json` | saved arm results referenced by `../../findings/2026-12/super-gap-bfcl-args-live/measurements.md` |

The harness work directory is per-process (`bo.WORK` is keyed by pid), so arms
can run concurrently without corrupting each other.

`diag_count` is an error-analysis instrument, not a method: it forces the call
count to the gold count to bound how much of the loss count planning could
recover.
