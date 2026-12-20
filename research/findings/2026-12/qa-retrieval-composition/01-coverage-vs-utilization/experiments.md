# Experiment plan

## Purpose

Attribute Rebar's LME errors to retrieval coverage vs reader utilization, and
decide which organ to build next.

## Design

- **Data:** LongMemEval-S dev split (500 cases) with Rebar's current retrievals; keep a held-out slice for confirmation. No test-set tuning.
- **Conditions:** (A) Rebar as-is; (B) Rebar with oracle gold sessions injected (coverage fixed at 1); (C) Rebar with oracle gold sessions summarized (coverage 1, presentation varied).
- **Metrics per case:** session recall, turn recall, complete-evidence survival, answer-value present (deterministic string/number/date match), relation/path present (manual or entailment check), EM, judge yes/no, accuracy conditional on complete evidence.
- **Controls:** same reader, prompt, and judge across A/B/C; cluster bootstrap by question type; report judge with a second judge on a 100-case sample.
- **Leakage:** gold sessions are used only for diagnosis, never for training or prompt design on test; any fix derived from the diagnosis is validated on a fresh split.

## Falsifiable predictions

1. If coverage-bound: B raises EM far more than C relative to A, and accuracy | complete evidence is high (> 0.6).
2. If utilization-bound: B leaves a large residual gap to full context, and accuracy | complete evidence stays low.

## Cheap CPU-only pre-check

Reuse the per-case retrieval dumps if present; otherwise run only the
deterministic parts (gold-session presence, answer-value string/date match)
with a small script. No model inference required for the coverage columns.

## Decision rule

Build the set-level packer (finding 02) first if coverage is binding; build the
reader-view compiler (finding 11) first if utilization is binding.
