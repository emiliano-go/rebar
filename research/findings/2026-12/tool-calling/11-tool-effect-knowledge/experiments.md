# Experiments - 11 tool-effect knowledge

## E1 (CPU-only, feasible now): effect declaration coverage for Rebar's tools
For all 33 registry tools, record `{action_class: read|write, idempotent, destructive, footprint: [record paths]}` from their handlers. Metrics: coverage (declared / total), conflicts with handler behavior (a tool that writes but is declared read), and footprint overlap between tools. Deliverable: a table plus a `footprint_test` that fails if a tool touches an undeclared path.

## E2 (CPU-only, feasible now): near-miss generator
Given a correct call and its declaration, generate one near-miss per violation class (wrong field, missing required field, stale value, wrong action, destructive without confirmation, out-of-footprint path). For 100 sampled correct calls, produce 600 near-misses and check that each violates exactly one declared rule. Metric: single-violation purity, duplicate rate. This is the data Rebar would need for effect-aware learning, and it is deterministic to build.

## E3 (harness, needs Rebar model): effect line ablation
Arms: (a) schema without effects, (b) + effect line, (c) + dry-run preview for destructive calls, (d) + near-miss negatives. Metrics: BFCL per category, destructive calls per 100 tasks, confirmations, official vs effect-aware score.
Controls: same cases/decoding, paired bootstrap, abstention regression suite.
Prediction from 2610.35981: gains concentrate on held-out task kinds and distractor tools, i.e. on `multiple` and multi-turn, not on `simple`.
