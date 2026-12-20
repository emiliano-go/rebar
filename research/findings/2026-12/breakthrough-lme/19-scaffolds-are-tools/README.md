# Scaffolds are tools: register them with schemas and provenance

## Claim

Query-intent composition and tool calling are the same design problem at different granularities. A scaffold ("extract dates then subtract", "enumerate sessions then count", "match criteria then recommend") is a tool: it has a name, typed inputs and outputs, a precondition, a postcondition and a cost. Rebar should register scaffolds in the same registry as its record tools, let the plan IR select among them, and record provenance for every argument that fills a scaffold slot. This turns an ad-hoc intent router into a bounded action space that can be validated, priced and audited.

## Mechanism

- A registry-bounded action space is what keeps tool selection finite and the arguments checkable (sibling `tool-calling/01`).
- The schema surface is part of the interface: compact, canonical schemas and explicit validation/retry reduce interface errors (sibling `tool-calling/02`).
- Every argument needs provenance: a per-argument source label, an unresolved gate, and a state-diff verifier (sibling `tool-calling/03`; the BFCL scan reaches the same conclusion: arguments are the bottleneck, not tool choice).
- Hierarchical capability decomposition aligns subtasks to what the organs can do, with AND propagation of failure (sibling `agents-planning/01`).
- Editable plan state: an authoritative ledger plus revisions, rendering only the working set (sibling `agents-planning/02`).
- Memory as Code makes the same move for memory: codified executable layers and declarative retrieval programs instead of similarity ranking.
- Program evolution finds that intent-specific composition is the transferable pattern, improving five systems when transplanted (MAPE).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| Sibling `tool-calling` / `breakthrough-bfcl` scans | Arguments are the bottleneck: Rebar routes 97% but binds 19.5-23.2% of arguments; multi-turn is the zero third of the BFCL score. |
| Sibling `agents-planning/01` | Subtask tree aligned to organ capabilities, AND propagation; +8 to +20 pp estimated on multi-turn. |
| Sibling `agents-planning/02` | Editable plan state with authoritative ledger and working-set render; +6 to +15 pp estimated. |
| 2610.27700 Memory as Code | Codified memory layers + declarative retrieval programs: up to +15.91% relative judge accuracy with lower tokens. |
| 2611.17068 MAPE | Composition module (intent-specific extraction/computation/deliberation) transplant improves five systems; up to +12 absolute at 35% cost. |

## Recurring pattern and effect sizes

- Typed interfaces + provenance: arguments are where tool systems fail, and where scaffolds will fail too.
- Intent-specific composition: consistent positive transfer across systems.
- Registry constraints: bounded action space reduces selection errors and makes cost accounting possible.

## Contradictions and limits

- A scaffold registry adds latency and a second selection problem; if the intent router is wrong, a well-typed scaffold executes the wrong plan.
- Estimates in the sibling scans are transfers from other models, not Rebar measurements.
- Too many scaffolds recreate the near-duplicate tool problem; keep the set small and the preconditions sharp.
- Provenance bookkeeping can be heavier than the answer path it supports.

## Transfer to Rebar

**Organ:** `scaffold_registry` entries:

| Field | Example (duration) |
|---|---|
| name | `duration_between` |
| inputs | `{start: date, end: date, unit: day|week}` |
| precondition | both dates grounded in cited spans, end >= start |
| steps | plan IR: lookup, normalize_date, interval |
| postcondition | one unit, non-negative, both operands cited |
| cost | 2 reads + 1 op |
| verifier | recompute; unit check; date order |

The intent router becomes `select(scaffold)` over this registry; the plan executor runs the steps; the provenance ledger records which evidence filled each input. Scaffolds can be composed (`duration_between` after `enumerate_events`) exactly like tools.

**Expected effect:** a bounded, auditable action space for the aggregate and temporal blocks, with the verifier attached to the scaffold instead of the answer. This is the architecture that makes findings 05 and 17 executable.

**Risks:** registry maintenance; scaffold preconditions may be false when evidence is partial, so every scaffold needs an explicit `cannot_run(reason)` return instead of a guess.
