# Tiers of inference

REBAR answers in tiers. Tier 0 is the engine: deterministic code over the
owner's records, with no model involved. Tier 1 is the 150M neural stack:
the frozen ModernBERT 4-head core, the pointer-copy 5th head, the
FunctionPlanner and the organ pipeline. The process reports the tier it is
running; the architecture itself is described in [The model](model.md).

## The ladder

| tier | what answers | needs |
|---|---|---|
| 0 | the engine alone | nothing beyond Python |
| 1 | the engine, then the 150M neural stack | the CQ core and pointer-copy weights, served by `decoder-rs` (torch only in the offline reference) |

Tier 0 is the default. The neural stack is enabled per deployment and its
health is reported by `GET /healthz` and `GET /v1/rebar/cost` from the
process state, not from a unit file: a checkpoint that is named and a
checkpoint that is loaded are different states, and only the second can
answer anything.

## What each tier is for

| tier | answers |
|---|---|
| 0 | commands, records, arithmetic, dates, files and refusals the rules can read |
| 1 | tool/action planning over the registry, schema-conditioned calls, value completion and synthesis over verified spans |

The 150M stack never becomes an authority: a generated answer is only
adopted through the copy gate and the contract, and a refusal the engine
gives stays a refusal unless a gated proposal replays successfully.

## Memory

The engine runs in tens of megabytes. The neural stack adds the CQ-quantized
ModernBERT core, the 5th head and the vision encoder, all served from
`decoder-rs` with no PyTorch import in the serving process. Exact figures
for a given build are reported by the process's own `/healthz` (`rss_mb`)
rather than copied into this page.

## Reporting against the live process

`GET /v1/rebar/cost` reports turns split by the path that answered them:
model turns against engine turns, in bytes and wall time, with the tier the
process is in. A decoder proposal that is discarded has no cost category of
its own; it shows as a family that asked for the model with a zero in
`adopted`.
