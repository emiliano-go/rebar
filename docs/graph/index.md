<!-- description: REBAR's graph architecture: typed plan contracts, a checked executor, an evidence store and checked answer segments. What exists today, what is planned, and what it does not claim. -->

# Graph architecture

**Heads propose. Code decides.**

The graph architecture is the layer between a model and its tools. A planner
head proposes a plan as typed data. The executor checks the whole plan, runs
the parts that pass, and stores every result as evidence. An answer is then
built only from that evidence, one checked segment at a time.

The model never runs a tool directly, and it never writes free text into an
answer. Each step can be checked by code, and a journal lets a run be replayed
without calling the tools again.

This is not a finished product. Read the status below before relying on any of
it.

## Status

- **In the code and tested:** plan and observation contracts, the executor with
  its budgets and reason codes, the journal and replay, the evidence store, the
  tool-schema subset, the answer segment checker, exact box relations, and four
  internal organs: a ledger, pending calls, an argument normalizer and a mention
  scanner.
- **In the code but untrained:** the looped trunk in `model/looped/trunk.py`. It
  runs and produces the expected output shapes. Its weights are random, and no
  head built on it has been trained.
- **Not wired:** no API endpoint, CLI command or product path calls this package
  yet. The tests use fake operations.
- **Planned:** the trained input and decision heads, the visual evidence head,
  the bash organ, and the public contract for third-party tool sources. Each
  page marks its planned items.

## What a checked answer means

A segment that passes the checker traces to a specific evidence item, and the
checker recomputes its text from that item. That is a claim about traceability.
It is not a claim that the evidence is correct. A wrong source produces a wrong
answer that is still traceable to that source.

The Lean proofs under `proofs/` do not cover this code. The checker is tested,
not proven.

## Pages

- [Concepts](concepts.md): heads, organs, the graph and evidence.
- [Contracts](contracts.md): `PlanDelta`, `TaskNode`, `ObservationRef` and
  `Observation`, with field tables.
- [Executor](executor.md): the checks in the order they run, and every reason
  code they can produce.
- [Answer segments](answer-segments.md): the closed set of things the composer
  may emit.
- [Integrating a tool source](integrating-a-tool-source.md): what works today,
  and the planned public contract.
- [Testing](testing.md): how to run the graph tests and what they cover.
