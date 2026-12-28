<!-- description: How a tool becomes an operation the graph executor can call today, and the planned public contract for third-party tool sources. Only the first part exists. -->

# Integrating a tool source

**Today a tool is a Python function registered in a catalogue. The public contract is planned.**

This page covers two things. The first part describes what the code does now.
The second part describes the planned public contract. Nothing in the second
part is implemented.

## What exists today

A tool becomes an operation when you register it in a `Catalogue`. The
registration needs four things:

- a name, which the planner uses in `TaskNode.operation`,
- a parameter schema in the supported subset (see the [executor](executor.md)),
- an access mode, `read` or `write`, which the planner's node must match,
- a function that takes the arguments and returns an `OrganResult`.

The function's result is checked before the executor uses it. Its `status`
must be one of the five statuses, its `reason` must follow the rule for that
status, and its evidence must use a known kind. Anything else becomes a
`failed` observation with reason `invalid_result`. An exception becomes `failed`
with reason `organ_exception`, and the exception is logged.

```python
from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.executor import Catalogue, Executor, Operation, OrganResult
from organ.graph.store import EvidenceStore

SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "Words to search for"}},
    "required": ["query"],
}


def search_invoices(args):
    hits = [{"id": "inv-7", "total": 120}] if args["query"] == "acme" else []
    if not hits:
        return OrganResult("missing", reason="no_hits")
    return OrganResult(
        "done",
        value={"hits": hits},
        evidence=(("record", {"hits": hits}, {"tool": "search_invoices"}),),
    )


catalogue = Catalogue([
    Operation(name="search_invoices", parameters=SCHEMA, access="read",
              invoke=search_invoices, producer="invoice_tool"),
])
executor = Executor(catalogue, EvidenceStore())
(obs,) = executor.execute(PlanDelta(turn_id="t1", planner_step=0, add_nodes=(
    TaskNode(id="s1", operation="search_invoices", arguments={"query": "acme"}),
)))
print(obs.status, obs.evidence_ids, obs.producer)
```

Two rules follow from the code and matter for any tool:

- A tool's `missing` result is a finding, not a failure. The planner sees the
  status and can choose the next step. Nothing is retried for `missing`.
- A write tool does nothing until its node has an `idempotency_key` that the
  caller has confirmed. The executor does not ask a person. The caller passes
  the confirmed keys to `Executor(..., confirmed=...)`.

There is no HTTP, MCP or OpenAI-compatible adapter in this package. Wiring a
tool to a real service is the caller's job.

## Planned: the public source contract

The design calls for one documented way for any tool to plug in, with Concrete
as the reference implementation. This section is a plan. None of it exists in
the code. It is drawn from the target architecture draft, section 11.1.

**Planned ways in.** Requests that carry `tools` in the OpenAI-compatible
format, with the caller running the calls. MCP servers, run by the harness or
registered with REBAR.

**Planned declaration.** A tool would state the operation it implements (catalogue,
search, read, query or scan), whether it reads or writes, and which result
fields it guarantees. The declaration would be published as JSON Schema under the
name `rebar.source/v1`.

**Planned conformance levels.** The declared level would be checked against each
result. A result that breaks its declared level would be `failed`.

| Level | Provides | REBAR may |
|---|---|---|
| 0, generic tool | any schema | call it and quote its output as that tool's result |
| 1, citable | a stable locator and a digest | cite the result and re-read it |
| 2, complete | a total count, a `truncated` flag and a cursor | answer questions about "all" and counts |
| 3, coverage | the searched and skipped scope, and freshness | say "not found in scope" |

**Planned rules for third-party sources.** Source output is data. It cannot
change policy, budgets or permissions. Writes follow the same confirmation rules
as above. Credentials stay with the harness. Unknown fields are ignored, and a
breaking change takes a new version.

**Planned deliverables.** The JSON schemas, a short integration guide, a minimal
example server, and a conformance test kit that runs without REBAR's model
weights.
