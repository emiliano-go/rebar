<!-- description: How the executor checks and runs a plan delta: the whole-delta checks, the per-node checks, every reason code, budgets, the transient retry, and the journal with replay. -->

# Executor

**It checks the whole plan before it runs any of it.**

`organ/graph/executor.py` runs plan deltas against a `Catalogue` of operations.
One `Executor` serves one user turn. It keeps the observations, the evidence
store, the confirmed write keys and the counters for that turn.

## Setting up

An operation has a name, a parameter schema, an access mode and a function. The
function takes the arguments as a dict and returns an `OrganResult`.

```python
from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.errors import GraphError
from organ.graph.executor import Catalogue, Executor, Operation, OrganResult
from organ.graph.store import EvidenceStore

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
}
MAIL_SCHEMA = {"type": "object", "properties": {"to": {"type": "string"}}}


def search_docs(args):
    return OrganResult(
        "done",
        value={"hits": [{"id": "d1"}]},
        evidence=(("record", {"hits": 1}, {"tool": "search_docs"}),),
    )


def send_mail(args):
    return OrganResult("done", value={"sent": True})


ops = Catalogue([
    Operation("search_docs", SEARCH_SCHEMA, "read", search_docs, producer="docs_tool"),
    Operation("send_mail", MAIL_SCHEMA, "write", send_mail, producer="mail_tool"),
])
store = EvidenceStore()
ex = Executor(ops, store)

# 1. A read node runs and its evidence is stored.
delta = PlanDelta(turn_id="t1", planner_step=0, add_nodes=(
    TaskNode(id="n1", operation="search_docs", arguments={"query": "invoice total"}),
))
(obs,) = ex.execute(delta)
print(obs.status, obs.evidence_ids, obs.producer)

# 2. A write node without a confirmed idempotency key is blocked, not run.
mail = PlanDelta(turn_id="t2", planner_step=1, add_nodes=(
    TaskNode(id="w1", operation="send_mail", arguments={"to": "team-inbox"},
             access="write", idempotency_key="mail-1"),
))
(obs,) = ex.execute(mail)
print(obs.status, obs.reason)

# 3. Argument schema violations fail the node.
bad = PlanDelta(turn_id="t3", planner_step=2, add_nodes=(
    TaskNode(id="n2", operation="search_docs", arguments={"query": 42}),
))
(obs,) = ex.execute(bad)
print(obs.status, obs.reason)

# 4. Whole-delta checks raise before any node runs.
try:
    ex.execute(PlanDelta(turn_id="t4", planner_step=3, add_nodes=(
        TaskNode(id="n9", operation="no_such_tool", arguments={}),
    )))
except GraphError as exc:
    print(exc.reason)
```

Catalogue construction is strict. It rejects duplicate names, an access mode
other than `read` or `write`, a non-callable `invoke`, and any schema outside
the supported subset. The subset is defined in `organ/graph/schema.py`. Its
keywords are `type`, `properties`, `required`, `items`, `enum`, `description`,
`default`, `additionalProperties` and `title`.

Note that `default`, `title` and `description` are accepted but not applied.
An object schema with no `properties`, `required` or `additionalProperties` key
is not checked for unknown properties.

## Checks on the whole delta

These run first, in this order. If any of them fails, a `GraphError` is raised,
no node runs, and the planner step counter does not advance.

| Reason | Raised when |
|---|---|
| `unknown_operation` | a node names an operation that is not in the catalogue |
| `access_mismatch` | a node's `access` differs from the operation's access |
| `duplicate_node_id` | a node id was already used in an earlier delta of this turn |
| `unknown_dependency` | `depends_on` names a node that is neither in this delta nor earlier |
| `dependency_cycle` | the nodes of this delta depend on each other in a loop |
| `too_many_operations` | the delta uses more distinct operations than the limit |
| `fanout_exceeded` | one operation appears in the delta more times than the limit |
| `write_fanout` | one write operation appears more than once in the delta |
| `planner_budget` | the planner step limit has already been reached |
| `read_budget` | the reads in this delta would take the turn over its read limit |

## Checks on each node

Nodes run in dependency order. The earliest ready node in the delta runs first.
Each node gets an `Observation`. The `reason` field of that observation is set
when the status is not `done`.

| Status | Reason | Meaning |
|---|---|---|
| `blocked` | `dependency_not_done` | a node it depends on is missing, blocked or failed |
| `failed` | `argument_conflict` | the same argument name is set both directly and through `inputs` |
| `missing` | `input_path_missing` | an `ObservationRef` path does not exist in the observation |
| `failed` | a schema reason | the arguments do not match the parameter schema (see below) |
| `blocked` | `needs_confirmation` | a write node has no idempotency key in the confirmed set |
| `blocked` | `duplicate_write` | a write with this idempotency key already ran in this executor |
| `blocked` | `repeated_call` | a read with the same operation and arguments already ran in this executor |
| `failed` | `organ_exception` | the operation raised. The error is logged and counted in `exception_count` |
| `failed` | `invalid_result` | the operation returned something that is not a valid `OrganResult`, or the store refused its evidence |
| any | any organ reason | the operation returned that status and reason itself |

The schema reasons come from `organ/graph/schema.py`. They are `wrong_type`,
`not_in_enum`, `missing_required` and `unknown_property`. The schema is checked
when the catalogue is built, so an unsupported schema cannot reach a node at
run time.

A read that returns `failed` with `transient=True` is called once more. A write
is never retried.

A write runs only when its `idempotency_key` is in the `confirmed` set passed to
the executor. Each key runs at most once per executor.

An organ's `OrganResult` is checked before use. A `done` result must have an
empty reason. Any other status must have a reason. The `kind` of each evidence
item must be one of the store's kinds, and it may not be `derived`. Its value
and source must be JSON-compatible. Anything else is `invalid_result`.

## Budgets

The defaults are in `Budgets` in `organ/graph/executor.py`. The code enforces
them. A head cannot change them.

| Field | Default | Limits |
|---|---|---|
| `max_distinct_operations_per_delta` | 3 | distinct operations in one delta |
| `max_fanout` | 16 | nodes of one operation in one delta |
| `max_planner_steps` | 8 | accepted deltas per turn |
| `max_read_calls` | 16 | planned read nodes per turn |

The read budget counts planned read nodes. It is checked when a delta is
accepted, not when each call is made.

## Journal and replay

Pass a `Journal` to the executor and it records one entry per `execute` call.
Each entry holds the delta, every organ call that was made (its operation,
arguments and outcome), and the observations. Calls that were blocked before
invocation are not recorded.

Replay builds a new catalogue. Each operation answers from the recorded calls,
matched by operation name and canonical arguments, in the order they were
recorded. Each recorded call is used once. A call with no recorded answer raises
`ReplayMiss` with reason `replay_miss`, and that error is never caught by the
executor.

```python
from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.executor import Catalogue, Executor, Operation, OrganResult
from organ.graph.journal import Journal, replay_catalogue
from organ.graph.store import EvidenceStore

SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
calls = []


def search_docs(args):
    calls.append(args)
    return OrganResult("done", value={"hits": [{"id": "d1"}]},
                       evidence=(("record", {"hits": 1}, {"tool": "search_docs"}),))


ops = Catalogue([Operation("search_docs", SCHEMA, "read", search_docs)])
journal = Journal()
delta = PlanDelta(turn_id="t1", planner_step=0, add_nodes=(
    TaskNode(id="n1", operation="search_docs", arguments={"query": "invoice"}),
))
live = Executor(ops, EvidenceStore(), journal=journal)
first = live.execute(delta)
print("live organ calls:", len(calls), "records:", len(journal))

# Replay answers from the journal; the organ is not invoked again.
replayed = Executor(replay_catalogue(journal, ops), EvidenceStore())
second = replayed.execute(delta)
print("organ calls after replay:", len(calls))
print("same status and value:", first[0].status == second[0].status
      and first[0].value == second[0].value)
print("journal lines:", len(journal.to_jsonl().splitlines()))
```

`Journal.to_jsonl()` writes one canonical JSON record per line.
`Journal.from_jsonl()` reads it back and rejects malformed records with
`invalid_journal`.
