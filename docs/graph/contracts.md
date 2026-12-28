<!-- description: Field reference for the graph contracts: PlanDelta, TaskNode, ObservationRef and Observation. The rules each constructor enforces, and which fields the executor does not act on yet. -->

# Contracts

**Every plan and every result is a typed object before the executor sees it.**

The contracts are frozen dataclasses in `organ/graph/contracts.py`. Each one has
a `to_dict()` method and a `from_dict()` class method. `from_dict()` rejects
unknown keys and missing required keys, and it raises `ContractError` with a
`reason` code. A failed check never produces a partly built object.

```python
from organ.graph.contracts import ObservationRef, Observation, PlanDelta, TaskNode
from organ.graph.errors import ContractError

search = TaskNode(id="n1", operation="search_docs", arguments={"query": "invoice total"})
read = TaskNode(
    id="n2",
    operation="read_doc",
    arguments={},
    inputs={"doc_id": ObservationRef("n1", ("hits", "0", "id"))},
    depends_on=("n1",),
)
delta = PlanDelta(turn_id="t1", planner_step=0, add_nodes=(search, read))
print(delta.outcome, delta.schema)
print(delta.to_dict()["add_nodes"][1]["inputs"])

try:
    TaskNode(id="n3", operation="read_doc", arguments={},
             inputs={"doc_id": ObservationRef("n1")})
except ContractError as exc:
    print(exc.reason)

obs = Observation(node_id="n1", call_id="call_1", status="missing", reason="no_hits")
print(obs.to_dict())
```

## PlanDelta

One planner turn: new nodes, plus an optional terminal outcome.

| Field | Type | Required | Default | Rule |
|---|---|---|---|---|
| `turn_id` | string | yes | none | non-empty |
| `planner_step` | integer | yes | none | 0 or more |
| `add_nodes` | tuple of `TaskNode` | yes | none | node ids must be unique within the delta |
| `terminal` | boolean | no | `False` | |
| `terminal_node_ids` | tuple of strings | no | `()` | needs `terminal=True` |
| `outcome` | string | no | `"continue"` | one of `continue`, `complete`, `partial`, `clarify`, `abstain` |
| `clarification` | string or null | no | `None` | required and non-empty when `outcome` is `clarify` |
| `schema` | string | no | `"rebar-plan-delta-v1"` | must equal that value |

## TaskNode

One planned operation in the graph.

| Field | Type | Required | Default | Rule |
|---|---|---|---|---|
| `id` | string | yes | none | non-empty |
| `operation` | string | yes | none | non-empty; must name a catalogue operation when run |
| `arguments` | object | yes | none | must be JSON-compatible |
| `inputs` | map of string to `ObservationRef` | no | `{}` | each referenced node must also appear in `depends_on` |
| `depends_on` | tuple of strings | no | `()` | a node cannot depend on itself |
| `required` | boolean | no | `True` | |
| `access` | string | no | `"read"` | `read` or `write`; must match the operation's access |
| `idempotency_key` | string or null | no | `None` | non-empty when given; required for a write to run |

Two rules come from the constructor and are checked before anything else:

- `undeclared_input` means an input points at a node that is not in
  `depends_on`.
- `self_dependency` means the node lists its own id in `depends_on`.

## ObservationRef

A pointer to a value inside an earlier node's observation.

| Field | Type | Required | Default | Rule |
|---|---|---|---|---|
| `node_id` | string | yes | none | non-empty |
| `path` | tuple of strings | no | `()` | each segment is a dict key, or a digit string used as a list index |

A path that does not exist at run time makes the node `missing` with reason
`input_path_missing`. See the [executor](executor.md).

## Observation

The result of running one node. The executor creates these. Organs do not.

| Field | Type | Required | Default | Rule |
|---|---|---|---|---|
| `node_id` | string | yes | none | non-empty |
| `call_id` | string | yes | none | non-empty; the executor sets it as `call_N` |
| `status` | string | yes | none | one of `done`, `missing`, `ambiguous`, `failed`, `blocked` |
| `value` | any JSON value | no | `None` | must be JSON-compatible |
| `evidence_ids` | tuple of strings | no | `()` | ids returned by the evidence store |
| `reason` | string | no | `""` | must be empty when `status` is `done`, and non-empty otherwise |
| `producer` | string | no | `""` | the operation's producer label |
| `latency_ms` | integer | no | `0` | 0 or more |

## Fields the executor does not act on yet

`PlanDelta.terminal`, `PlanDelta.terminal_node_ids`, `PlanDelta.outcome`,
`PlanDelta.clarification` and `TaskNode.required` are stored and validated. The
executor does not read them. Stop rules and clarification handling are not
wired into the executor yet.

## Reason codes in this layer

Two kinds of `reason` appear in this layer, and they mean different things.

- `GraphError.reason` is raised as an exception. It says why a whole delta or
  object was refused. Examples: `wrong_type`, `empty_value`, `self_dependency`,
  `undeclared_input`, `invalid_outcome`.
- `Observation.reason` is set on a node that did not finish. It says why the
  node did not run to `done`. The full list is on the [executor](executor.md)
  page.
