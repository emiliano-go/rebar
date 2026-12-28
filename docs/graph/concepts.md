<!-- description: The vocabulary of the graph architecture: heads, organs, the turn loop and evidence. What each part does in the code today. -->

# Concepts

**Four ideas. One rule: nothing runs unless code accepted it.**

## Heads

A head is a model component that proposes. Each head has a fixed output type,
and code rejects anything outside it. The interfaces are in
`organ/graph/heads.py`.

| Head | Interface | What it may return | Status |
|---|---|---|---|
| Input head (planner) | `InputHead.plan` | a `PlanDelta` | planned, no trained model |
| Decision head | `DecisionHead.decide` | a `Decision` with one action | planned, no trained model |
| Output head (composer) | `OutputHead.compose` | checked segments, never text | planned, no trained model |
| Visual head | `VisualHead.perceive` | a list of `Percept` | planned; an OCR adapter exists |

The decision head picks one action from a closed set: `call`, `continue`,
`repair`, `clarify`, `abstain` or `finish`. Its loop depth must be between 1
and 4.

```python
from organ.graph.heads import Decision, GraphView, HeadError, check_decision

view = GraphView(turn_id="t1", request="What is the invoice total?",
                 steps_left=0, reads_left=0)
try:
    check_decision(Decision("call"), view)
except HeadError as exc:
    print(exc.reason, exc.message)
print(check_decision(Decision("finish"), view).action)
```

Budgets belong to code. `check_decision` refuses `call`, `continue` and
`repair` with `budget_exhausted` when no steps or no reads are left. `finish`
is still allowed. `check_plan` refuses a plan written for another turn
(`wrong_turn`) and a node that names a tool that was not offered
(`unoffered_tool`).

### The trunk

`model/looped/trunk.py` holds the shared network the heads would sit on. It is
a prelude, a core block that runs `loops` times, and a coda. It has four
outputs: next-token logits, a pointer over earlier positions, an action vector
and a loop-depth vector. Nothing in it is trained yet.

```python
import torch
from model.looped.trunk import LoopedTrunk, TrunkConfig

torch.manual_seed(0)
model = LoopedTrunk(TrunkConfig())
out = model(torch.randint(0, 259, (1, 5)), loops=2)
print(tuple(out.logits.shape), tuple(out.pointer.shape),
      tuple(out.action.shape), tuple(out.depth.shape))
```

The shapes are batch by sequence by vocabulary for logits, batch by sequence
by sequence for the pointer, batch by six actions, and batch by the maximum
loop count.

## Organs

An organ is code that does one job. There are two kinds in this layer.

- **Operations** are tools the executor can call. Each one is registered in a
  `Catalogue` with a parameter schema and an access mode, `read` or `write`.
  Its return value is checked before the executor uses it. See
  [Integrating a tool source](integrating-a-tool-source.md).
- **Internal organs** live in `organ/internal/`. They have no tool surface.
  They help the planner's inputs and outputs keep their shape.

| Module | What it does | Main type |
|---|---|---|
| `ledger.py` | Append-only record of session state across turns, with stale marking and conflict detection | `Ledger` |
| `pending.py` | Holds a tool call that is missing required arguments, one argument at a time | `PendingCalls` |
| `normalize.py` | Coerces a raw string to a schema type, or says why it cannot | `Normalized` |
| `mentions.py` | Finds typed spans in plain text: money, dates, times, paths, ids, numbers, URLs and quoted strings | `Mention` |

The ledger never deletes an entry. Invalidating an entity marks its tool-result
entries stale and keeps them in history. A turn number can never go backwards.

```python
from organ.internal.ledger import Ledger
from organ.internal.normalize import normalize
from organ.internal.pending import PendingCalls

led = Ledger()
led.record(1, "invoice_total", {"value": 120, "unit": "EUR"}, "tool_result",
           "search_invoices#s1", entity="inv-7")
print(led.current("invoice_total", "inv-7")["value"])
led.invalidate("inv-7", 2, "invoice re-issued")
print(led.current("invoice_total", "inv-7"))

print(normalize("twenty-one", {"type": "integer"}).value)
print(normalize("maybe", {"type": "boolean"}).reason)

pending = PendingCalls()
pid = pending.open("send_note", {
    "type": "object",
    "properties": {"to": {"type": "string"}, "subject": {"type": "string"}},
    "required": ["to", "subject"],
}, {"to": "team-inbox"}, turn=1)
print(pending.missing(pid))
pending.supply(pid, "subject", "Invoice", turn=2)
print(pending.ready(pid))
```

`normalize` never raises for bad input. It returns `done` with a value, or
`failed` with a reason such as `not_boolean`. It does not guess a value that the
input does not contain.

The mention scanner returns spans that always satisfy
`text == source[start:end]`. Longer matches win, and matches never overlap.

```python
from organ.internal.mentions import scan

for m in scan("Pay 1,200 EUR for INV-42"):
    print(m.kind, m.text, m.start, m.end)
```

## The graph

A turn is a sequence of plan deltas. Each delta adds nodes to a graph of planned
calls. For each delta the executor:

1. checks the whole delta before any node runs,
2. orders the nodes by dependency,
3. runs each node through its own checks,
4. stores the evidence each result returns, and
5. returns one `Observation` per node.

A later node can read a value from an earlier observation through an
`ObservationRef`. The value comes from the observation, not from text the
planner wrote. Budgets cap the whole turn. They are enforced by code, not by a
head.

## Evidence

Every organ result that carries evidence is written to the `EvidenceStore`.
The store is append-only, and reads return copies. For each item it:

- assigns an id in order: `ev_1`, `ev_2` and so on,
- keeps a SHA-256 digest of the value's canonical JSON,
- records the producer and an optional `source`, such as a URI, page and box,
- requires parents for a `derived` item, and checks that each parent exists.

Items have a kind (`text`, `record`, `number`, `collection`, `image`,
`derived`) and a status (`raw`, `extracted`, `derived`, `verified`,
`contested`). Items the executor stores are `raw`. The visual adapter stores
`extracted` items. The answer checker refuses `contested` items.

```python
from organ.graph.store import EvidenceStore

store = EvidenceStore()
a = store.add("number", {"value": 120, "unit": "EUR"}, "invoice_reader",
              source={"uri": "invoice.pdf", "page": 1})
b = store.add("derived", {"value": 2, "unit": "EUR"}, "calc", parents=(a,))
print(a, b, store.get(b)["parents"])
print(len(store.get(a)["digest"]))
```
