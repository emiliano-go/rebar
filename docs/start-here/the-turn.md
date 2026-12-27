# What a turn is

A turn is one sentence in and one answer out. Nothing is queued. Nothing is retried in the background. Nothing is written that the answer does not already report. This page follows four real turns, pasted from a fresh workspace, and says what happened between them.

[ARCHITECTURE.md](../architecture/index.md) describes the parts a turn crosses. This page owns the trace: the shapes you can expect, and what each one means.

## A record is created

The excerpts below keep only the fields each point is about. Every record also carries a `valid_from` date (the stated start date when the user gave one). A query answer carries derived `count`, `aggregate` and `evidence` fields beside `records`.

```
> add 2 milk to my shopping list

{ "status": "done",
  "tool": "shopping",
  "action": "create",
  "record": { "id": "s1", "qty": 2, "item": "milk" } }
```

Four things happened. The words named a tool (`shopping`) and an action (`add`). They supplied the field the tool needs (`item`, `milk`) and a quantity (`qty`, `2`). The record came back with an id, because every later turn addresses it by that id.

A field that is required and absent is not guessed. The turn abstains and names what it wanted. A missing subject abstains `no_subject`; a missing required field abstains `no_value` at the required-field gate.

## A record is read back

```
> how many milk do i have

{ "status": "done",
  "tool": "shopping",
  "action": "query",
  "records": [ { "id": "s1", "qty": 2, "item": "milk" } ] }
```

The answer is the records themselves, not a sentence about them. `query` is the only action that returns `records`. An empty list is a real answer: it means the tool exists and holds nothing matching. That is different from not understanding the question.

## A question names a tool that holds nothing

```
> how much did i spend on coffee

{ "status": "abstain",
  "tool": "expenses",
  "reason": "nonexistent" }
```

This is the distinction the design spends the most effort on. The words were understood (`expenses`) and the question was answerable in principle, but no expense is recorded. The honest answer is that nothing exists. Compare it with the next shape.

## A question names nothing at all

```
> olive coil

{ "status": "abstain",
  "reason": "no_tool" }
```

No tool was named and no action was recognised. `no_tool` says the vocabulary did not cover the request. That is a fact about the words, not about your data. The two abstains are not interchangeable, and the reason field is what tells them apart.

## The five shapes

| Shape | Carries | Means |
|---|---|---|
| `done` + `create`/`edit`/`delete` | the record | The change is made. The answer is the row after the change. |
| `done` + `query` | `records` | The answer is that list, empty or not. |
| `abstain` + `reason` | the reason | Nothing was written. The reason says what stopped it. |
| `pending_confirm` | the record and an `echo` naming the pending action | An edit or a delete is waiting on your yes. Nothing is written until you answer `confirm`. |
| `plan_repair` | the plan and a `reason` | A multi step request had a step that does not hold, so it was repaired rather than run. |

A denial is its own reason, `access_denied`, and never appears as a refusal. A policy that forbids a tool must not read to you as a module that forgot how.

## Why abstaining is an answer

Treating an unknown request as a best guess moves the error from the answer to the record. Once a wrong row is written, every later query about that row inherits the mistake. Nothing in the system can tell which rows were guessed. An abstain costs you one sentence and leaves the archive true.

[reasons.md](../reference/reasons.md) lists every reason with the line of code that raises it.

## Where the neural stack enters

The engine answers first. When it abstains, the 150M stack may run: the ModernBERT core scores and selects spans, the FunctionPlanner proposes a tool and action, and the pointer-copy head fills values from the evidence. Nothing it proposes reaches a record without the contract and the [copy gate](../reference/glossary.md), and a proposal is adopted only if a replay through the same routing and write path answers. It changes the probability of an answer, never the rules for one.
