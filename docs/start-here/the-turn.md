<!-- description: What happens in one REBAR turn: routing, evidence, learned judgments, gates, and the shape of the answer. -->

# A turn, end to end

A turn is one request and one answer. REBAR routes the request, gathers
evidence, lets the learned parts judge it, and returns either a grounded answer
or a named abstention. Nothing is queued and nothing is written unless the turn
says it was written.

## The path

1. **Route.** The request is classified as a question, a claim, an image, a
   memory lookup, or a tool action. Time, referents, and workspace context are
   resolved first.
2. **Gather.** The owning organ retrieves passages, opens an image, calls a
   tool, or searches the web when local evidence is not enough.
3. **Judge.** Heads rank the evidence, select a span, check the answer type,
   verify support, and decide whether to answer.
4. **Gate.** The organ checks its contracts and safety rules. A neural proposal
   is adopted only when it is grounded and verified.
5. **Answer.** REBAR returns the copied value with its evidence, or the reason
   it abstained.

## Four answer shapes

### A record is created

```text
> add 2 milk to my shopping list

{ "status": "done",
  "tool": "shopping",
  "action": "create",
  "record": { "id": "s1", "qty": 2, "item": "milk" } }
```

The words named a tool and an action, supplied the required fields, and produced
a record with an id. A required field that is absent is not guessed; the turn
abstains and names the missing part.

### A record is read back

```text
> how many milk do i have

{ "status": "done",
  "tool": "shopping",
  "action": "query",
  "records": [ { "id": "s1", "qty": 2, "item": "milk" } ] }
```

The answer is the record list. An empty list is a real answer: the tool exists
and holds nothing matching. That is different from not understanding the
question.

### A tool exists but holds nothing

```text
> how much did i spend on coffee

{ "status": "abstain",
  "tool": "expenses",
  "reason": "nonexistent" }
```

The request was understood and the tool was found, but no matching record
exists. The abstention says that instead of returning a plausible number.

### Nothing was understood

```text
> olive coil

{ "status": "abstain",
  "reason": "no_tool" }
```

No tool and no action were recognized. `no_tool` describes the vocabulary; it
does not make a claim about your data.

## The five shapes

| Shape | Carries | Means |
|---|---|---|
| `done` + `create` / `edit` / `delete` | the record | The change is made; the answer is the row after the change. |
| `done` + `query` | `records` | The answer is that list, empty or not. |
| `abstain` + `reason` | the reason | Nothing was written; the reason says what stopped it. |
| `pending_confirm` | the record and an echo | A write is waiting for your yes. |
| `plan_repair` | the plan and a reason | A multi-step request had a step that does not hold, so it was repaired rather than run. |

A denial is its own reason, `access_denied`. A policy refusal must not read as a
module that forgot how.

## Why abstaining is an answer

Treating an unknown request as a best guess moves the error from the answer to
the record. Once a wrong row is written, every later query about that row
inherits the mistake. The archive cannot tell which rows were guessed. An
abstention costs one sentence and leaves the archive true.

[Reasons](../reference/reasons.md) lists the machine-readable reasons.

## Where the learned parts enter

The deterministic path answers first. The heads are used where a judgment needs
to be learned: ranking evidence, selecting a span, proposing a tool call, and
copying a value. A proposal reaches a record only through the contract and the
copy gate, and only when a replay through the same path answers. The heads
change the probability of an answer; the rules for an answer stay deterministic.
