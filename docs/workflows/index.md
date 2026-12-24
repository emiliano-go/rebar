<!-- description: Common REBAR workflows: records, plans, pronouns, exports, arithmetic, business tables, and where proofs belong. -->

# Task guides

These are the common ways to use REBAR. Each example shows the answer
envelope with only the fields that matter.

## Record something

Say what it is and, if you care about the amount, the amount.

```text
> add 2 milk to my shopping list
{ "status": "done", "tool": "shopping", "action": "create",
  "record": { "id": "s1", "qty": 2, "item": "milk" } }
```

Saying it again updates the record addressed by its noun rather than creating a
duplicate row. A list with two identical rows cannot be totaled, so the noun is
the identity.

## Change or remove it

Both wait for confirmation and write nothing on the first turn.

```text
> change the eggs to 6
{ "status": "pending_confirm", "tool": "shopping", "action": "edit",
  "record": { "id": "s1", "item": "eggs", "qty": 3 } }

> remove the eggs from my shopping list
{ "status": "pending_confirm", "tool": "shopping", "action": "delete",
  "record": { "id": "s1", "item": "eggs", "qty": 3 } }
```

The record shown is the row as it stands now. Answer `confirm` to proceed or
`no` to drop it. A different sentence abandons the pending change.

## Ask what you have

```text
> how many milk do i have
{ "status": "done", "tool": "shopping", "action": "query",
  "records": [ { "id": "s1", "qty": 2, "item": "milk" } ] }
```

An empty list is a real answer: the tool exists and holds nothing matching. An
abstention means something else is missing; read its reason before rephrasing.

## When it abstains

- `nonexistent` with a tool named: the request was understood and nothing is
  recorded. Recording it is the next step.
- `no_tool`: the words did not name a known tool or action. Rephrasing may help.

[Reasons](../reference/reasons.md) lists every machine-readable reason.

## Plans: several actions in one sentence

Clauses joined by "then" or "after that" execute as one plan. Conditionals
(`if ... then ...`) resolve against current state before the confirmation gate.
A plan can be paused, continued, or cancelled by name in follow-up turns.
Pronoun-like references inside a plan bind to the plan's earlier clauses first.

## Pronouns across turns

A question-shaped turn is remembered as the session subject, so a bare pronoun
binds to it. Creates never inherit the session subject; they must name their
item or abstain. The binding is narrow: the last question in this session on
this controller. There is no topic memory beyond it.

## Exports

List answers from database and record queries can be downloaded as CSV or
XLSX under `exports/`. The offer is part of the answer envelope, so API and MCP
callers see the same choice programmatically. Downloads are served
basename-only.

## Math and figures

Plain arithmetic is computed by the calculator tool: words and symbols are one
grammar, and the expression is parsed as numbers only, never executed. Powers,
parentheses, decimals, negatives, and percentages are supported with bounded
exponent and result size. A malformed expression, division by zero, or an
exponent past the bound refuses rather than guessing.

Business arithmetic over tables lives in `calc/`. It parses the operation and
the table headers, computes exact decimal totals and ratios, and names the table
when several tables could answer. Unknown words are refusals; windows are echoed
back in the answer.

A pure value belongs to `calc/`; a proof belongs to the sibling
[rebar-math](https://github.com/emiliano-go/rebar-math) repository. Proofs are
not produced by the answer path here.

## See also

- [A turn, end to end](../start-here/the-turn.md)
- [Reasons](../reference/reasons.md)
- [Configuration](../setup/configuration.md)
