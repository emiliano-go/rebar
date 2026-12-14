# Task guides

Four things people do with this most days. Every shape below is copied from a real turn, so the answer you get is the answer written here.

## Record something

Say what it is and, if you care about the amount, the amount.

```
> add 2 milk to my shopping list
{ "status": "done", "tool": "shopping", "action": "create",
  "record": { "id": "s1", "qty": 2, "item": "milk" } }
```

Saying it again is not a duplicate. The record is addressed by its noun, so a second `add 3 eggs` after a plain `add eggs` returns the same `s1` with the quantity replaced. That is deliberate: a list with two milk rows is a list you cannot total.

Do not name the archive. `add milk` is enough; naming the tool as well only makes the sentence longer.

## Change or remove it

Both wait for you, and neither writes on the first turn.

```
> change the eggs to 6
{ "status": "pending_confirm", "tool": "shopping", "action": "edit",
  "record": { "id": "s1", "item": "eggs", "qty": 3 } }

> remove the eggs from my shopping list
{ "status": "pending_confirm", "tool": "shopping", "action": "delete",
  "record": { "id": "s1", "item": "eggs", "qty": 3 } }
```

The `record` shown is the row as it stands now, so you can see what your yes would change. Answer `confirm` to go ahead, `no` to drop it, or say something else entirely and the pending change is abandoned in favour of the new sentence.

Confirmation exists only where a row would change or vanish. Creating asks nothing, because a wrong new row costs one delete while a wrong overwrite costs the thing that was there.

## Ask what you have

```
> how many milk do i have
{ "status": "done", "tool": "shopping", "action": "query",
  "records": [ { "id": "s1", "qty": 2, "item": "milk" } ] }
```

An empty list is a real answer: the tool exists and holds nothing matching. If you get an abstain instead, read the reason before rephrasing.

## When it abstains

Two abstains that look alike mean different things.

- `nonexistent` with a tool named: the question was understood and there is nothing there. Asking again will not help; recording it will.
- `no_tool`: the words did not name anything it knows. This is the one worth rephrasing, and worth telling me about if the phrase is one you use often.

[reasons.md](../reference/reasons.md) has the full list.

## Plan turns: several actions in one sentence

Record plans chain actions in one turn: clauses joined by "then" or "after that" execute as one plan (`tools/plan_layer.py`), and conditionals (`if ... then ...`) are resolved against current state **before** the confirmation gate, so you confirm the resolved plan, not a tree of maybes. A plan can be paused, continued, and cancelled by name in follow-up turns; pronoun-like references inside a plan bind to the plan's own earlier clauses first.

## Pronouns across turns

A question-shaped turn is remembered as the session subject, so a bare pronoun binds to it: after "who won the world cup in 2022?", "search the web for it" means the question. Creates never inherit the session subject (a bare "add it" must name its item or abstain `no_subject`), and question-shaped turns themselves are never rewritten by resolution. The binding is deliberately narrow: it is the last question, in this session, on this controller. There is no topic memory beyond it.

## Exports: taking a list out as a file

List answers from database and record queries offer a spreadsheet download: say yes (or use the download button in the chat UI) and both CSV and XLSX are generated under `exports/`; "download the last list as csv" regenerates on demand. Downloads are served basename-only (see [Integrating a harness](../setup/harness-integration.md)), and the offer is part of the answer envelope (`message.ui` affordances), so API and MCP callers see the same choice programmatically.
## Math and figures: what computes, what refuses

There is no calculator mode in rebar, and pure arithmetic is refused on purpose:

| You ask | What happens |
|---|---|
| `what is 17 plus 26` | Abstains: "arithmetic is not something the archive can do; it needs a calculator tool". The archive quotes; it does not compute. (Measured failure behind the rule: the what-is path once answered a sums question by quoting an unrelated textbook phrase containing the word "plus".) |
| `how much did I spend in total` | Answered by the engine: money fields sum over your expense records, always computed for money queries, with the group counts stated. |
| `how much did everyone pay in total` (documents) | Answered over retrieved spans with addends listed, or refused when only one amount is found (a one-item total is more likely a missed document than a total). |
| `which client had the most revenue in Q3` (connected database) | Answered by deterministic SQL aggregates over manifest-declared roles, read-only. |
| `when does the warranty expire` | Duration-plus-date arithmetic near the anchored span, inputs shown. |

Every figure rebar states can be rechecked: answers carry the rows or spans they rest on, and `POST /v1/rebar/verify` repeats the arithmetic from those rows (shapes: sum, count, min, max, group) without trusting the answer. A receipt that cannot be repeated is reported unverified, never fine. If your harness offers a calculator or code-execution tool, pure expressions belong there: rebar's abstention names that boundary instead of quoting a textbook at you.
