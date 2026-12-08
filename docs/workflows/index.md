# Task guides

Four things people do with this most days. Every shape below is copied from a
real turn, so the answer you get is the answer written here.

## Record something

Say what it is and, if you care about the amount, the amount.

```
> add 2 milk to my shopping list
{ "status": "done", "tool": "shopping", "action": "create",
  "record": { "id": "s1", "qty": 2, "item": "milk" } }
```

Saying it again is not a duplicate. The record is addressed by its noun, so a
second `add 3 eggs` after a plain `add eggs` returns the same `s1` with the
quantity replaced. That is deliberate: a list with two milk rows is a list you
cannot total.

Do not name the archive. `add milk` is enough; naming the tool as well only makes
the sentence longer.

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

The `record` shown is the row as it stands now, so you can see what your yes
would change. Answer `confirm` to go ahead, `no` to drop it, or say something
else entirely and the pending change is abandoned in favour of the new sentence.

Confirmation exists only where a row would change or vanish. Creating asks
nothing, because a wrong new row costs one delete while a wrong overwrite costs
the thing that was there.

## Ask what you have

```
> how many milk do i have
{ "status": "done", "tool": "shopping", "action": "query",
  "records": [ { "id": "s1", "qty": 2, "item": "milk" } ] }
```

An empty list is a real answer: the tool exists and holds nothing matching. If
you get an abstain instead, read the reason before rephrasing.

## When it abstains

Two abstains that look alike mean different things.

- `nonexistent` with a tool named: the question was understood and there is
  nothing there. Asking again will not help; recording it will.
- `no_tool`: the words did not name anything it knows. This is the one worth
  rephrasing, and worth telling me about if the phrase is one you use often.

[reasons.md](../reference/reasons.md) has the full list.
