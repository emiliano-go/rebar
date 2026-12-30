"""Going on from the loops already done in a chat. The head says what the message does with them
(meaning.NEXT) and which step it goes on from; code does it, on the very entry that step holds: by
its key, not by its name. Nothing is guessed: what does not fit is None, and the loop goes on.

Changing or taking away waits for a yes, as everywhere.
"""
from __future__ import annotations

from typing import Any

from core_py import attest
from core_py import voice_lines as voice
from organ.graph import act, meaning
from organ.graph.chat_graph import Step
from organ.graph.understand import Request, Tool

SURE = 0.6
FIGURES = ("sum", "count", "average", "highest", "lowest", "difference")


def read(model: Any, text: str, steps: list[Step]) -> tuple[str, Step | None, float]:
    """(what it does, the step it goes on from, how sure)."""
    lines = [s.line for s in steps]
    said = meaning.after(text, lines)
    label, sure = meaning.choose(model, "next", said)
    if label in ("new", "react", "work"):
        return label, None, sure
    scores = model.scores([said] * len(lines), [meaning.from_step(x) for x in lines])
    return label, steps[int(scores.argmax())], sure


def _now(ctl: Any, step: Step) -> dict | None:
    """The entry as it stands now, by its key."""
    return next((r for r in ctl._read(step.store) or [] if str(r.get("id")) == step.key), None)


def undo(ctl: Any, step: Step, tool: Tool, text: str) -> act.Reply | None:
    row = _now(ctl, step)
    say = lambda key, **slots: voice.say(None, key, _extra=(text,), **slots)
    if step.did == "create":
        if row is None:
            return act.Reply(say("act.gone"), "done")
        shown = act._shown(row, tool)
        return act.Reply(say("act.confirm_delete", kind=tool.name, what=shown), "confirm",
                         act.Pending("delete", tool.name, record=row, shown=shown))
    if step.did == "edit" and row is not None and step.before:
        back = {k: step.before[k] for k in tool.fields if k in step.before and step.before[k] != row.get(k)}
        return _edit(row, back, tool, say) if back else None
    return None


def change(ctl: Any, step: Step, tool: Tool, text: str, request: Request) -> act.Reply | None:
    """`request`: the message read for this step's own store. Only what differs is a change."""
    row = _now(ctl, step)
    if row is None or step.did not in ("create", "edit"):
        return None
    fields, unread = act.typed(request, tool)
    new = {k: v for k, v in fields.items() if k != act.main_field(tool) and v != row.get(k)}
    if unread or not new:
        return None
    return _edit(row, new, tool, lambda key, **slots: voice.say(None, key, _extra=(text,), **slots))


def _edit(row: dict, new: dict, tool: Tool, say) -> act.Reply:
    return act.Reply(say("act.confirm_edit", what=act._shown(row, tool), changes=act._changes(new, tool)), "confirm",
                     act.Pending("edit", tool.name, new, row, act._shown({**row, **new}, tool)))


def entries(steps: list[Step]) -> tuple[str, list[dict]]:
    """The entries a figure is wanted over: those the last step found, or the run of entries of one
    store saved up to now. Another store's are never mixed in."""
    if not steps:
        return "", []
    if steps[-1].rows:
        return steps[-1].store, list(steps[-1].rows)
    store, rows = steps[-1].store, []
    for step in reversed(steps):
        if step.store != store or not store or step.did == "query":
            break
        if step.after:
            rows.append(step.after)
    return store, rows[::-1]


def work(steps: list[Step], tool: Tool, text: str, figure: str) -> act.Reply | None:
    """One figure over the entries of the steps before. Each number is one of theirs."""
    rows = entries(steps)[1]
    column = next((n for n, k in tool.fields.items() if k.split("@")[0] in ("money", "number")), "")
    rows = [r for r in rows if r.get(column) not in (None, "")] if column else []
    if len(rows) < 2 or figure not in FIGURES:
        return None
    say = lambda key, **slots: voice.say(None, key, _extra=(text,), **slots)
    amounts = [float(r[column]) for r in rows]
    items = voice.join_words([act._shown(r, tool) for r in rows[:act.SHOWN]])
    attest.counted(str(r.get("id")) for r in rows)
    if figure == "count":
        told = say("act.count", count=len(rows), kind=tool.name, items=items)
    elif figure in ("highest", "lowest"):
        best = (max if figure == "highest" else min)(amounts)
        told = say("act.list", kind=tool.name, items=voice.join_words([act._shown(r, tool) for r, a in zip(rows, amounts) if a == best]))
    elif figure == "average":
        attest.average(amounts)
        told = say("act.average", kind=tool.name, value=voice.number(round(sum(amounts) / len(amounts), 2)), count=len(amounts))
    elif figure == "difference":
        if len(amounts) != 2:
            return None         # between which two?
        big, small = sorted(amounts, reverse=True)
        attest.work([attest.spelled(big), attest.spelled(small), "-"])
        told = say("act.difference", kind=tool.name, value=voice.number(round(big - small, 2)), one=voice.number(big), other=voice.number(small))
    else:
        attest.total(amounts)
        told = say("act.total", kind=tool.name, total=voice.number(round(sum(amounts), 2)), count=len(amounts), items=items)
    return act.Reply(told, "done", computed=True, shown=rows)
