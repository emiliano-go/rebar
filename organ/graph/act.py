"""Act on a typed request through the engine's own guarded writes.

Looking up and totalling run at once. Adding, changing and removing are prepared here and run
only after the person says yes. Values are the person's words; code types them or asks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from core_py import voice_lines as voice
from core_py.shared_words import _vocabulary, possessive_tail
from organ.internal.think import _words
from organ.internal.timex import read_when
from organ.graph.understand import Request, Tool

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_YES = re.compile(r"^\s*(yes|y|yep|yeah|ok|okay|sure|do it|confirm)[\s.!]*$", re.I)
_NO = re.compile(r"^\s*(no|n|nope|cancel|stop|don't|dont)[\s.!]*$", re.I)


@dataclass
class Pending:
    action: str
    tool: str
    fields: dict[str, Any] = field(default_factory=dict)
    record: dict[str, Any] | None = None


@dataclass
class Reply:
    text: str
    status: str
    pending: Pending | None = None


def answer_to(text: str) -> bool | None:
    """True for yes, False for no, None for anything else."""
    return True if _YES.match(text) else False if _NO.match(text) else None


def main_field(tool: Tool) -> str:
    return next((n for n in ("title", "item") if n in tool.fields), "")


def typed(request: Request, tool: Tool) -> tuple[dict[str, Any], str]:
    """(fields ready to store, name of the first value that could not be read)."""
    out: dict[str, Any] = {}
    for name, value in request.values.items():
        kind = tool.fields[name].split("@")[0]
        if kind in ("money", "number"):
            found = _NUMBER.search(value)
            if not found:
                return out, name
            number = float(found.group().replace(",", "."))
            out[name] = int(number) if number.is_integer() else number
        elif kind in ("date", "time"):
            if name not in request.when:
                return out, name
            out[name] = request.when[name]
        else:
            out[name] = value
    return out, ""


def _shown(record: dict[str, Any], tool: Tool) -> str:
    return ", ".join(str(record[n]) for n in tool.fields if record.get(n) not in (None, ""))


def _matching(records: list[dict[str, Any]], wanted: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in records
            if all(str(v).lower() in str(r.get(k, "")).lower() for k, v in wanted.items())]


def _bare(fields: dict[str, Any], tool: Tool) -> bool:
    """An expense with no amount, a fact with no value."""
    kinds = {n: k for n, k in tool.fields.items() if k in ("money", "value")}
    return bool(kinds) and not any(n in fields for n in kinds)


def named_in(records: list[dict[str, Any]], tool: Tool, text: str) -> list[dict[str, Any]]:
    """The records whose own name is in the words, by word stems: "my dogs name" names "dog"."""
    name, said = main_field(tool), _words(text)
    return [r for r in records if (own := _words(str(r.get(name) or ""))) and own <= said]


def _asked_about(records: list, request: Request, tool: Tool, wanted: dict, spec: dict | None = None) -> list:
    """Narrowed by the day read from the words; none when they ask about a thing no record mentions."""
    for name, day in request.when.items():
        if tool.fields.get(name) == "date":
            last = request.until.get(name, day)[:10]
            records = [r for r in records if day[:10] <= str(r.get(name) or "")[:10] <= last]
    if wanted:
        return records
    known = {tool.name, tool.name.rstrip("s"), *tool.fields, *_vocabulary(spec)}
    subject = possessive_tail(request.text)
    if not subject or subject in known or read_when(subject, datetime.now().astimezone()).day:
        return records
    return [r for r in records if subject.rstrip("s") in " ".join(map(str, r.values())).lower()]


def act(ctl: Any, request: Request, tool: Tool, save: bool = False) -> Reply:
    """`save`: the message is known to state something new, so it is added at once. Changing or
    removing what is there always waits for a yes."""
    say = lambda key, **slots: voice.say(None, key, _extra=(request.text,), **slots)
    if request.ask:
        return Reply(say("act.unsure", kind=tool.name), "ask")
    fields, bad = typed(request, tool)
    if bad and request.choices.get(bad):
        return Reply(say("act.which_time", said=request.values[bad],
                         items=voice.join_words_or(list(request.choices[bad]))), "ask")
    if bad:
        return Reply(say("act.unreadable", what=bad, said=request.values[bad]), "ask")
    name = main_field(tool)
    if request.action == "create":
        if name and name not in fields:
            return Reply(say("act.what", kind=tool.name), "ask")
        if save and _bare(fields, tool):       # what the record is for was not read: not ours to save
            return Reply(say("act.unsure", kind=tool.name), "unsure")
        if save and fields:
            ctl.do_create(tool.name, fields)
            return Reply(say("act.saved", kind=tool.name, what=_shown(fields, tool)), "done")
        return Reply(say("act.confirm_add", kind=tool.name, what=_shown(fields, tool)), "confirm",
                     Pending("create", tool.name, fields))
    wanted = {name: fields[name]} if name in fields else {}
    held = ctl._read(tool.name)
    found = _matching(held, wanted) or named_in(held, tool, request.text)
    if found and not wanted and (named := named_in(found, tool, request.text)):
        found = named
        wanted = {name: named[0][name]}
    if request.action in ("query", "total"):
        found = _asked_about(found, request, tool, wanted, (getattr(ctl, "tools", None) or {}).get(tool.name))
    if request.action in ("query", "total"):
        if not found:        # a read that found nothing: another organ may have it
            return Reply(say("act.none", kind=tool.name), "missing")
        if request.action == "total":
            column = next(n for n, k in tool.fields.items()
                          if k.split("@")[0] in ("money", "number"))
            total = sum(float(r.get(column) or 0) for r in found)
            return Reply(say("act.total", kind=tool.name, total=voice.number(total),
                             count=len(found)), "done")
        return Reply(say("act.list", kind=tool.name,
                         items=voice.join_words([_shown(r, tool) for r in found[:12]])), "done")
    if not wanted:
        return Reply(say("act.what", kind=tool.name), "ask")
    if not found:
        return Reply(say("act.none", kind=tool.name), "done")
    if len(found) > 1:
        return Reply(say("act.which", items=voice.join_words([_shown(r, tool)
                                                              for r in found[:5]])), "ask")
    if request.action == "delete":
        return Reply(say("act.confirm_delete", kind=tool.name, what=_shown(found[0], tool)),
                     "confirm", Pending("delete", tool.name, record=found[0]))
    changes = {k: v for k, v in fields.items() if k != name}
    if not changes:
        return Reply(say("act.what_change", what=_shown(found[0], tool)), "ask")
    return Reply(say("act.confirm_edit", what=_shown(found[0], tool),
                     changes=voice.join_words([f"{k} {v}" for k, v in changes.items()])),
                 "confirm", Pending("edit", tool.name, changes, found[0]))


def apply(ctl: Any, pending: Pending) -> Reply:
    """Run a change the person has just agreed to."""
    say = lambda key: voice.say(None, key, _extra=(pending.tool, pending.action))
    if pending.action == "create":
        ctl.do_create(pending.tool, dict(pending.fields))
    elif pending.action == "edit":
        if ctl.do_edit(pending.tool, pending.record, dict(pending.fields)) is None:
            return Reply(say("act.gone"), "done")
    elif not ctl.do_delete(pending.tool, pending.record):
        return Reply(say("act.gone"), "done")
    return Reply(say("act.done"), "done")
