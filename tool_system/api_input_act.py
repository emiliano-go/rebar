"""Record requests, read by the input head.

Messages it reads as unrelated to the records go on to the rest of the pipeline untouched.
"""
from __future__ import annotations

import functools
import re
from typing import Any

import conversation_state
from api_input_shadow import loaded
from api_text import extract_user_text
from organ.graph import act, fact_statement, understand

_PENDING: dict[tuple[str, str], act.Pending] = {}
_LAST: dict[tuple[str, str], tuple[str, str]] = {}      # (store, name) last written in each chat: what "it" is


ACTIONS = {"change": understand.CHANGES, "ask": ("query", "total"), "compute": ("query", "total")}     # what a message of that kind can want


_THEIRS = re.compile(r"\b(?:his|her|their|its)\s+|^and\s+(?=how|when|where|what)", re.I)


@functools.lru_cache(maxsize=512)
def _named(earlier: str) -> tuple[tuple[str, str], ...]:
    """(store, name) of what an earlier message named. Read once, not on every later turn."""
    model, tools = loaded()
    return tuple((got.tool, name) for got in understand.understand_all(model, earlier, tools)
                 if got.tool != understand.NONE and (name := got.values.get("title") or got.values.get("item")))


def handle(messages: list[dict[str, Any]], ctl: Any, user: str, chat: str,
           trace: Any, answer_only: bool = False, kind: str = "", sure: float = 0.0) -> dict[str, str] | None:
    """`answer_only`: take just the yes or no to something this head asked about."""
    users = [extract_user_text([m]) or "" for m in messages if m.get("role") == "user"]
    text, key = users[-1], (user, chat)
    waiting = _PENDING.pop(key, None)
    if waiting is not None:
        agreed = act.answer_to(text)
        if agreed is not None:
            reply = act.apply(ctl, waiting) if agreed else None
            if agreed and not waiting.records:      # many removed: nothing left for "it" to mean
                _wrote(key, waiting.tool, {**(waiting.record or {}), **waiting.fields})
            trace.decision("input_head", "confirm", "apply" if agreed else "drop")
            return {"text": reply.text if reply else act.voice.say(None, "act.dropped"),
                    "status": "applied" if agreed else "declined",
                    **({"tool": waiting.tool, **_did(waiting.action, waiting.fields or {
                        k: v for k, v in (waiting.record or {}).items() if k == act.main_field({t.name: t for t in loaded()[1]}[waiting.tool])})}
                       if agreed else {})}
    if answer_only:
        if waiting is not None:  # not an answer: it is read as a request further on
            _PENDING[key] = waiting
        return None
    model, tools = loaded()
    by_name = {t.name: t for t in tools}
    recent = []  # what this chat named before, so "it" has something to point at
    for earlier in users[-5:-1]:
        recent += _named(earlier)
    held: dict[str, list] = {}      # each store read once a turn, and only if it is asked about

    def holds(tool, part):
        if tool.name not in held:
            held[tool.name] = ctl._read(tool.name) or []
        if kind in ("ask", "compute") and act.kept_with(held[tool.name], part):
            return 1.0
        return 1.0 if act.named_in(held[tool.name], tool, part) else 0.5 * act.partly_named(held[tool.name], tool, part)
    if key in _LAST and _LAST[key][0] in by_name:
        recent.append(_LAST[key])
    if kind == "change" and (waiting or key in _LAST) and not any(holds(t, text) for t in tools):
        store, name = (waiting.tool, str((waiting.record or waiting.fields).get(act.main_field(by_name[waiting.tool])) or "")) \
            if waiting and waiting.action != "delete" else _LAST.get(key, ("", ""))
        again = act.repoint(ctl, text, by_name[store], name, waiting if waiting and waiting.action != "delete" else None) if store else None
        if again:
            trace.decision("input_head", "act", "%s.edit" % store, reason="points back")
            _PENDING[key] = again.pending
            return {"text": again.text, "status": "confirm"}
    actions = ACTIONS.get(kind)
    if kind in ("ask", "compute") and key in _LAST and _THEIRS.search(text) and not any(holds(t, text) for t in tools):
        store, name = _LAST[key]        # "and her email?": whose was said just before
        reply = act.act(ctl, understand.Request(store, "query", {act.main_field(by_name[store]): name}, 1.0, _THEIRS.sub(name + "'s ", text)), by_name[store])
        trace.decision("input_head", "act", "%s.query" % store, reason="points back")
        if reply.status == "done":
            return {"text": reply.text, "status": "done"}
    requests = _facts(model, by_name, text, holds, held, ctl) if kind == "change" and sure >= understand.UNSURE else []
    requests = requests or understand.understand_all(model, text, tools, recent, actions=actions, holds=holds if actions else None)
    if requests[0].tool == understand.NONE:
        return None
    replies, statuses, read_from = [], [], []
    for request in requests:
        if request.tool == understand.NONE:
            continue
        reply = act.agenda(ctl, request, tools) if actions else None
        reply = reply or act.act(ctl, request, by_name[request.tool], save=kind == "change" and sure >= understand.UNSURE)
        trace.decision("input_head", "act", f"{request.tool}.{request.action}",
                       reason=reply.status, scores={"sure": round(request.sure, 2)})
        if kind == "compute" and reply.status == "done" and not reply.computed:
            reply.status = "missing"        # the records read back are not the figure asked for
        replies.append(reply.text)
        if reply.shown and reply.status == "done":      # "export this list" means the one just read
            ctl._remember_list({"status": "done", "action": "query", "tool": request.tool, "records": reply.shown})
        if reply.status == "done" and request.action == "create":
            _wrote(key, request.tool, request.values)
        elif reply.about:
            _LAST[key] = (request.tool, reply.about)
        # not understood here: the other organs get the words before the user is asked again
        unread = actions and (request.ask or reply.status == "unsure")
        statuses.append("unread" if unread else reply.status)
        read_from.append(request.text)
        if reply.pending is not None:  # one change at a time waits for a yes
            _PENDING[key] = reply.pending
            break
    if "done" in statuses and "unread" in statuses:     # what was saved stays; what was not followed is named
        replies = [act.voice.say(None, "act.not_followed", said=r.strip(" ,.;")) if st == "unread" else t
                   for t, st, r in zip(replies, statuses, read_from)]
    stores = {r.tool for r in requests} - {understand.NONE}
    return {"text": "\n\n".join(replies), **_outcome(statuses), "lost": any(r.lost for r in requests),
            **({"tool": stores.pop()} if len(stores) == 1 else {}),
            **(_did(requests[0].action, {**requests[0].values, **requests[0].when}) if len(requests) == 1 else {})}


def _did(action: str, args: dict[str, Any]) -> dict[str, Any]:
    """What was done and with which values, for whoever learns a routine from the turns."""
    return {"action": action, "args": args}


def _wrote(key: tuple[str, str], store: str, record: dict[str, Any]) -> None:
    if name := record.get("title") or record.get("item"):
        _LAST[key] = (store, str(name))


def _facts(model, by_name, text: str, holds, held, ctl) -> list[understand.Request]:
    """What a sentence tells about the person or somebody they know. When another store holds a
    record it names ("my gym is now 29"), the sentence is about that record."""
    tool = by_name.get("facts")
    if tool is None:
        return []
    told = fact_statement.read(text, lambda body: understand._spans(model, body, tool).get("title", ""))
    if not told or any(holds(t, text) >= 1 for t in by_name.values() if t is not tool):
        return []
    known = {str(r.get("title") or "").lower() for r in ctl._read("facts") or []}
    return [understand.Request("facts", "edit" if topic.lower() in known else "create", {"title": topic, "value": value}, 1.0, text)
            for topic, value in told]


def _outcome(statuses: list[str]) -> dict[str, Any]:
    """One status for what was said to each request. Only reads can end "missing" (act.act)."""
    if "confirm" in statuses:
        return {"status": "confirm"}
    if "ask" in statuses:
        return {"status": "ask"}
    if "done" in statuses:      # one part done, another unread: no other organ gets the done one again, so ask here
        return {"status": "ask" if "unread" in statuses else "done"}
    return {"status": "missing", "read_miss": True}


def snapshot(user: str, chat: str):
    """What is waiting in this chat now; the returned call puts it back."""
    key = (user, chat)
    held = [(table, table.get(key)) for table in (_PENDING, _LAST)]

    def restore() -> None:
        drop(user, chat)
        for table, was in held:
            if was is not None:
                table[key] = was
    return restore


def drop(user: str, chat: str) -> None:
    for table in (_PENDING, _LAST):
        table.pop((user, chat), None)
        conversation_state.bounded(table)
