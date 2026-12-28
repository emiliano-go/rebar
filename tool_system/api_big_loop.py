"""The big loop: every chat turn goes in.

Each organ's own `handle` is a move of organ/graph/big_loop.py, cheapest and surest first, and the engine's own pipeline is the last move. What a turn writes is
staged (core_py/staging.py): later moves see it, a rolled-back step drops it, and the rest is
written when the turn ends, before the reply is sent.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core_py import staging
from organ.graph import big_loop, context
from organ.graph.big_loop import Move, Obs
from organ.graph.heads import ACTIONS
from organ.graph.judge import LearnedHead

_LOCKS: dict[str, threading.Lock] = {}
_STAGED = ("handle", "do_create", "do_edit", "do_delete", "_read", "_load")
NOT_SAVED = ("Nothing was saved: the records changed while I was working on this. "
             "Please ask again.")


class StagedCtl:
    """The controller as the loop's organs see it: its record calls run staged."""

    def __init__(self, ctl: Any) -> None:
        self.__dict__["_ctl"] = ctl

    def __getattr__(self, name: str) -> Any:
        ctl = self.__dict__["_ctl"]
        if name not in _STAGED:
            return getattr(ctl, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            # callbacks cannot cross to the engine process
            return ctl.staged_call(name, list(args), {k: v for k, v in kwargs.items() if not callable(v)})
        return call

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.__dict__["_ctl"], name, value)


class Txn:
    """One turn's staged writes: the record store's, and those of organs with their own files."""

    def __init__(self, ctl: Any, local: staging.Stage) -> None:
        self.ctl, self.local = ctl, local
        ctl.stage_open()

    def savepoint(self) -> tuple[int, int]:
        return self.ctl.stage_savepoint(), self.local.savepoint()

    def changes(self, point: tuple[int, int]) -> list:
        return list(self.ctl.stage_changes(point[0])) + self.local.changes(point[1])

    def rollback(self, point: tuple[int, int]) -> None:
        self.ctl.stage_rollback(point[0])
        self.local.rollback(point[1])

    def commit(self) -> None:
        self.ctl.stage_commit()
        self.local.commit_other()

    def discard(self) -> None:
        self.ctl.stage_discard()
        self.local.discard()


# What an organ or the engine calls its outcome. Anything not listed is never taken as done.
_STATUS = {"done": "done", "smalltalk": "done", "applied": "done", "preview": "done", "active": "done",
           "ongoing": "done", "code_status": "done", "extracted": "done", "declined": "done",
           "rolled_back": "done", "act": "done",
           "call": "ambiguous",          # a client tool call: waiting for its result
           "missing": "missing", "unresolved": "missing",
           "ambiguous": "ambiguous", "clarify": "ambiguous", "ask": "ambiguous", "confirm": "ambiguous",
           "pending": "ambiguous", "pending_confirm": "ambiguous", "plan_repair": "ambiguous",
           "conflict": "ambiguous"}


def status_of(said: Any) -> str:
    return "done" if said is None else _STATUS.get(str(said), "failed")


def _said(reply: dict | None, label: str, key: str = "text") -> Obs | None:
    """A handler's reply as an observation; None when the handler passed."""
    if reply is None:
        return None
    status = status_of(reply.get("status"))
    return Obs(status, str(reply.get(key) or ""), data={
        "tool_calls": reply.get("tool_calls"), "trace": "%s: %s" % (label, reply.get("status"))})


_QUESTION = re.compile(r"\s*(what|which|who|whom|whose|when|where|why|how)\b", re.I)
WEB_BUDGET = {"seconds": 45.0}


def web_answer(query: str) -> Obs:
    """The web finder's answer as an observation: page sentences verbatim with their source, or a
    miss. Nothing is written by a model. organ.web_research decides which finder runs."""
    from core_py.voice_lines import say
    from organ import web_research

    got = web_research.run_find_research(query, timeout_s=WEB_BUDGET["seconds"])
    data = {"trace": "Web: %s" % (got.get("reason") or got.get("status"))}
    if got.get("status") != "done":
        return Obs("missing", say({"ask": query}, "grounded.none"), data=data)
    urls = [s["url"] for s in got.get("sources", []) if s.get("url")][:3]
    return Obs("done", "\n".join([str(got["value"]), *urls]), data={**data, "sources": urls})


def _latex_obs(got: dict) -> Obs:
    """The LaTeX organ's result as an observation: what compiled, where it is, and the source."""
    lines = [got["text"], *got["produced"]]
    for path in got["produced"]:
        if path.endswith(".tex") and os.path.getsize(path) <= 4000:
            lines.append("```latex\n%s```" % Path(path).read_text(encoding="utf-8"))
    status = {"done": "done", "missing": "missing"}.get(got["status"], "failed")
    return Obs(status, "\n".join(lines), data={"trace": "LaTeX: %s" % got["status"]})


def moves(req: dict[str, Any], ctl: Any, user: str, trace: Any,
          engine: Callable[[list], dict] | None = None) -> list[Move]:
    import api_graph_assistant
    import api_graph_business
    import api_graph_math
    import api_graph_memory
    import api_graph_planner
    import api_graph_reason
    import api_graph_schedule
    import api_input_act
    from api_text import extract_user_images, extract_user_text
    from organ.graph.memory_turn import record_like, statement_of
    from organ.graph.plan import _lookup

    original = req.get("messages") or [{}]
    asked = extract_user_text(original)
    # anything but a plain message (a picture, a tool result coming back) is the engine's alone
    plain = original[-1].get("role") == "user" and not extract_user_images(original)
    chat = str(extract_user_text(original[:2]))[:80]

    def messages(part: str) -> list[dict]:
        return original if part == asked else [*original[:-1], {"role": "user", "content": part}]

    def before(part: str) -> str | None:
        return next((str(m.get("content")) for m in reversed(original[:-1]) if m.get("role") == "assistant"), None)

    def may_say(part: str) -> bool:
        # only a plain question is sure to change nothing; the parts of one lose their "?"
        return statement_of(part) is not None or not asked.rstrip().endswith("?")

    def latex(part, state):
        from organ.latex import turn as latex_turn
        if original[-1].get("role") != "user" or not latex_turn.asks(part):
            return None
        from api_core import FILE_HANDLE_RE, verified_file_handles
        uploads = os.path.join(str(ctl.data), ".uploads")
        files, refused, temporary = verified_file_handles(part, uploads)
        temporary = list(temporary)
        try:
            if refused:
                return Obs("failed", "; ".join("%s: %s" % pair for pair in refused[:3]), data={"trace": "LaTeX: refused"})
            pictures = latex_turn.pictures(extract_user_images(original), uploads)
            temporary += pictures
            paths = [path for _, path in files] + pictures
            source = None if paths else latex_turn.body(FILE_HANDLE_RE.sub("", part).strip())
            if not paths and source is None:
                return None
            from organ.latex.organ import run
            out = os.path.join(str(ctl.data), "latex", time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex())
            return _latex_obs(run(source, paths, out))
        finally:
            for path in temporary:
                try:
                    os.unlink(path)
                except OSError:
                    pass

    def confirm(part, state):
        if not api_input_act.enabled():
            return None
        return _said(api_input_act.handle(messages(part), ctl, user, chat, trace, answer_only=True), "Input head")

    def linked(part, state):
        if not api_graph_reason.enabled():
            return None
        return _said(api_graph_reason.handle(part, ctl, user, trace, linked_only=True), "Plan")

    def business(part, state):
        if not api_graph_business.enabled():
            return None
        return _said(api_graph_business.handle(part, user, ctl, before(part)), "Business")

    def planner(part, state):
        if not req.get("tools"):
            return None
        sent = messages(part) if plain else original        # a tool's result comes back as it is
        return _said(api_graph_planner.handle({**req, "messages": sent}, trace, always=True), "Planner", "content")

    def math(part, state):
        return _said(api_graph_math.handle(part, user), "Math") if api_graph_math.enabled() else None

    def reason(part, state):
        return _said(api_graph_reason.handle(part, ctl, user, trace), "Math")

    def assistant(part, state):
        if not api_graph_assistant.enabled():
            return None
        return _said(api_graph_assistant.handle(messages(part), trace=trace), "Assistant")

    def memory(part, state):
        if not api_graph_memory.enabled():
            return None
        return _said(api_graph_memory.handle(part, ctl.data, user, trace=trace), "Memory (graph)")

    def schedule(part, state):
        if not api_graph_schedule.enabled():
            return None
        got = api_graph_schedule.handle(part, ctl, user, api_graph_schedule.offers_question(req), trace=trace)
        return _said(got, "Schedule (graph)", "content")

    def typed(part, state):
        if not (api_input_act.enabled() or record_like(part)):
            return None
        return _said(api_input_act.handle(messages(part), ctl, user, chat, trace), "Input head")

    # for a part of a chain: a figure straight from the records
    def records(part, state):
        if len(state.parts) < 2:
            return None
        import datetime
        got = _lookup(part, lambda archive: list(ctl._load(archive) or []), datetime.date.today())
        return None if got is None else Obs("done", got.text, value=str(got.value), data={"trace": "Records: done"})

    def documents(part, state):
        # only a question: commands about documents stay with the engine
        if not (part.rstrip().endswith("?") or _QUESTION.match(part)):
            return None
        got = ctl.documents_answer(part)
        if not got:
            return None
        from api_core import render
        return Obs("done", str(render(got)), data={"trace": "Documents: done"})

    def lane(name: str, label: str, after_a_miss: bool = False):
        def run(part, state):
            if after_a_miss and not state.misses:      # only for what was tried and not answered
                return None
            got = ctl.loop_lane(name, part)
            if not got:
                return None
            from api_core import render
            status = status_of(got.get("status"))
            return Obs(status, str(render(got)), data={"trace": "%s: %s" % (label, got.get("status"))})
        return Move(name, run)

    # web, records, files, pictures and what the other moves leave: the engine's own pipeline
    wanted: dict[int, str] = {}     # part -> the search the engine allowed but left to the loop

    def pipeline(part, state):
        ctl.web_turn_begin()
        query = None
        try:
            got = engine(messages(part) if plain else original)
        finally:
            query = ctl.web_turn_end()
        data = {"send": got, "tool_calls": got.get("tool_calls"), "trace": "Engine"}
        if query and got["status"] != "done":
            wanted[state.part] = query
            return Obs("missing", got["text"], data={**data, "wants": "web"})
        return Obs(got["status"], got["text"], data=data)

    def web(part, state):
        query = wanted.pop(state.part, None)
        # the pipeline answered a question but that did not fulfil it: search, if it may
        if query is None and part.rstrip().endswith("?") and state.graph.rejected(part) \
                and ctl.web_allowed(part):
            query = part
        return None if query is None else web_answer(query)

    out = [Move("confirm", confirm, snapshot=lambda: api_input_act.snapshot(user)),
           Move("linked", linked),
           Move("business", business, writes=lambda p: True, snapshot=lambda: api_graph_business.snapshot(user)),
           Move("planner", planner, writes=lambda p: bool(req.get("tools"))),
           Move("math", math), Move("reason", reason), Move("assistant", assistant),
           Move("memory", memory, writes=may_say, snapshot=lambda: api_graph_memory.snapshot(user)),
           Move("schedule", schedule, writes=lambda p: True, snapshot=lambda: api_graph_schedule.snapshot(user)),
           Move("input", typed, writes=lambda p: bool(api_input_act.enabled() or record_like(p)),
                snapshot=lambda: api_input_act.snapshot(user)),
           Move("records", records)] if plain else [
           Move("planner", planner)] if original[-1].get("role") == "tool" else []
    out.insert(1 if plain else 0, Move("latex", latex))
    if engine is not None:
        if plain:
            out += [Move("documents", documents), lane("shell", "Shell"), lane("code", "Code")]
        out.append(Move("engine", pipeline, writes=lambda p: plain and may_say(p)))
        if plain:      # further tries for what nothing has answered, before going to the web
            out += [lane("claim", "Claim check", True), lane("evidence", "Evidence", True),
                    lane("explain", "Explain", True)]
        out.append(Move("web", web))
    return out


def record(root: str, request: str, result: big_loop.Result, chat: str = "") -> None:
    """One line per turn: the request, how it ended and every commit, rolled-back ones included."""
    path = Path(root) / "turn_graphs.jsonl"          # `root` is this user's own directory
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps({"chat": chat, "request": request, "status": result.status,
                              "commits": result.state.graph.commits}, ensure_ascii=False,
                             default=str) + "\n")


def _turns(messages: list) -> list[tuple[str, str]]:
    """(question, reply) of each earlier turn the client sent."""
    from api_text import extract_user_text

    out, asked = [], ""
    for message in messages[:-1]:
        if message.get("role") == "user":
            asked = extract_user_text([message]) or ""
        elif message.get("role") == "assistant" and asked:
            out.append((asked, str(message.get("content") or "")))
            asked = ""
    return out


def handle(req: dict[str, Any], ctl: Any, user: str, trace: Any,
           engine: Callable[[list, Any], dict] | None = None, chat: str = "") -> dict[str, Any]:
    """One chat turn. `engine(messages, ctl)` runs the engine's pipeline and returns what it would
    send ({"status", "text", ...}) without sending it. Returns {"content", "tool_calls", "move",
    "trace", "send"}; "send" is set when the pipeline's own reply is the whole answer."""
    from api_text import extract_user_text

    request = extract_user_text(req.get("messages") or [{}])
    # past turns come in as readings inside the loop: each thing an open reference could mean is
    # tried until one is answered (measured against rewriting before the loop: 24/24 and 21/24)
    earlier = _turns(list(req.get("messages") or []))
    with _LOCKS.setdefault(str(ctl.data), threading.Lock()), staging.staged() as local:     # one workspace, one stage
        txn = Txn(ctl, local)
        staged = StagedCtl(ctl)
        run = None if engine is None else (lambda messages: engine(messages, staged))
        try:
            all_moves = moves(req, staged, user, trace, run)
            result = big_loop.run(request, all_moves, head=LearnedHead(ctl.judge_answer), txn=txn,
                                  value_of=ctl.answer_value,
                                  readings=lambda part: context.meanings(part, earlier))
        except BaseException:
            txn.discard()
            raise
        content = result.text or ("" if result.data.get("tool_calls") else big_loop.CANNOT)
        send = result.data.get("send")
        if send is not None and result.text != send.get("text"):
            send = None             # the reply is more than the pipeline's own: a chain's steps
        try:
            txn.commit()
            result.state.graph.written()
        except Exception as exc:        # "saved" is only said once it is
            if "ChangedUnderneath" not in "%s %s" % (type(exc).__name__, exc):
                raise
            local.discard()         # or a later save would write what was just refused
            content, send = NOT_SAVED, None
            result.data = {"trace": "Big loop: not saved"}
    record(ctl.data, request, result, chat)
    for step in result.state.steps:
        trace.decision("big_loop", step.move, step.status, candidates=list(ACTIONS),
                       reason="part %d %s" % (step.part, step.action))
    return {"content": content, "tool_calls": result.data.get("tool_calls"), "move": result.move,
            "trace": result.data.get("trace") or result.move, "send": send}
