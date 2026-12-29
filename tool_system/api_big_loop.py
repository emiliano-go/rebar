"""The big loop: every chat turn goes in.

Each organ's own `handle` is a move of organ/graph/big_loop.py, cheapest and surest first, and the engine's own pipeline is the last move. What a turn writes is
staged (core_py/staging.py): later moves see it, a rolled-back step drops it, and the rest is
written when the turn ends, before the reply is sent.
"""
from __future__ import annotations

import time
import collections
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core_py import staging
from core_py import observe
from organ.graph import big_loop, context
from organ.graph.big_loop import Move
from organ.graph.heads import ACTIONS
from organ.graph.judge import LearnedHead

import loop_moves
from loop_moves.base import Turn, status_of  # noqa: F401  (status_of: api_turn)

_LOCKS: dict[str, threading.Lock] = {}
_STAGED = ("handle", "loop_lane", "do_create", "do_edit", "do_delete", "_read", "_load")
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


def moves(req: dict[str, Any], ctl: Any, user: str, trace: Any,
          engine: Callable[[list], dict] | None = None) -> list[Move]:
    return loop_moves.build(Turn(req, ctl, user, trace, engine))


def record(root: str, request: str, status: str, graph: Any, chat: str = "", loop: list = (),
           turn: str = "", ms: float = 0.0) -> None:
    """One line per turn: the request, how it ended, every move run with its time, and every
    commit, rolled-back ones included. The same turn also says one line on stderr, with no text of
    the user's, for whoever watches the server."""
    path = Path(root) / "turn_graphs.jsonl"          # `root` is this user's own directory
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps({"ts": round(time.time(), 3), "turn": turn, "ms": round(ms, 1),
                              "loop": list(loop),
                              "chat": chat, "request": request, "status": status,
                              "commits": graph.commits if graph is not None else []}, ensure_ascii=False,
                             default=str) + "\n")
    runs = collections.Counter(e["move"] for e in loop if e.get("outcome") not in (None, "pass", "closed"))
    stops = [e["stop"] for e in loop if "stop" in e]
    crashed = [e["move"] for e in loop if e.get("outcome") == "crashed"]
    observe.emit("info", "turn", text={"request": request}, turn=turn, status=status.split(":")[0],
                 ms=round(ms), moves=",".join("%s:%d" % x for x in runs.items()),
                 stop=",".join(stops), crashed=",".join(crashed))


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
    """One chat turn, with every line logged during it named after it (see `_turn`)."""
    token = observe.turn(getattr(trace, "turn_id", ""))
    try:
        return _turn(req, ctl, user, trace, engine, chat)
    finally:
        observe.done(token)         # a reused thread must not label later lines with this turn


def turn(req: dict[str, Any], ctl: Any, user: str, trace: Any,
         engine: Callable[[list, Any], dict] | None = None, chat: str = "") -> dict[str, Any]:
    """Public single entry for one chat turn and its one output dict."""
    return handle(req, ctl, user, trace, engine, chat)


def _turn(req: dict[str, Any], ctl: Any, user: str, trace: Any,
           engine: Callable[[list, Any], dict] | None = None, chat: str = "") -> dict[str, Any]:
    """One chat turn. `engine(messages, ctl)` runs the engine's pipeline and returns what it would
    send ({"status", "text", ...}) without sending it. Returns {"content", "tool_calls", "move",
    "trace", "send"}; "send" is set when the pipeline's own reply is the whole answer."""
    from api_text import extract_user_text

    request = extract_user_text(req.get("messages") or [{}])
    if hasattr(ctl, "_strip_polite_wrapper"):
        request = ctl._strip_polite_wrapper(request)
    # past turns come in as readings inside the loop: each thing an open reference could mean is
    # tried until one is answered (measured against rewriting before the loop: 24/24 and 21/24)
    earlier = _turns(list(req.get("messages") or []))
    with _LOCKS.setdefault(str(ctl.data), threading.Lock()), staging.staged() as local:     # one workspace, one stage
        txn = Txn(ctl, local)
        staged = StagedCtl(ctl)
        run = None if engine is None else (lambda messages: engine(messages, staged))
        started, turn_id = time.perf_counter(), getattr(trace, "turn_id", "")

        def took() -> float:
            return (time.perf_counter() - started) * 1000
        try:
            all_moves = moves(req, staged, user, trace, run)
            result = big_loop.run(request, all_moves, head=LearnedHead(ctl.judge_answer), txn=txn,
                                  value_of=ctl.answer_value,
                                  readings=lambda part: context.meanings(part, earlier))
        except BaseException as exc:
            txn.discard()
            record(ctl.data, request, "crashed: %s: %s" % (type(exc).__name__, exc),
                   getattr(exc, "graph", None), chat, getattr(exc, "loop", ()), turn_id, took())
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
    record(ctl.data, request, result.status, result.state.graph, chat, result.state.log, turn_id,
           took())
    for step in result.state.steps:
        trace.decision("big_loop", step.move, step.status, candidates=list(ACTIONS),
                       reason="part %d %s" % (step.part, step.action))
    return {"content": content, "tool_calls": result.data.get("tool_calls"), "move": result.move,
            "trace": result.data.get("trace") or result.move, "send": send}
