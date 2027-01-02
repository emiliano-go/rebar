"""The big loop: every chat turn goes in.

Each organ's own handler is a move of organ/graph/big_loop.py, cheapest and surest first. What a turn writes is
staged (core_py/staging.py): later moves see it, a rolled-back step drops it, and the rest is
written when the turn ends, before the reply is sent.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import time
import collections
import functools
import json
import os
import threading
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from core_py import staging
from core_py import attest, observe
from organ.graph import big_loop, chat_graph, choose_file, context
from organ.graph.big_loop import Move
from organ.graph.heads import ACTIONS
from organ.graph.judge import LearnedHead

import loop_moves
from loop_moves import kinds
from loop_moves.base import Turn, release, status_of  # noqa: F401  (status_of: api_turn)

_LOCKS: dict[str, threading.Lock] = {}
_STAGED = ("handle", "turn", "loop_lane", "do_create", "do_edit", "do_delete", "_read", "_load",
           "_verify", "_with_evidence")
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
        self.nested = (getattr(ctl, "_turn_stage", None) is not None
                       or getattr(ctl, "_parked_stage", None) is not None)
        if not self.nested:
            ctl.stage_open()

    def savepoint(self) -> tuple[int, int]:
        return (self.ctl.stage_savepoint(),
                None if self.local is None else self.local.savepoint())

    def changes(self, point: tuple[int, int]) -> list:
        local = [] if self.local is None else self.local.changes(point[1])
        return list(self.ctl.stage_changes(point[0])) + local

    def rollback(self, point: tuple[int, int]) -> None:
        self.ctl.stage_rollback(point[0])
        if self.local is not None:
            self.local.rollback(point[1])

    def commit(self) -> None:
        if self.nested:
            return
        self.ctl.stage_commit()
        self.local.commit_other()

    def discard(self) -> None:
        if not self.nested:
            self.ctl.stage_discard()
        if self.local is not None:
            self.local.discard()


def moves(req: dict[str, Any], ctl: Any, user: str, trace: Any,
          engine: Callable[[list], dict] | None = None) -> list[Move]:
    return loop_moves.build(Turn(req, ctl, user, trace))


def record(root: str, request: str, status: str, graph: Any, chat: str = "", loop: list = (),
           turn: str = "", ms: float = 0.0, asked: str = "", past: tuple = ()) -> None:
    """One line per turn: the request, how it ended, every move run with its time, and every
    commit, rolled-back ones included. The same turn also says one line on stderr, with no text of
    the user's, for whoever watches the server. `asked`: the words typed; `past`: the turns whose
    graphs this one was read on top of. The chat's next turn starts from these lines (chat_graph)."""
    path = Path(root) / "turn_graphs.jsonl"          # `root` is this user's own directory
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps({"ts": round(time.time(), 3), "turn": turn, "ms": round(ms, 1),
                              "loop": list(loop),
                              "chat": chat, "asked": asked or request, "past": list(past), "request": request, "status": status,
                              "commits": graph.commits if graph is not None else []}, ensure_ascii=False,
                             default=str) + "\n")
    runs = collections.Counter(e["move"] for e in loop if e.get("outcome") not in (None, "pass", "closed"))
    stops = [e["stop"] for e in loop if "stop" in e]
    crashed = [e["move"] for e in loop if e.get("outcome") == "crashed"]
    observe.emit("info", "turn", text={"request": request}, turn=turn, status=status.split(":")[0],
                 ms=round(ms), moves=",".join("%s:%d" % x for x in runs.items()),
                 stop=",".join(stops), crashed=",".join(crashed))


def _words(message: dict) -> str:
    from api_core import FILE_HANDLE_RE
    from api_text import extract_user_text

    return FILE_HANDLE_RE.sub("", extract_user_text([message]) or "").strip()


def _said(messages: list) -> list[str]:
    """What the person said before this message, as the client sent it. Replies are not read."""
    said = [_words(m) for m in messages[:-1] if m.get("role") == "user"]
    return [s for s in said if s]


def turn(req: dict[str, Any], ctl: Any, user: str, trace: Any,
         engine: Callable[[list, Any], dict] | None = None,
         chat: str = "") -> dict[str, Any]:
    """Public single entry for one chat turn and its one output dict."""
    token = observe.turn(getattr(trace, "turn_id", ""))
    book = None if attest.ledger() else attest.start()      # a turn inside a turn adds to the same one
    try:
        reply = _turn(req, ctl, user, trace, chat)
        return reply
    finally:
        if book is not None:
            attest.stop(book)
        observe.done(token)         # a reused thread must not label later lines with this turn


def _unsourced(text: str, changes: list, move: str) -> str:
    """What in these words nothing accounts for (core_py/attest.py, proven in
    proofs/RebarAttest.lean), or "". While REBAR_ATTEST is "measure" it is put on record only."""
    attest.read("record", [row for change in changes for row in change[2:4]])
    try:
        if text.strip():
            attest.check(text)
        return ""
    except attest.Unattested as exc:
        observe.emit("info", "unattested", text={"why": str(exc)}, move=move)
        return "" if os.environ.get("REBAR_ATTEST", "measure") == "measure" else str(exc)


def _turn(req: dict[str, Any], ctl: Any, user: str, trace: Any,
           chat: str = "") -> dict[str, Any]:
    nested = getattr(ctl, "_turn_stage", None) is not None or getattr(ctl, "_parked_stage", None) is not None
    with _LOCKS.setdefault(str(ctl.data), threading.RLock()):
        if not nested:          # a turn inside a turn is the same conversation
            import conversation_state
            conversation_state.enter(ctl, user, chat)
        req, staged_files = _handed_over(req, ctl)
        try:
            return _turn_held(req, ctl, user, trace, chat)
        finally:
            for path in staged_files:
                os.unlink(path)
            if staged_files:
                ctl.take_files([])


def _handed_over(req: dict[str, Any], ctl: Any) -> tuple[dict[str, Any], list[str]]:
    """The files the last message names, checked against their digest and taken in before any move
    runs; the message goes on without their paths. Files an engine turn was given are in already."""
    from api_core import FILE_HANDLE_RE, verified_file_handles
    from api_text import extract_user_text

    messages = req.get("messages") or []
    last = messages[-1] if messages else {}
    if last.get("role") != "user" or not FILE_HANDLE_RE.search(extract_user_text(messages) or ""):
        return req, []
    files, refused, staged = verified_file_handles(extract_user_text(messages), os.path.join(str(ctl.data), ".uploads"))
    if files:
        ctl.take_files(files)

    def bare(content: Any) -> Any:
        if isinstance(content, str):
            return FILE_HANDLE_RE.sub("", content).strip()
        return [{**p, "text": bare(p["text"])} if isinstance(p, dict) and isinstance(p.get("text"), str) else p for p in content]
    return {**req, "messages": [*messages[:-1], {**last, "content": bare(last["content"])}],
            "files": files, "files_refused": refused}, staged


def _turn_held(req: dict[str, Any], ctl: Any, user: str, trace: Any, chat: str) -> dict[str, Any]:
    from core_py import referents

    prev_steps = getattr(ctl, "_ref_steps", None)
    ctl._ref_steps = []
    try:
        reply = _turn_inner(req, ctl, user, trace, chat)
    finally:
        steps = list(getattr(ctl, "_ref_steps", ()) or ())
        ctl._ref_steps = prev_steps
    raw = reply.get("result")
    if isinstance(raw, dict):
        if steps:
            raw.setdefault("resolved", steps)
            note = "resolved: " + "; ".join(steps)
            raw["note"] = (note if not raw.get("note")
                           else "%s; %s" % (raw["note"], note))
        referents.remember(ctl, raw)
    return reply


def _prepare(ctl: Any, staged: Any, text: str, kind_of: Callable | None) -> str:
    """The words as the moves read them. Courtesy is taken off only where the message stays what it
    was: "hi there" without "hi" is another message. A file called by its name is given its whole name,
    except in something being saved, which keeps the person's words."""
    bare = ctl._strip_polite_wrapper(text)
    if kind_of and bare != text:
        kind, sure = kind_of(text)[0]
        if sure >= kinds.SURE and kind_of(bare)[0][0] != kind:
            bare = text
    text = staged._prepare_referents(bare)
    if not kind_of:
        return text
    if kind_of(text)[0][0] not in kinds.SAVES:
        text = ctl.documents_named(text)
    return kinds.marked(text, kind_of(text))


def _kind_of(turn: Turn) -> Callable[[str], list[tuple[str, float]]] | None:
    """What kind of message a plain one is; a picture or a tool's result has its own order."""
    if not turn.plain:
        return None
    from organ.graph import message_kind

    before = next(reversed(_said(list(turn.original))), "")

    @functools.lru_cache(maxsize=32)
    def ranked(part: str) -> list[tuple[str, float]]:
        import api_pending
        if api_pending.is_answer(part) and api_pending.waits(turn.ctl, turn.user, turn.chat):
            return [("change", 1.0)]        # settled by the loop's own state: it answers what was asked, and may save
        return message_kind.ranked(part, before)
    return ranked


def _check(ctl: Any, obs: Any) -> Any:
    """Before a result is judged: read it off the store again, cite it, and let a refusal pass on."""
    raw = obs.data.get("result")
    if isinstance(raw, dict) and raw.get("reason") == "access_denied":     # no other organ is asked instead
        from core_py.rebar_access import AccessDenied
        raise AccessDenied(raw.get("tool"), raw.get("action"), raw.get("note") or "")
    if isinstance(raw, dict) and "text" not in raw and "parts" not in raw:     # already worded: not the engine's
        verified = ctl._with_evidence(ctl._verify(raw))
        if verified != raw:
            from api_core import render
            obs = big_loop.Obs(status_of(verified.get("status")), str(render(verified)), obs.value,
                               {**obs.data, "result": verified})
    return release(obs)


def _turn_inner(req: dict[str, Any], ctl: Any, user: str, trace: Any,
           chat: str = "") -> dict[str, Any]:
    """One chat turn. Returns {"content", "tool_calls", "move",
    "trace", "send"}; "send" is set when the pipeline's own reply is the whole answer."""
    from api_text import extract_user_text
    from core_py.shared import DROP_PENDING

    original_request = extract_user_text(req.get("messages") or [{}])
    if original_request == DROP_PENDING:    # a signal, not words: forget what was being asked inside workspace lock
        with _LOCKS.setdefault(str(ctl.data), threading.RLock()):
            ctl.pending = ctl.plan = None
        return {"content": "", "tool_calls": None, "move": "drop_pending", "trace": "drop_pending",
                "send": None, "result": None, "status": "done"}
    request = original_request
    ask_request = request
    # past turns come in as readings inside the loop: each thing an open reference could mean is
    # tried until one is answered (measured against rewriting before the loop: 24/24 and 21/24)
    said = _said(list(req.get("messages") or []))
    done = chat_graph.recorded(Path(ctl.data) / "turn_graphs.jsonl", chat, said)
    # the loops already run in this chat, and what the client's tools did for them, as one graph:
    # every round of this turn's loop reads it (State.past)
    past = chat_graph.whole(list(req.get("messages") or []), done, _words)
    earlier, stands_on = chat_graph.talk(past), tuple(t["turn"] for t in done if t.get("turn"))
    attest.read("asked", said + [request])      # never what was replied before
    attest.read("table", (getattr(ctl, "registry", None) or {}).get("smalltalk"))        # its own fixed lines
    attest.read("table", ["text", "Rebar", "docs"] + [str(name).replace("_", " ") for name in getattr(ctl, "tools", None) or ()])
    nested_stage = (getattr(ctl, "_turn_stage", None) is not None
                    or getattr(ctl, "_parked_stage", None) is not None)
    stage_cm = nullcontext(None) if nested_stage else staging.staged()
    with _LOCKS.setdefault(str(ctl.data), threading.RLock()), stage_cm as local:     # one workspace, one stage
        txn = Txn(ctl, local)
        staged = StagedCtl(ctl)
        opened = txn.savepoint()
        started, turn_id = time.perf_counter(), getattr(trace, "turn_id", "")

        def took() -> float:
            return (time.perf_counter() - started) * 1000
        try:
            all_moves = moves(req, staged, user, trace)
            kind_of = _kind_of(Turn(req, staged, user, trace))
            result = big_loop.run(request, all_moves, head=LearnedHead(ctl.judge_answer), txn=txn,
                                  value_of=ctl.answer_value,
                                  readings=lambda part: context.meanings(part, earlier),
                                  prepare=lambda text: _prepare(ctl, staged, text, kind_of),
                                  check=lambda obs: _check(staged, obs),
                                  sourced=lambda obs, changes: _unsourced(obs.text, changes, "loop"),
                                  pick=kinds.picker(kind_of) if kind_of else None, past=past,
                                  reopen=choose_file.reader(ctl.documents_find))
            request = result.state.request
        except Exception as exc:
            from core_py import rebar_access
            if not isinstance(exc, rebar_access.AccessDenied):
                txn.discard()
                if not nested_stage:
                    record(ctl.data, request, "crashed: %s: %s" % (type(exc).__name__, exc),
                           getattr(exc, "graph", None), chat,
                           getattr(exc, "loop", ()), turn_id, took(), original_request, stands_on)
                raise
            txn.discard()
            raw = {"status": "abstain", "reason": "access_denied",
                   "tool": exc.tool, "action": exc.action, "note": exc.note}
            from api_core import render
            content = str(render(raw))
            if not nested_stage:
                record(ctl.data, request, "abstain", getattr(exc, "graph", None),
                       chat, getattr(exc, "loop", ()), turn_id, took(), original_request, stands_on)
            return {"content": content, "tool_calls": None, "move": "policy",
                    "trace": "access_denied", "send": None, "result": raw,
                    "status": "abstain"}
        except BaseException as exc:
            txn.discard()
            if not nested_stage:
                record(ctl.data, request, "crashed: %s: %s" % (type(exc).__name__, exc),
                       getattr(exc, "graph", None), chat, getattr(exc, "loop", ()), turn_id, took(), original_request, stands_on)
            raise
        raw = result.data.get("result")
        if isinstance(raw, dict):
            raw.setdefault("ask", original_request.strip() or None)
            result.data["result"] = raw
            try:
                ctl._last_ask = original_request.strip() or None
                base = getattr(ctl, "_prev_turn_base", None)
                ctl._prev_turn_base = None
                ctl._prev_turn = {
                    "ask": getattr(ctl, "_last_ask", None),
                    "result": (base.get("result")
                               if isinstance(base, dict) else None) or raw}
            except Exception:
                _fell_back()
                pass
        content = result.text or ("" if result.data.get("tool_calls") else big_loop.CANNOT)
        if getattr(result.state, "documents_failed", False) and result.data.get("looked"):
            from core_py.voice_lines import say
            content = "%s\n\n%s" % (say({"ask": ask_request}, "web.after_documents"), content)
        send = result.data.get("send")
        if send is not None and result.text != send.get("text"):
            send = None             # the reply is more than the pipeline's own: a chain's steps
        # the joined words, once more, before anything is written
        unsaid = _unsourced(content, txn.changes(opened), result.move)
        if unsaid:
            txn.discard()
            raise attest.Unattested(unsaid)
        try:
            txn.commit()
            result.state.graph.written()
        except Exception as exc:        # "saved" is only said once it is
            if "ChangedUnderneath" not in "%s %s" % (type(exc).__name__, exc):
                raise
            if local is not None:   # nested turns share the outer turn's stage
                local.discard()
            content, send = NOT_SAVED, None
            result.data = {"trace": "Big loop: not saved"}
    if not nested_stage:
        record(ctl.data, request, result.status, result.state.graph, chat, result.state.log,
               turn_id, took(), original_request, stands_on)
    for step in result.state.steps:
        trace.decision("big_loop", step.move, step.status, candidates=list(ACTIONS),
                       reason="part %d %s" % (step.part, step.action))
    return {"content": content, "tool_calls": result.data.get("tool_calls"), "move": result.move,
            "trace": result.data.get("trace") or result.move, "send": send,
            "result": result.data.get("result"), "status": result.status, "steps": result.state.steps}
