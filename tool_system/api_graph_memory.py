"""Serve memory turns over the graph when REBAR_GRAPH_MEMORY=1.

Off by default. The readers load from the local model cache on first use; a missing model
raises, it does not switch to another path.
"""
from __future__ import annotations

import conversation_state
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from model.memory_gate import classify as gate_classify
from api_graph_reasoner import reasoning
from core_py import staging
from model.qa import load_qa
from organ.graph.memory_turn import MemoryTurn, statement_of
from organ.graph.fact_statement import sentence
from organ.graph.trace import NULL_TURN, TurnTrace
Reading = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.fact_recall', 'Reading')
Statement = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.fact_recall', 'Statement')
StatementStore = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.fact_recall', 'StatementStore')

_LOCK = threading.Lock()
_READER: Any = None
#: Chosen on the tuning half of tests/data/recall_hard.tsv.
MIN_MARGIN = 5.0
_USERS: dict[str, MemoryTurn] = {}         # by person: the statements
_WAITING: dict[str, Any] = {}              # by person and chat: the correction that waits for a yes
CHIT_CHAT = "chit_chat"


def enabled() -> bool:
    return os.environ.get("REBAR_GRAPH_MEMORY", "1").strip() != "0"


def vetoed(text: str, classify: Any = gate_classify) -> bool:
    """True when the memory gate says chit-chat for a message that would be saved.

    Veto only: the gate never decides that something should be saved. A message that is
    not a statement is never saved, so the gate is not consulted for it. A missing gate
    head raises from the classifier.
    """
    if statement_of(text) is None:
        return False
    label, _ = classify(text)
    return label == CHIT_CHAT


def third_person(text: str) -> str:
    """Reword first person to third: the reader model is far surer of such sentences."""
    text = re.sub(r"\bmy\b", "the user's", text, flags=re.I)
    text = re.sub(r"\b(?:do|did) i\b", "does the user", text, flags=re.I)
    text = re.sub(r"\b(?:i am|i'm|im)\b", "the user is", text, flags=re.I)
    return re.sub(r"\bi\b", "the user", text, flags=re.I)


def _reader(model: Any):
    """Read the reworded sentence, but only accept spans that are in the user's own words."""
    seen: dict = {}

    def read(question: str, contexts: list[str]) -> list[Reading | None]:
        key = (question, tuple(contexts))
        if key not in seen:
            seen.clear()
            asked = third_person(question)
            seen[key] = [
                None if a is None or a.text not in original else Reading(a.text, a.margin)
                for original, a in zip(contexts, model.answer(
                    asked, [third_person(c) for c in contexts]))]
        return seen[key]
    return read


def _readers() -> Any:
    global _READER
    if _READER is None:
        _READER = _reader(load_qa("deepset/roberta-base-squad2"))
    return _READER


def _path(root: str, user: str) -> Path:
    if not user or user != os.path.basename(user) or user.startswith("."):
        raise ValueError("bad user name")
    return Path(root) / "users" / user / "graph_memory.json"


def _turn_for(path: Path) -> MemoryTurn:
    key = str(path)
    if key not in _USERS:
        reader = _readers()
        saved = json.loads(path.read_text()) if path.exists() else []
        store = StatementStore(primary=reader, secondary=reader, primary_min=MIN_MARGIN,
                               secondary_min=MIN_MARGIN,
                               _statements=[Statement(**row) for row in saved])
        _USERS[key] = MemoryTurn(store, reasoning())
    return _USERS[key]


def _said(records: list[dict]) -> list[Statement]:
    """The facts store as the sentences they were: what is asked in other words is read, not matched."""
    return [Statement(id="fact:%s" % r.get("id"), text=sentence(str(r["title"]), str(r["value"])), saved_at=str(r.get("valid_from") or ""))
            for r in records if r.get("title") and r.get("value")]


def handle(text: str, root: str, user: str, trace: TurnTrace | None = None, facts: list[dict] = (), talk: str = ""
           ) -> dict[str, Any] | None:
    """The reply for a memory turn, or None when the message is not a memory turn."""
    trace = trace or NULL_TURN
    if not enabled() or not text.strip():
        trace.decision("api_graph_memory", "gate", "skip",
                       candidates=["handle", "skip"], reason="disabled or empty message")
        return None
    if vetoed(text):
        trace.decision("api_graph_memory", "gate", "skip", candidates=["handle", "skip"],
                       reason="memory gate vetoed a chit-chat statement")
        return None
    trace.decision("api_graph_memory", "gate", "handle", candidates=["handle", "skip"],
                   reason="memory turn enabled and message is not vetoed")
    with _LOCK:
        path = _path(root, user)
        turn = _turn_for(path)
        turn.memory.beside = _said(facts)
        before = turn.dump()
        turn.pending = _WAITING.pop(talk or user, None)
        try:
            reply = turn.handle(text, trace=trace)
        finally:
            asks, turn.pending = turn.pending, None
        if asks is not None:
            _WAITING[talk or user] = asks
            conversation_state.bounded(_WAITING)
        after = turn.dump()
        trace.event("api_graph_memory", "persist", changed=after != before)
        if after != before:
            stage = staging.current()
            if stage is None:
                _write(path, after)
            else:       # written when the turn ends; dropped, the store is read from disk again
                stage.defer("memory", user, [r for r in before if r not in after],
                            [r for r in after if r not in before], lambda: _write(path, after),
                            lambda: _USERS.pop(str(path), None))
    return reply


def _write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    os.replace(part, path)


def _turns(user: str) -> list:
    return [turn for k, turn in _USERS.items() if Path(k).parent.name == user]


def snapshot(user: str, talk: str):
    """What each organ turn of this user holds now; the returned call puts it back."""
    asked = _WAITING.get(talk)
    held = [(turn, dict(vars(turn))) for turn in _turns(user)]

    def restore() -> None:
        for turn, was in held:
            turn.__dict__.clear()
            turn.__dict__.update(was)
        _WAITING.pop(talk, None)
        if asked is not None:
            _WAITING[talk] = asked
    return restore


def drop(talk: str) -> None:
    _WAITING.pop(talk, None)


def waits(user: str) -> bool:
    """Whether a correction is open in any chat of this person."""
    return any(k.partition("\x1f")[0] == user for k in _WAITING)
