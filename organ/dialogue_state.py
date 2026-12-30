"""Typed dialogue state for schema-conditioned multi-turn planning.

This module is deliberately small and benchmark-free: it records what the
user and executed tools have established, with provenance, and resolves
recency/ordinal references against those records.  It does not choose tools
or contain phrase rules; planners consume :meth:`DialogueState.summary`.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional


_PATH_KEYS = {
    "file", "file_name", "filename", "file_name1", "file_name2",
    "source", "destination", "folder", "dir_name", "directory", "path",
}


def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")


def _parse(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    text = str(value or "").strip()
    if not text:
        return text
    try:
        return json.loads(text)
    except ValueError:      # a tool may answer in plain words
        return text


def _history_text(value: Any, limit: int = 400) -> str:
    """Compact, bounded text for a tool result kept in the turn ledger."""
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:
        text = str(value or "")
    return " ".join(text.split())[:limit]


def _entity_kind(key: str) -> Optional[str]:
    low = _slug(key)
    if low == "path":
        return "path"
    if low in ("matches", "file", "file_name", "filename", "file_name1",
               "file_name2", "source"):
        return "file"
    if low in ("folder", "dir_name", "directory"):
        return "directory"
    if low == "destination":
        return "destination"
    if low == "id" or low.endswith("_id"):
        return low
    if low in {"symbol", "stock_symbol", "ticker"}:
        return "stock_symbol"
    return None


@dataclass(frozen=True)
class Entity:
    kind: str
    value: Any
    producer: str
    turn: int
    seq: int
    source: str = "call"
    field: str = ""
    valid: bool = True

    def line(self) -> str:
        return "%s=%s (t%d %s)" % (
            self.kind, self.value, self.turn, self.producer or self.source)


@dataclass
class PendingRequest:
    text: str
    missing: tuple[str, ...] = ()
    method: str = ""
    created_turn: int = 0
    status: str = "open"


@dataclass
class Goal:
    """Current active user goal and its typed slots.

    The goal survives across turns; a slot update invalidates dependent plan
    steps and marks entities produced for the old value stale.  This is the
    minimum long-conversation contract needed by the controller.
    """

    text: str = ""
    method: str = ""
    required: tuple[str, ...] = ()
    slots: dict = field(default_factory=dict)
    slot_turns: dict = field(default_factory=dict)
    slot_sources: dict = field(default_factory=dict)
    created_turn: int = 0
    status: str = "open"

    def missing(self) -> tuple[str, ...]:
        return tuple(p for p in self.required
                     if self.slots.get(p) in (None, "", [], {}))

    def line(self) -> str:
        filled = ",".join("%s=%s" % (k, v)
                          for k, v in list(self.slots.items())[:8])
        missing = ",".join(self.missing())
        bits = ["goal=" + (self.text[:120] or "-")]
        if self.method:
            bits.append("method=" + self.method)
        if filled:
            bits.append("slots{" + filled + "}")
        if missing:
            bits.append("missing{" + missing + "}")
        return " ".join(bits)

    def to_dict(self) -> dict:
        return {
            "text": self.text, "method": self.method,
            "required": list(self.required),
            "slots": dict(self.slots),
            "slot_turns": dict(self.slot_turns),
            "slot_sources": dict(self.slot_sources),
            "created_turn": self.created_turn, "status": self.status,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "Goal":
        return cls(
            text=str(raw.get("text") or ""),
            method=str(raw.get("method") or ""),
            required=tuple(raw.get("required") or ()),
            slots=dict(raw.get("slots") or {}),
            slot_turns=dict(raw.get("slot_turns") or {}),
            slot_sources=dict(raw.get("slot_sources") or {}),
            created_turn=int(raw.get("created_turn") or 0),
            status=str(raw.get("status") or "open"))


@dataclass
class DialogueState:
    """Entity ledger, pending requests, and compact planner-visible summary."""

    turn: int = 0
    entities: list[Entity] = field(default_factory=list)
    pending: list[PendingRequest] = field(default_factory=list)
    last_method: str = ""
    last_args: dict = field(default_factory=dict)
    tool_errors: list[str] = field(default_factory=list)
    user_facts: dict = field(default_factory=dict)
    recent_results: list = field(default_factory=list)
    tool_history: list = field(default_factory=list)
    goal: Optional[Goal] = None
    archived_goals: list[Goal] = field(default_factory=list)
    availability: dict = field(default_factory=dict)
    plan_cursor: list = field(default_factory=list)
    user_act: str = ""
    clarify_count: int = 0
    clarify_history: list = field(default_factory=list)
    revision_count: int = 0
    contract_version: int = 1
    _seq: int = 0

    # -- recording -----------------------------------------------------
    def observe_user(self, text: str, facts: Optional[dict] = None,
                     act: str = "") -> None:
        self.turn += 1
        self.user_act = str(act or self.user_act or "")
        if facts:
            self.user_facts.update(facts)
        self.expire_pending()

    def _add(self, kind: str, value: Any, producer: str, field: str,
             source: str) -> None:
        if value is None or value == "" or value == []:
            return
        self._seq += 1
        self.entities.append(Entity(
            kind=kind, value=value, producer=producer, turn=self.turn,
            seq=self._seq, source=source, field=field))

    def _record_values(self, data: Any, producer: str, source: str,
                       key_hint: str = "") -> None:
        if isinstance(data, list):
            for item in data:
                self._record_values(item, producer, source, key_hint)
            return
        if isinstance(data, dict):
            for key, value in data.items():
                kind = _entity_kind(key)
                if kind is None and key_hint:
                    kind = _entity_kind(key_hint)
                if kind is not None and isinstance(value, (str, int, float)):
                    self._add(kind, value, producer, str(key), source)
                elif kind is not None and isinstance(value, list):
                    for item in value:
                        if isinstance(item, (str, int, float)):
                            self._add(kind, item, producer, str(key), source)
                else:
                    self._record_values(value, producer, source, str(key))

    def record_call(self, method: str, args: dict, result: Any) -> None:
        """Record argument- and result-derived entities with provenance."""
        self.last_method = str(method or "")
        self.last_args = dict(args or {})
        self.tool_history.append({
            "name": str(method or ""),
            "args": dict(args or {}),
            "ok": not str(result).lower().startswith("error"),
            "turn": self.turn,
        })
        self.tool_history = self.tool_history[-32:]
        for key, value in (args or {}).items():
            kind = _entity_kind(key)
            if kind is None:
                continue
            for item in (value if isinstance(value, list) else [value]):
                if isinstance(item, (str, int, float)):
                    self._add(kind, item, str(method), str(key), "arg")
        parsed = _parse(result)
        if self.tool_history:
            # Keep the result with the call so long-context retrieval can
            # select an older turn by relevance without replaying the tool.
            self.tool_history[-1]["result"] = _history_text(parsed)
        if parsed not in (None, ""):
            self.recent_results.append(parsed)
            self.recent_results = self.recent_results[-5:]
        if isinstance(parsed, str) and re.search(
                r"\b(?:error|not found|invalid|denied|failed)\b", parsed,
                re.I):
            self.tool_errors.append(parsed[:160])
        self._record_values(parsed, str(method), "result")

    def add_pending(self, text: str, missing: Iterable[str] = (),
                    method: str = "", status: str = "open") -> None:
        self.pending.append(PendingRequest(
            text=str(text or ""), missing=tuple(str(x) for x in missing),
            method=str(method or ""), created_turn=self.turn,
            status=str(status or "open")))

    def clear_pending(self) -> None:
        self.pending = []

    # -- goals and long-conversation control ---------------------------
    def set_goal(self, text: str, method: str = "",
                 required: Iterable[str] = (),
                 slots: Optional[dict] = None,
                 new_turn: bool = True) -> Goal:
        """Create or replace the active goal.

        A goal switch archives the old goal instead of letting it leak into
        the new request.
        """
        if self.goal is not None and self.goal.status == "open" \
                and (self.goal.text != str(text or "")
                     or self.goal.method != str(method or "")):
            self.goal.status = "archived"
            self.archived_goals.append(self.goal)
        self.goal = Goal(
            text=str(text or ""), method=str(method or ""),
            required=tuple(str(x) for x in required),
            slots=dict(slots or {}),
            slot_turns={k: self.turn for k in (slots or {})},
            slot_sources={k: "goal_init" for k in (slots or {})},
            created_turn=self.turn if new_turn else 0)
        self.plan_cursor = []
        return self.goal

    def update_slot(self, name: str, value: Any,
                    source_turn: Optional[int] = None,
                    source: str = "user") -> None:
        """Fill/revise a goal slot and invalidate stale plan steps."""
        if self.goal is None:
            self.set_goal("", required=(str(name),))
        assert self.goal is not None
        name = str(name)
        prior = self.goal.slots.get(name)
        self.goal.slots[name] = value
        self.goal.slot_turns[name] = (
            self.turn if source_turn is None else int(source_turn))
        self.goal.slot_sources[name] = str(source or "user")
        # A changed value invalidates plan steps and entities derived for the
        # previous value; provenance remains visible but is no longer active.
        if prior is not None and prior != value:
            self.revision_count += 1
            self.plan_cursor = []
            for entity in self.entities:
                if entity.kind == _slug(name) or entity.field == name:
                    object.__setattr__(entity, "valid", False)

    def close_goal(self, status: str = "done") -> None:
        if self.goal is not None:
            self.goal.status = str(status or "done")
            self.archived_goals.append(self.goal)
            self.goal = None
        self.plan_cursor = []

    def expire_pending(self, max_age: int = 8) -> None:
        """Expire stale pending obligations without dropping active ones."""
        kept = []
        for item in self.pending:
            age = self.turn - int(item.created_turn or 0)
            if item.status == "open" and age > max_age:
                item.status = "expired"
            if item.status == "open":
                kept.append(item)
        self.pending = kept

    def observe_availability(self, names: Iterable[str],
                             offered: bool = True) -> None:
        """Remember whether each offered method was present in a turn."""
        state = "offered" if offered else "missing"
        for name in names or ():
            if name:
                self.availability[str(name)] = state

    def set_plan_cursor(self, calls: Iterable[dict]) -> None:
        self.plan_cursor = [dict(c) for c in (calls or ())][:8]

    def next_plan_step(self) -> Optional[dict]:
        return self.plan_cursor[0] if self.plan_cursor else None

    def pop_plan_step(self) -> Optional[dict]:
        if not self.plan_cursor:
            return None
        return self.plan_cursor.pop(0)

    def record_clarify(self, text: str) -> None:
        self.clarify_count += 1
        self.clarify_history.append(str(text or "")[:160])
        self.clarify_history = self.clarify_history[-8:]

    def clarify_budget_exhausted(self, max_clarifications: int = 3) -> bool:
        """True when the controller must commit instead of asking again."""
        if self.clarify_count >= int(max_clarifications):
            return True
        recent = [x.strip().lower() for x in self.clarify_history[-2:] if x]
        return len(recent) == 2 and recent[0] == recent[1] and bool(recent[0])

    # -- reference resolution -----------------------------------------
    def values(self, kind: Optional[str] = None) -> list[Entity]:
        if kind is None:
            return list(self.entities)
        wanted = _slug(kind)
        return [e for e in self.entities if e.kind == wanted]

    def latest(self, kind: Optional[str] = None) -> Optional[Entity]:
        rows = self.values(kind)
        return rows[-1] if rows else None

    def ordinal(self, kind: Optional[str], position: str) -> Optional[Entity]:
        """Pick first/second/.../last from one kind, grouped in recency order."""
        rows = self.values(kind)
        if not rows:
            return None
        low = str(position or "").lower()
        if low in ("last", "latest", "most recent", "previous"):
            return rows[-1]
        words = {
            "first": 1, "second": 2, "third": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10,
        }
        num = words.get(low)
        if num is None:
            match = re.search(r"\d+", low)
            num = int(match.group(0)) if match else None
        if num is None or num < 1 or num > len(rows):
            return None
        return rows[num - 1]

    def resolve(self, kind: Optional[str], phrase: str,
                ) -> Optional[Entity]:
        """Resolve an ordinal/deictic phrase against the ledger."""
        low = str(phrase or "").lower()
        for word in ("first", "second", "third", "fourth", "fifth",
                     "sixth", "seventh", "eighth", "ninth", "tenth",
                     "last", "latest", "most recent", "previous"):
            if re.search(r"\b%s\b" % re.escape(word), low):
                found = self.ordinal(kind, word)
                if found is not None:
                    return found
        return self.latest(kind)

    # -- compact planner view -----------------------------------------
    def summary(self, max_entities: int = 12, max_pending: int = 3,
                max_results: int = 2) -> str:
        lines = []
        if self.goal is not None and self.goal.status == "open":
            lines.append(self.goal.line())
        if self.entities:
            recent = [e for e in self.entities if e.valid][-max_entities:]
            lines.append("entities: " + "; ".join(e.line() for e in recent))
        if self.pending:
            lines.append("pending: " + "; ".join(
                " ".join([p.text, "missing=" + ",".join(p.missing)]
                         if p.missing else [p.text])
                for p in self.pending[-max_pending:]
                if p.status == "open"))
        if self.availability:
            bits = ["%s=%s" % (k, v)
                    for k, v in sorted(self.availability.items())
                    if v == "missing"][-8:]
            if bits:
                lines.append("availability: " + ",".join(bits))
        if self.recent_results and max_results:
            bits = [str(r).replace("\n", " ")[:80]
                    for r in self.recent_results[-max_results:]]
            lines.append("results: " + " | ".join(bits))
        if self.tool_errors:
            lines.append("last_error: " + self.tool_errors[-1])
        if self.clarify_count:
            lines.append("clarify_count=%d" % self.clarify_count)
        if self.revision_count:
            lines.append("revision_count=%d" % self.revision_count)
        if self.plan_cursor:
            lines.append("plan_cursor=" + str(len(self.plan_cursor)))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "contract_version": self.contract_version,
            "turn": self.turn,
            "entities": [e.__dict__ for e in self.entities],
            "pending": [p.__dict__ for p in self.pending],
            "last_method": self.last_method,
            "last_args": self.last_args,
            "tool_errors": self.tool_errors,
            "user_facts": self.user_facts,
            "recent_results": self.recent_results,
            "tool_history": list(self.tool_history),
            "goal": self.goal.to_dict() if self.goal else None,
            "archived_goals": [g.to_dict() for g in self.archived_goals],
            "availability": dict(self.availability),
            "plan_cursor": list(self.plan_cursor),
            "user_act": self.user_act,
            "clarify_count": self.clarify_count,
            "clarify_history": list(self.clarify_history),
            "revision_count": self.revision_count,
            "_seq": self._seq,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "DialogueState":
        pending = []
        for p in raw.get("pending") or []:
            if not isinstance(p, dict):
                continue
            pending.append(PendingRequest(
                text=str(p.get("text") or ""),
                missing=tuple(p.get("missing") or ()),
                method=str(p.get("method") or ""),
                created_turn=int(p.get("created_turn") or
                                 raw.get("turn") or 0),
                status=str(p.get("status") or "open")))
        return cls(
            contract_version=int(raw.get("contract_version") or 1),
            turn=int(raw.get("turn") or 0),
            entities=[Entity(**e) for e in raw.get("entities") or []],
            pending=pending,
            last_method=str(raw.get("last_method") or ""),
            last_args=dict(raw.get("last_args") or {}),
            tool_errors=list(raw.get("tool_errors") or []),
            user_facts=dict(raw.get("user_facts") or {}),
            recent_results=list(raw.get("recent_results") or []),
            tool_history=list(raw.get("tool_history") or []),
            goal=(Goal.from_dict(raw["goal"])
                  if isinstance(raw.get("goal"), dict) else None),
            archived_goals=[Goal.from_dict(g)
                            for g in raw.get("archived_goals") or []
                            if isinstance(g, dict)],
            availability=dict(raw.get("availability") or {}),
            plan_cursor=list(raw.get("plan_cursor") or []),
            user_act=str(raw.get("user_act") or ""),
            clarify_count=int(raw.get("clarify_count") or 0),
            clarify_history=list(raw.get("clarify_history") or []),
            revision_count=int(raw.get("revision_count") or 0),
            _seq=int(raw.get("_seq") or 0),
        )
