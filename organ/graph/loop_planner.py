"""The planning loop: decide the next call from all context, run it, feed the result back."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal.mentions import Mention, scan
from organ.internal import goals, observe
from organ.internal.next_step import (FINISH, Done, Ranker, State, Value, _leaves, tool_text,
                                      value_candidates, value_text)

MAX_STEPS = 10
FIT = -3.0  # a tool "fits" when its own tool-head logit clears this; between the fitting and
# non-fitting synthetic cases seen so far (positives -0.7..5.0, negatives -6.2..-8.8)
PENDING = "pending"  # result of a call planned in a batch: its output is not known yet
PER_PART = 4  # enter a folder, look something up, act, and one retry
ATTEMPTS = 2  # identical failing calls before giving up: one retry covers a passing fault
_LOOKS = frozenset("get list search find read show view lookup check fetch query".split())
_LOOKS_ALONE = frozenset("ls cat grep pwd wc head tail du diff".split())


def _spent(state: State, name: str, args: dict[str, Any]) -> bool:
    """This exact call already worked this turn, or keeps failing with nothing changed."""
    failures = 0
    for done in state.done[state.turn_start:]:
        same = done.name == name and done.args == args
        if same and not done.failed:
            return True
        if same:
            failures += 1
        elif not done.failed:
            failures = 0
    return failures >= ATTEMPTS


def _guessing(state: State, part_start: int, name: str, args: dict[str, Any]) -> bool:
    """The tool already failed on this part and nothing has worked since: trying other
    values would be guessing. (The identical call may still be retried once.)"""
    for done in reversed(state.done[part_start:]):
        if not done.failed:
            return False
        if done.name == name:
            return done.args != args
    return False


def look(state: State, listing: str, execute: Callable[[str, dict[str, Any]], tuple[Any, bool]]
         ) -> None:
    """List the current place. Read-only, so it costs no step and is not part of the ledger."""
    result, failed = execute(listing, {})
    state.seen = None if failed else observe.names(result)


def _reads(name: str) -> bool:
    """Only looks: nothing is changed, sent, or moved."""
    words = name.lower().replace("-", "_").replace(".", "_").split("_")
    return any(w in _LOOKS for w in words) or (len(words) == 1 and words[0] in _LOOKS_ALONE)


def _supplier(model: Ranker, state: State, ranked, by_name, wanted: str,
              use_context: bool) -> tuple[str, dict[str, Any]] | None:
    """A read-only call, not yet made, that could bring the value `wanted` is missing."""
    for _score, name in ranked:
        if name in (FINISH, wanted) or not _reads(name):
            continue
        args, missing = bind(model, state, by_name[name], use_context)
        if not missing and not _spent(state, name, args):
            return name, args
    return None


def asks(model: Ranker, request: str, part: str) -> bool:
    """Is there anything to do in this part, or is it only context, thanks or a remark?"""
    return float(model(part, [request], "asks")[0]) > 0


def choose_tool(model: Ranker, state: State, tools: Sequence[dict[str, Any]],
                use_context: bool = True, made_in_part: int = 0) -> list[tuple[float, str]]:
    """Tools and finish, best first, decided in two steps.

    1. Does any offered tool fit this request? The best tool's own score must clear FIT.
       If none does, only finish remains: no call.
    2. Am I finished? Before anything was called in this part, finish comes after the
       tools, so it cannot outrank the tool that fits. After a call, the ranker decides.
    """
    offered = list(tools) + [{"name": FINISH}]
    view = state if use_context else State(requests=state.requests[-1:])
    scores = model(view.text(), [tool_text(t, view) for t in offered], "tool").tolist()
    ranked = sorted(((s, t["name"]) for s, t in zip(scores, offered)), reverse=True)
    finish = next(s for s, n in ranked if n == FINISH)
    tool_rows = [(s, n) for s, n in ranked if n != FINISH]
    if not tool_rows:
        return ranked
    if tool_rows[0][0] < FIT:
        return [(finish, FINISH)]
    if made_in_part == 0:
        return tool_rows + [(finish, FINISH)]
    return ranked


def _schema_ledger(state: State) -> list[dict[str, Any]]:
    """Values returned by earlier successful calls, keyed by their field name. The binder
    offers an entry as a candidate for the argument of the same name."""
    entries: list[dict[str, Any]] = []
    for index, done in enumerate(state.done):
        if done.failed:
            continue
        for key, value in _leaves(done.result):
            entries.append({"key": key, "value": value, "id": str(index)})
    return entries


def _spans(view: State) -> list[Mention]:
    """Spans of the request a value can come from: typed mentions (numbers, units, quoted
    text, dates, ids) and the plain words and names the request holds."""
    text = view.requests[-1]
    spans = list(scan(text))
    if view.focus:
        spans += [m for m in scan(view.focus) if m not in spans]
    extra = 0
    for c in value_candidates(view):
        if not isinstance(c.value, str) or c.origin.startswith("result of"):
            continue
        at = text.find(c.value)
        start = at if at >= 0 else 100_000 + extra  # off-text words get a distinct span
        extra += 0 if at >= 0 else 1
        spans.append(Mention("word", c.value, start, start + len(c.value), c.value))
    return spans


def bind(model: Ranker, state: State, tool: dict[str, Any],
         use_context: bool = True) -> tuple[dict[str, Any], str]:
    """Arguments for `tool`, or ({}, name of the first required argument nothing fits).

    Code (organ/internal/binder.py) builds every legal candidate for one argument at a time
    from the request spans (numbers, units, quoted text, dates, words, enums, booleans,
    lists and objects) and from earlier results, and checks each against the schema. A
    span given to one argument is not offered to the next. The ranker only picks among the
    candidates. An optional argument is filled only when the request or a result states it.
    """
    from organ.graph.schema import SchemaError
    from organ.internal import binder

    schema = tool.get("parameters") or {}
    required = set(schema.get("required") or [])
    view = state if use_context else State(requests=state.requests[-1:])
    spans = _spans(view)
    ledger = _schema_ledger(view)
    args: dict[str, Any] = {}
    used: set[str] = set()

    for name, prop in (schema.get("properties") or {}).items():
        free = [m for m in spans if f"mention:{m.start}-{m.end}" not in used]

        def ranker(_name: str, cands, name=name) -> str:
            rows = [Value(c.value if c.source != "absent" else "(not given)", c.source)
                    for c in cands]
            scores = model(view.text(), [value_text(tool, name, r) for r in rows], "value")
            return cands[int(scores.argmax())].cid

        sub = {"type": "object", "properties": {name: prop},
               "required": [name] if name in required else []}
        try:
            result = binder.bind(sub, free, ledger, ranker=ranker)
        except (SchemaError, binder.BinderError):
            return {}, "schema"
        if result.status != "done":
            if name in required:
                return {}, name
            continue
        binding = result.bindings[0]
        if binding.source == "absent" or name not in result.arguments:
            continue
        if name not in required and binding.source in ("enum", "default"):
            continue  # an optional argument is filled only with a value the request states
        args[name] = result.arguments[name]
        if binding.ref:
            used.add(binding.ref)

    for param in required & set(args):
        if view.seen is not None and observe.must_exist(tool["name"], param):
            if str(args[param]) not in view.seen:
                return {}, param
    return args, ""


def run_turn(model: Ranker, state: State, request: str, tools: Sequence[dict[str, Any]],
             execute: Callable[[str, dict[str, Any]], tuple[Any, bool]],
             trace: TurnTrace | None = None, use_context: bool = True,
             max_steps: int = MAX_STEPS, ledger: bool = True, recover: bool = True,
             resume: bool = False, batch: bool = False) -> list[tuple[str, dict[str, Any]]]:
    """Work through the request part by part; "finish" closes a part (the exit gate).

    `execute` returns (result, failed). Changing or sending actions run only when the
    request asked for them: the ranker proposes, code decides what is allowed.

    `batch`: the caller returns every planned call at once. Each call's result is then
    PENDING, and a call whose argument is not yet known (it would come from a result still
    to come) ends the part instead of looking the value up.
    """
    trace = trace or NULL_TURN
    by_name = {t["name"]: t for t in tools}
    state.requests.append(request)
    if not resume:  # resuming a request: its earlier calls still count as made
        state.turn_start = len(state.done)
    made: list[tuple[str, dict[str, Any]]] = []
    steps = 0
    listing = observe.observer(tools)
    offered = [t for t in tools if t["name"] != listing]  # code looks; the ranker need not ask
    state.seen, stale = None, bool(listing)
    parts = goals.split(request) if ledger else [""]
    if len(parts) > 1 and not any(asks(model, request, part) for part in parts):
        parts = [request]   # the split lost the question: read the request whole
    for part in parts:
        if len(parts) > 1 and not asks(model, request, part):
            trace.decision("decision", "skip", part, reason="asks for nothing")
            continue
        state.focus = part
        part_start = len(state.done)
        for _ in range(min(PER_PART, max_steps)):
            if steps >= max_steps:
                break
            if stale:
                look(state, listing, execute)
                stale = False
            made_in_part = len([d for d in state.done[part_start:]])
            ranked = choose_tool(model, state, offered, use_context, made_in_part)
            chosen = None
            # recover: a tool that cannot run is not the end of the part. The next one that
            # still beats finishing is tried, and a missing value is first looked up.
            for _score, name in ranked if recover else ranked[:1]:
                if name == FINISH:
                    break
                if not goals.asked_for(name, request):
                    trace.decision("decision", "blocked", name, reason="not asked for")
                    break  # an action nobody asked for ends the part: nothing is tried after it
                args, missing = bind(model, state, by_name[name], use_context)
                if missing and batch:
                    trace.decision("decision", "skip", name, reason=f"waits for {missing}")
                    break  # the value comes from a result not yet returned
                if missing and recover:
                    supplier = _supplier(model, state, ranked, by_name, name, use_context)
                    if supplier:
                        trace.decision("decision", "supply", supplier[0], reason=missing)
                        chosen = supplier
                        break
                if missing or _spent(state, name, args) or _guessing(state, part_start, name, args):
                    trace.decision("decision", "skip", name, reason=missing or "repeated call")
                    continue
                chosen = (name, args)
                break
            trace.decision("decision", "next_step", chosen[0] if chosen else FINISH,
                           candidates=[n for _, n in ranked[:4]],
                           scores={n: round(s, 2) for s, n in ranked[:4]}, reason=part)
            if chosen is None:
                break
            result, failed = execute(*chosen)
            if batch:
                result, failed = PENDING, False
            steps += 1
            state.done.append(Done(chosen[0], chosen[1], result, failed))
            made.append(chosen)
            stale = bool(listing)
    state.focus = ""
    return made
