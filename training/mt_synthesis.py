"""General multi-turn data synthesis for the MT head/organ.

Two complementary generators live here, both driven only by function
documents the caller supplies (never by a benchmark file):

* :class:`APIGenMT` implements the APIGen-MT pattern: a simulated human
  chooses a goal, the agent emits a call, the mock environment returns a
  result, and the human follows up.  Every emitted row is replay-verified
  structurally before it can be written.
* :class:`FunReasonMT` implements the FunReason-MT pattern: build an
  environment-API graph from tools, their arguments and declared return
  fields, then synthesise chains where one tool's output feeds a later
  tool's argument.

Rows use the existing planner row shape::

    {"query": "Previous tool result: ...\nUser: ...",
     "functions": [...], "calls": [{"name": "...", "args": {...}}]}

so they can be fed to ``training/mt_planner_data`` without a second format.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from organ.mt_plan import compose_query


def _params(func: Mapping[str, Any]) -> Mapping[str, Any]:
    params = func.get("parameters") or {}
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            params = {}
    return params if isinstance(params, Mapping) else {}


def _properties(func: Mapping[str, Any]) -> dict[str, Any]:
    props = _params(func).get("properties") or func.get("properties") or {}
    return dict(props) if isinstance(props, Mapping) else {}


def _required(func: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(_params(func).get("required") or func.get("required") or ())


def _param_type(func: Mapping[str, Any], name: str) -> str:
    spec = _properties(func).get(name) or {}
    if isinstance(spec, Mapping):
        return str(spec.get("type") or "string")
    return "string"


def _literal(func: Mapping[str, Any], name: str, rng: random.Random) -> Any:
    kind = _param_type(func, name).lower()
    low = name.lower()
    if kind in ("integer", "number"):
        return rng.randint(1, 9)
    if kind == "boolean":
        return rng.choice([True, False])
    if kind == "array":
        return [rng.choice(["alpha", "beta", "gamma"])]
    if "email" in low:
        return "user@example.com"
    if "path" in low or "file" in low or "filename" in low:
        return rng.choice(["notes.txt", "report.md", "plan.json"])
    if "url" in low or "link" in low:
        return "https://example.org/item"
    if "date" in low or "day" in low:
        return "2025-01-15"
    if "query" in low or "search" in low:
        return rng.choice(["status report", "open tasks"])
    if "body" in low or "content" in low or "text" in low:
        return "sample content"
    return rng.choice(["alpha", "bravo", "charlie"])


def _args_for(func: Mapping[str, Any], rng: random.Random,
              override: Mapping[str, Any] | None = None) -> dict[str, Any]:
    out = {}
    for name in _properties(func):
        if name in _required(func):
            out[name] = _literal(func, name, rng)
    for name, value in (override or {}).items():
        if name in _properties(func):
            out[name] = value
    return out


def _func_name(func: Mapping[str, Any]) -> str:
    return str(func.get("name") or "")


def _return_fields(func: Mapping[str, Any]) -> tuple[str, ...]:
    """Declared output fields, or the conventional single result field."""
    schema = func.get("returns") or func.get("output") or {}
    if isinstance(schema, Mapping):
        props = schema.get("properties") or schema
        if isinstance(props, Mapping) and props:
            return tuple(str(k) for k in props)
    raw = func.get("returns") or func.get("output")
    if isinstance(raw, str) and raw.strip():
        return (raw.strip(),)
    return ("result",)


def verify_row(row: Mapping[str, Any],
               functions: Iterable[Mapping[str, Any]] | None = None
               ) -> tuple[bool, list[str]]:
    """Structural verification: known methods, required args, non-empty turn."""
    docs = {_func_name(f): f for f in (functions or row.get("functions") or [])
            if _func_name(f)}
    reasons: list[str] = []
    if not str(row.get("query") or "").strip():
        reasons.append("empty_query")
    calls = row.get("calls") or []
    if not calls:
        reasons.append("no_calls")
    for raw in calls:
        if not isinstance(raw, Mapping):
            reasons.append("malformed_call")
            continue
        if "name" in raw:
            name = str(raw.get("name") or "")
            args = raw.get("args") or raw.get("arguments") or {}
        elif len(raw) == 1:
            name, args = next(iter(raw.items()))
        else:
            reasons.append("malformed_call")
            continue
        func = docs.get(name)
        if func is None:
            reasons.append("unknown_tool:%s" % name)
            continue
        if not isinstance(args, Mapping):
            reasons.append("args_not_object:%s" % name)
            continue
        for param in _required(func):
            if param not in args or args[param] in (None, ""):
                reasons.append("missing:%s.%s" % (name, param))
    return (not reasons), reasons


class APIGenMT:
    """Agentic human/agent interplay over a caller-supplied catalogue."""

    def __init__(self, functions: Iterable[Mapping[str, Any]],
                 seed: int = 7, max_turns: int = 3):
        self.functions = [dict(f) for f in functions if _func_name(f)]
        self.by_name = {_func_name(f): f for f in self.functions}
        self.rng = random.Random(seed)
        self.max_turns = max(1, int(max_turns))

    def _result(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        fields = _return_fields(self.by_name[name])
        value = args.get(next(iter(_required(self.by_name[name])), ""),
                         "ok")
        return {"tool": name, "ok": True,
                "result": {field: value if index == 0 else "sample"
                           for index, field in enumerate(fields)}}

    def _human_goal(self, names: Iterable[str]) -> tuple[str, str, dict]:
        names = list(names)
        name = self.rng.choice(names)
        func = self.by_name[name]
        args = _args_for(func, self.rng)
        text = "Please call %s with %s." % (
            name, ", ".join("%s=%r" % item for item in args.items()) or "no args")
        return name, text, args

    def episode(self, depth: int = 2) -> list[dict[str, Any]]:
        depth = max(1, min(int(depth), self.max_turns))
        names = sorted(self.by_name)
        rows: list[dict[str, Any]] = []
        previous: list[Any] = []
        name, text, args = self._human_goal(names)
        for turn in range(depth):
            if turn:
                # The simulated human follows up using the previous result.
                name, text, args = self._human_goal(names)
                text = "Using the previous result, " + text[0].lower() + text[1:]
            call = {"name": name, "args": args}
            query = compose_query(text, previous=previous)
            result = self._result(name, args)
            row = {"query": query, "functions": list(self.functions),
                   "calls": [call],
                   "state_before": {"turn": turn, "previous": list(previous),
                                    "pending": []},
                   "observation": result,
                   "state_after": {"turn": turn + 1,
                                   "previous": [result], "pending": []},
                   "success": True, "negative_kind": None}
            ok, _reasons = verify_row(row, self.functions)
            if not ok:
                break
            rows.append(row)
            previous = [result]
        return rows

    def synthesize(self, count: int = 5, depth: int = 2
                   ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for _ in range(max(0, int(count))):
            rows.extend(self.episode(depth=depth))
        return rows


def build_api_graph(functions: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Directed graph: tool output fields -> tools accepting those parameters."""
    docs = [dict(f) for f in functions if _func_name(f)]
    consumers: dict[str, list[str]] = {}
    for func in docs:
        for param in _properties(func):
            consumers.setdefault(str(param).lower(), []).append(_func_name(func))
    graph: dict[str, list[str]] = {}
    for func in docs:
        name = _func_name(func)
        edges = []
        for field in _return_fields(func):
            for consumer in consumers.get(field.lower(), []):
                if consumer != name:
                    edges.append(consumer)
        graph[name] = sorted(set(edges))
    return graph


def generate_tool_chains(functions: Iterable[Mapping[str, Any]],
                         max_length: int = 2) -> list[tuple[str, ...]]:
    """Chains following the API graph; falls back to ordered pairs."""
    docs = [dict(f) for f in functions if _func_name(f)]
    names = [_func_name(f) for f in docs]
    graph = build_api_graph(docs)
    chains: list[tuple[str, ...]] = []
    max_length = max(1, int(max_length))
    for first in names:
        for second in graph.get(first, []):
            if second != first:
                chains.append((first, second))
    if max_length > 2:
        chains = [c for c in chains]
    if not chains:
        for first in names:
            for second in names:
                if first != second:
                    chains.append((first, second))
    return sorted(set(chains))


class FunReasonMT:
    """Environment-API graph synthesis for dependency-shaped MT rows."""

    def __init__(self, functions: Iterable[Mapping[str, Any]], seed: int = 11):
        self.functions = [dict(f) for f in functions if _func_name(f)]
        self.by_name = {_func_name(f): f for f in self.functions}
        self.rng = random.Random(seed)

    def chain_rows(self, chain: tuple[str, ...]) -> list[dict[str, Any]]:
        if len(chain) < 2:
            return []
        first, second = chain[0], chain[1]
        first_doc, second_doc = self.by_name.get(first), self.by_name.get(second)
        if first_doc is None or second_doc is None:
            return []
        first_args = _args_for(first_doc, self.rng)
        result = {"tool": first,
                  "result": {field: "sample" for field in _return_fields(first_doc)}}
        # Bind a shared output/input field when the graph made this pair.
        override = {}
        for param in _properties(second_doc):
            if any(field.lower() == param.lower()
                   for field in _return_fields(first_doc)):
                override[param] = result["result"].get(
                    next((field for field in _return_fields(first_doc)
                          if field.lower() == param.lower()), "result"))
        second_args = _args_for(second_doc, self.rng, override=override)
        rows = []
        q1 = "Please call %s with %s." % (
            first, ", ".join("%s=%r" % item for item in first_args.items()))
        r1 = {"query": compose_query(q1),
              "functions": list(self.functions),
              "calls": [{"name": first, "args": first_args}],
              "state_before": {"turn": 0, "previous": [], "pending": []},
              "observation": result,
              "state_after": {"turn": 1, "previous": [result], "pending": []},
              "success": True, "negative_kind": None}
        if verify_row(r1, self.functions)[0]:
            rows.append(r1)
        q2 = ("Using the %s result, call %s with %s." %
              (first, second, ", ".join("%s=%r" % item
                                        for item in second_args.items())))
        r2 = {"query": compose_query(q2, previous=[result]),
              "functions": list(self.functions),
              "calls": [{"name": second, "args": second_args}],
              "state_before": {"turn": 0, "previous": [result],
                               "pending": []},
              "observation": result,
              "state_after": {"turn": 1, "previous": [result],
                              "pending": []},
              "success": True, "negative_kind": None}
        if verify_row(r2, self.functions)[0]:
            rows.append(r2)
        return rows

    def synthesize(self, count: int = 5) -> list[dict[str, Any]]:
        chains = generate_tool_chains(self.functions)
        if not chains:
            return []
        rows: list[dict[str, Any]] = []
        for index in range(max(0, int(count))):
            rows.extend(self.chain_rows(chains[index % len(chains)]))
        return rows


def contrastive_rows(row: Mapping[str, Any],
                     functions: Iterable[Mapping[str, Any]]
                     ) -> list[dict[str, Any]]:
    """Negative variants of a positive transition row.

    Produces wrong-tool, missing-argument and extra-call negatives; each is
    tagged with ``negative_kind`` so a state-transition trainer can weight
    the failure mode it needs.  The source rows use the same JSON shape.
    """
    base = json.loads(json.dumps(dict(row)))
    calls = base.get("calls") or []
    if not calls:
        return []
    docs = [dict(f) for f in functions if _func_name(f)]
    names = [_func_name(f) for f in docs]
    negatives = []

    first = calls[0]
    if "name" in first:
        current = str(first.get("name") or "")
        replacement = next((name for name in names if name != current), "")
        if replacement:
            wrong = json.loads(json.dumps(base))
            wrong["calls"][0]["name"] = replacement
            wrong["calls"][0]["args"] = {}
            wrong.update(success=False, negative_kind="wrong_method")
            negatives.append(wrong)

    func = next((f for f in docs
                 if _func_name(f) == first.get("name")), None)
    if func is not None and _required(func):
        missing = json.loads(json.dumps(base))
        drop = _required(func)[0]
        if "name" in missing["calls"][0]:
            missing["calls"][0]["args"].pop(drop, None)
            missing.update(success=False, negative_kind="missing_argument")
            negatives.append(missing)

    extra = json.loads(json.dumps(base))
    extra["calls"] = list(extra["calls"]) + [json.loads(json.dumps(first))]
    extra.update(success=False, negative_kind="extra_call")
    negatives.append(extra)
    return negatives


def verify_controller_row(row: Mapping[str, Any],
                          functions: Iterable[Mapping[str, Any]] | None = None
                          ) -> tuple[bool, list[str]]:
    """Verify a controller row including no-call and state contracts."""
    from organ.dialogue_state import DialogueState
    from organ.mt_state_contract import validate_state_dict

    reasons: list[str] = []
    if not str(row.get("query") or "").strip():
        reasons.append("empty_query")
    docs = [dict(f) for f in (functions or row.get("functions") or [])
            if _func_name(f)]
    if not docs:
        reasons.append("no_functions")
    mode = str(row.get("mode") or "")
    calls = row.get("calls") or []
    if mode == "call":
        if not calls:
            reasons.append("call_has_no_calls")
        ok, why = verify_row(row, docs)
        if not ok:
            reasons.extend(why)
    elif mode in ("no_call", "need_slot", "need_method", "repair"):
        if calls:
            reasons.append("non_call_mode_has_calls")
    else:
        reasons.append("bad_mode")
    state = row.get("state") or {}
    reasons.extend("state:" + e for e in validate_state_dict(state))
    try:
        state_obj = DialogueState.from_dict(state)
        if mode == "need_slot" and not (
                state_obj.pending
                or (state_obj.goal is not None
                    and state_obj.goal.missing())):
            reasons.append("need_slot_without_missing_slot")
        if mode == "need_method" and not any(
                v == "missing" for v in state_obj.availability.values()):
            reasons.append("need_method_without_missing_method")
    except Exception as exc:
        reasons.append("state_parse:%s" % type(exc).__name__)
    return (not reasons), reasons


class LongConversationMT:
    """Synthesize 20-40 turn open-schema conversations with state continuity.

    The generator covers missing slots, missing tools, revisions, goal
    switches, stale ordering references, no-call statements, and tool errors.
    Rows carry the pre-turn DialogueState snapshot and controller labels.
    """

    def __init__(self, functions: Iterable[Mapping[str, Any]],
                 seed: int = 31, max_turns: int = 40):
        self.functions = [dict(f) for f in functions if _func_name(f)]
        self.by_name = {_func_name(f): f for f in self.functions}
        self.rng = random.Random(seed)
        self.max_turns = max(1, int(max_turns))

    def _result(self, name: str, args: Mapping[str, Any]) -> dict:
        fields = _return_fields(self.by_name[name])
        first = next(iter(_required(self.by_name[name])), "")
        value = args.get(first, "ok")
        return {"tool": name, "ok": True,
                "result": {field: value if i == 0 else "sample"
                           for i, field in enumerate(fields)}}

    def _row(self, state, text, calls, mode, user_act, flags=None,
             offered=None, observation=None):
        from organ.mt_plan import compose_query
        query = compose_query(
            str(text or ""), previous=list(state.recent_results[-2:]),
            pending=[p.text for p in state.pending if p.status == "open"],
            state_lines=state.summary().splitlines())
        row = {
            "query": query,
            "functions": [dict(f) for f in (offered or self.functions)],
            "calls": list(calls or []),
            "state": state.to_dict(),
            "state_summary": state.summary(),
            "mode": mode,
            "user_act": user_act,
            "observation": observation,
            "success": True,
            "source": "synthetic-open",
            "metadata": {"flags": sorted(set(flags or ()))},
        }
        ok, _why = verify_controller_row(row, self.functions)
        return row if ok else None

    def _call(self, state, name, args, text, flags=None, offered=None):
        state.observe_user(text)
        row = self._row(state, text, [{"name": name, "args": dict(args)}],
                        "call", "request", flags=flags, offered=offered)
        if row is not None:
            result = self._result(name, args)
            state.record_call(name, dict(args), result)
        return row

    def episode(self, length: int = 24) -> list[dict]:
        from organ.dialogue_state import DialogueState

        length = max(8, min(int(length), self.max_turns))
        names = sorted(self.by_name)
        if not names:
            return []
        state = DialogueState()
        rows: list[dict] = []
        f1_name = self.rng.choice(names)
        f1 = self.by_name[f1_name]
        req = list(_required(f1))
        args1 = _args_for(f1, self.rng)
        # Missing-slot -> later answer scenario.
        if req and len(req) >= 1:
            missing = req[0]
            partial = {k: v for k, v in args1.items() if k != missing}
            text = "Please use %s with %s." % (
                f1_name, ", ".join("%s=%r" % kv for kv in partial.items())
                or "the details I will give later")
            state.observe_user(text)
            state.set_goal(text, method=f1_name, required=req, slots=partial)
            state.add_pending(text, missing=(missing,), method=f1_name)
            row = self._row(state, text, [], "need_slot", "need_info",
                            flags={"missing_slot"})
            if row:
                rows.append(row)
            value = _literal(f1, missing, self.rng)
            answer = "Use %s for %s." % (value, missing)
            state.observe_user(answer)
            state.update_slot(missing, value, source="user")
            state.clear_pending()
            row = self._call(state, f1_name, args1, answer,
                             flags={"slot_supplied"})
            if row:
                rows.append(row)
        # A real call plus no-call statement.
        if not args1:
            args1 = {}
        row = self._call(state, f1_name, args1,
                         "Please handle %s." % f1_name,
                         flags={"first_call"})
        if row:
            rows.append(row)
        state.observe_user("Thanks, that is noted.")
        row = self._row(state, "Thanks, that is noted.", [], "no_call",
                        "statement", flags={"no_call"})
        if row:
            rows.append(row)
        # Revision of a required argument.
        if req:
            param = req[-1]
            old = args1.get(param, "old")
            new = _literal(f1, param, self.rng)
            if str(new) == str(old):
                new = str(old) + "_new"
            revised = dict(args1)
            revised[param] = new
            text = "Actually, change %s to %r and do it again." % (param, new)
            state.observe_user(text)
            state.update_slot(param, new, source="user")
            row = self._call(state, f1_name, revised, text,
                             flags={"revision"})
            if row:
                rows.append(row)
        # Missing-tool interval: h is in the library but not offered yet.
        h_name = next((n for n in names if n != f1_name), f1_name)
        h = self.by_name[h_name]
        h_args = _args_for(h, self.rng)
        offered = [f for n, f in self.by_name.items() if n != h_name]
        text = "Please use %s." % h_name
        state.observe_user(text)
        state.set_goal(text, method=h_name)
        state.observe_availability([h_name], offered=False)
        state.add_pending(text, method=h_name)
        row = self._row(state, text, [], "need_method", "request",
                        flags={"missing_method"}, offered=offered)
        if row:
            rows.append(row)
        state.observe_user("The tool is available now; go ahead.")
        state.observe_availability([h_name], offered=True)
        state.clear_pending()
        row = self._call(state, h_name, h_args,
                         "The tool is available now; go ahead.",
                         flags={"method_supplied"})
        if row:
            rows.append(row)
        # Goal switch.
        g_name = next((n for n in names if n not in (f1_name, h_name)),
                      f1_name)
        g = self.by_name[g_name]
        g_args = _args_for(g, self.rng)
        text = "Forget that; switch to %s." % g_name
        state.observe_user(text)
        state.set_goal(text, method=g_name)
        row = self._call(state, g_name, g_args, text,
                         flags={"goal_switch"})
        if row:
            rows.append(row)
        # Stale per-kind ordering reference; requires a schema parameter whose
        # kind is tracked by the ledger.
        try:
            from organ.dialogue_state import _entity_kind
            tracked = None
            for fn in self.functions:
                for p in _required(fn):
                    kind = _entity_kind(p)
                    if kind:
                        tracked = (fn, p, kind)
                        break
                if tracked:
                    break
            if tracked:
                fn, p, kind = tracked
                state.record_call("lookup_items", {},
                                  {p: ["first_value", "second_value"]})
                text = "Use the first %s from the earlier lookup." % kind
                state.observe_user(text)
                state.set_goal(text, method=_func_name(fn),
                               required=_required(fn))
                state.update_slot(p, "first_value", source="ledger_ordinal")
                args = _args_for(fn, self.rng)
                args[p] = "first_value"
                row = self._call(state, _func_name(fn), args, text,
                                 flags={"stale_reference"})
                if row:
                    rows.append(row)
        except Exception:
            pass
        # Tool error followed by recovery.
        e_name = f1_name
        e_args = dict(args1)
        text = "Try %s again." % e_name
        state.observe_user(text)
        state.record_call(e_name, e_args, "Error: not found")
        row = self._row(state, text, [], "no_call", "statement",
                        flags={"tool_error"})
        if row:
            rows.append(row)
        # Fill out long conversations with safe calls and no-call turns.
        i = 0
        while len(rows) < length:
            fn_name = names[i % len(names)]
            fn = self.by_name[fn_name]
            args = _args_for(fn, self.rng)
            if i % 3 == 0:
                text = "Please also handle %s." % fn_name
                row = self._call(state, fn_name, args, text,
                                 flags={"long_filler"})
            else:
                text = "Thanks, note that for later."
                state.observe_user(text)
                row = self._row(state, text, [], "no_call", "statement",
                                flags={"long_filler"})
            if row:
                rows.append(row)
            i += 1
        return rows[:length]

    def synthesize(self, count: int = 4, length: int = 24) -> list[dict]:
        rows: list[dict] = []
        for _ in range(max(0, int(count))):
            rows.extend(self.episode(length=length))
        return rows


def _load_functions(path: str) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and "functions" in data:
        data = data["functions"]
    if not isinstance(data, list):
        raise SystemExit("functions file must be a JSON list or {'functions': [...]}")
    return [dict(item) for item in data]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functions", help="JSON list of function documents")
    parser.add_argument("--out", help="write rows JSONL here")
    parser.add_argument("--kind", choices=["apigen", "funreason", "both"],
                        default="both")
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    functions = _load_functions(args.functions) if args.functions else []
    if not functions:
        raise SystemExit("--functions is required")
    rows = []
    if args.kind in ("apigen", "both"):
        rows.extend(APIGenMT(functions).synthesize(count=args.count))
    if args.kind in ("funreason", "both"):
        rows.extend(FunReasonMT(functions).synthesize(count=args.count))
    text = "\n".join(json.dumps(row, sort_keys=True) for row in rows)
    if args.out:
        Path(args.out).write_text(text + ("\n" if text else ""))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
