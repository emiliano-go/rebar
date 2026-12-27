"""Open-schema MT environment for RL on the structured planner head.

The environment is deliberately benchmark-free: rows come from open multi-turn
corpora or ``training/mt_synthesis.py`` and every action is verified against
the supplied function schemas before it can earn reward.  BFCL files are never
loaded here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.mt_synthesis import verify_row


def normalize_call(raw: Any) -> dict[str, Any] | None:
    """Return ``{"name": ..., "args": {...}}`` from either planner spelling."""
    if not isinstance(raw, dict):
        return None
    if "name" in raw:
        name = str(raw.get("name") or "")
        args = raw.get("args") or raw.get("arguments") or {}
    elif len(raw) == 1:
        name, args = next(iter(raw.items()))
        name = str(name)
    else:
        return None
    if not name or not isinstance(args, dict):
        return None
    return {"name": name, "args": dict(args)}


@dataclass
class MockResult:
    tool: str
    ok: bool
    value: dict[str, Any]
    error: str = ""


class OpenMTEnv:
    """Deterministic mock API environment for one open-schema turn."""

    def __init__(self, row: dict[str, Any], expected_mode: str = "call"):
        self.row = row
        self.functions = {
            str(fn.get("name")): fn for fn in (row.get("functions") or [])
            if isinstance(fn, dict) and fn.get("name")}
        self.expected_calls = [
            c for c in (normalize_call(x) for x in (row.get("calls") or []))
            if c is not None]
        self.expected_mode = expected_mode
        self.state: dict[str, Any] = {}
        self.history: list[MockResult] = []

    def reset(self) -> "OpenMTEnv":
        self.state = {}
        self.history = []
        return self

    def _check_call(self, call: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        fn = self.functions.get(call["name"])
        if fn is None:
            return ["unknown_tool"]
        params = fn.get("parameters") or {}
        if not isinstance(params, dict):
            params = {}
        required = params.get("required") or fn.get("required") or ()
        for param in required:
            if param not in call["args"] or call["args"][param] in (None, ""):
                reasons.append("missing:%s.%s" % (call["name"], param))
        props = params.get("properties") or {}
        for key in call["args"]:
            if props and key not in props:
                reasons.append("unknown_arg:%s.%s" % (call["name"], key))
        return reasons

    def execute(self, calls: list[dict[str, Any]]) -> list[MockResult]:
        results: list[MockResult] = []
        for call in calls:
            reasons = self._check_call(call)
            if reasons:
                result = MockResult(call["name"], False, {}, ";".join(reasons))
            else:
                fn = self.functions[call["name"]]
                fields = (fn.get("returns") or fn.get("output") or {})
                props = (fields.get("properties") if isinstance(fields, dict)
                         else None) or {}
                value = {str(k): call["args"].get(
                    next(iter(call["args"]), ""), "ok")
                    for k in props} or {"result": "ok"}
                result = MockResult(call["name"], True, value)
                self.state[call["name"]] = value
            results.append(result)
            self.history.append(result)
        return results

    @staticmethod
    def _call_key(call: dict[str, Any]) -> tuple[str, str]:
        return (call["name"], json.dumps(call["args"], sort_keys=True,
                                        default=str))

    def reward(self, calls: list[dict[str, Any]], mode: str) -> tuple[float, dict]:
        """Episode reward: verified success minus extra-call cost.

        Exact expected calls earn +2.0.  Extra calls cost 0.30 each, missing
        calls 0.25, argument errors 0.15, schema/mock failures 0.25, and
        abstaining on a call turn 0.60.  Success dominates any abstain path.
        A no-call turn is rewarded only when the row expects no tool call.
        """
        calls = [c for c in (normalize_call(x) for x in calls) if c]
        expected = self.expected_calls
        reasons: list[str] = []
        schema_errors = 0
        if calls:
            for result in self.execute(calls):
                if not result.ok:
                    schema_errors += 1
                    reasons.extend(result.error.split(";"))
        if not expected:
            if not calls:
                reward = 1.0 if mode != "call" else 0.2
                return reward, {"success": True, "extra_calls": 0,
                                "schema_errors": 0}
            return -0.30 * len(calls) - 0.25 * schema_errors, {
                "success": False, "extra_calls": len(calls),
                "schema_errors": schema_errors, "why": reasons}
        if not calls:
            return -0.60, {"success": False, "empty_calls": True}
        exp = [self._call_key(c) for c in expected]
        got = [self._call_key(c) for c in calls]
        exact = exp == got
        matched_names = sum(1 for e in exp
                            if any(g[0] == e[0] for g in got))
        extra = max(0, len(calls) - len(expected))
        missing = max(0, len(expected) - len(calls))
        arg_errors = 0
        for e_call in expected:
            hit = any(g_call["name"] == e_call["name"]
                      and json.dumps(g_call["args"], sort_keys=True,
                                     default=str)
                      == json.dumps(e_call["args"], sort_keys=True,
                                    default=str)
                      for g_call in calls)
            if not hit:
                arg_errors += 1
        reward = (2.0 if exact else 0.0)
        reward += 0.25 * matched_names / max(1, len(expected))
        reward -= 0.30 * extra + 0.25 * missing + 0.15 * arg_errors
        reward -= 0.25 * schema_errors
        if not calls:
            reward -= 0.60
        return reward, {"success": exact, "extra_calls": extra,
                        "missing_calls": missing, "arg_errors": arg_errors,
                        "schema_errors": schema_errors, "why": reasons}


def load_open_rows(paths: list[str], limit: int = 2000,
                   eval_data: str = "", synthesize: int = 0) -> list[dict]:
    """Load audited open rows; optionally append APIGenMT synthesis rows."""
    import random
    rows: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if str(row.get("source") or "") not in (
                        "apigen-mt", "open-single", "synthetic-open"):
                    continue
                calls = [c for c in (normalize_call(x)
                                     for x in (row.get("calls") or []))
                         if c]
                if len(calls) > 1:
                    continue
                if str(row.get("mode") or "call") not in (
                        "call", "clarify", "direct"):
                    continue
                if calls and not any(
                        fn.get("name") == calls[0]["name"]
                        for fn in (row.get("functions") or [])
                        if isinstance(fn, dict)):
                    continue
                rows.append(row)
                if limit and len(rows) >= limit:
                    break
        if limit and len(rows) >= limit:
            break
    if synthesize:
        from training.mt_synthesis import APIGenMT
        funcs = {}
        for row in rows:
            for fn in row.get("functions") or []:
                if isinstance(fn, dict) and fn.get("name"):
                    funcs.setdefault(str(fn["name"]), fn)
        try:
            exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
        except Exception:
            exclude = set()
        clean = {n: f for n, f in funcs.items()
                 if n not in exclude and sanitize_tool_name(n) not in exclude}
        names = list(clean)
        rng = random.Random(17)
        chosen = [clean[n] for n in rng.sample(names, min(len(names), 40))]
        if chosen:
            rows.extend(APIGenMT(chosen, seed=23).synthesize(
                count=min(int(synthesize), 500), depth=1))
    return rows
