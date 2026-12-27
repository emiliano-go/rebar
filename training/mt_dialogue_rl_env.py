"""Multi-turn RL environment with a scripted user and mock API state.

The single-turn env in ``training.mt_rl_env`` scores one structured call.
This module adds the missing dialogue loop for the RL stage:

* a scripted user simulator that issues the next open-corpus turn (and
  repeats/replies when the agent clarifies instead of calling a tool);
* a deterministic mock executor whose state is compared at episode end, like
  the official checker's final-state match;
* an order-insensitive tool multiset check, schema legality for every call,
  and explicit extra-call / illegal-call penalties;
* optional read-only extras tolerated when the expected final state matches.

Rows may be built from ``training.mt_synthesis.APIGenMT.episode`` or passed
as a list of per-turn open-schema rows.  No BFCL episode or gold call is read.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterable

from training.mt_rl_env import MockResult, normalize_call
from training.mt_synthesis import APIGenMT

_READ_ONLY_PREFIXES = (
    "get_", "list_", "search_", "find_", "read_", "lookup_", "query_",
    "view_", "fetch_", "retrieve_", "check_", "count_", "describe_",
    "show_", "status", "info",
)
_READ_ONLY_WORDS = (
    "retrieve", "fetch", "search", "find", "look up", "list ", "get ",
    "read ", "return ", "query ", "show ", "describe ",
)


def _call_key(call: dict[str, Any]) -> tuple[str, str]:
    return (call["name"],
            json.dumps(call["args"], sort_keys=True, default=str))


def _unpack_key(key: tuple[str, str]) -> dict[str, Any]:
    return {"name": key[0], "args": json.loads(key[1])}


def is_read_only(name: str, function: dict[str, Any] | None = None) -> bool:
    """Conservative read-only guess from the tool name/description."""
    low = str(name or "").lower()
    if low.startswith(_READ_ONLY_PREFIXES):
        return True
    desc = str((function or {}).get("description") or "").lower().strip()
    return desc.startswith(_READ_ONLY_WORDS)


def _user_text(query: Any) -> str:
    text = str(query or "")
    marker = text.rfind("User: ")
    if marker >= 0:
        text = text[marker + len("User: "):]
    return " ".join(text.split())


class MockAPI:
    """Persistent deterministic tool state shared across dialogue turns."""

    def __init__(self, functions: Iterable[dict[str, Any]]):
        self.functions = {
            str(fn.get("name")): fn for fn in functions
            if isinstance(fn, dict) and fn.get("name")}
        self.state: dict[tuple[str, str], Any] = {}
        self.history: list[MockResult] = []

    def check_call(self, call: dict[str, Any]) -> list[str]:
        why: list[str] = []
        fn = self.functions.get(call["name"])
        if fn is None:
            return ["unknown_tool"]
        params = fn.get("parameters") or {}
        if not isinstance(params, dict):
            params = {}
        required = params.get("required") or fn.get("required") or ()
        for param in required:
            if param not in call["args"] or call["args"][param] in (None, ""):
                why.append("missing:%s.%s" % (call["name"], param))
        props = params.get("properties") or {}
        for key in call["args"]:
            if props and key not in props:
                why.append("unknown_arg:%s.%s" % (call["name"], key))
        for key, value in call["args"].items():
            decl = props.get(key) if isinstance(props, dict) else None
            if not isinstance(decl, dict):
                continue
            typ = str(decl.get("type") or "").lower()
            if typ in ("integer", "int") and not isinstance(value, int):
                why.append("type:%s.%s" % (call["name"], key))
            elif typ in ("number", "float") and not isinstance(
                    value, (int, float)):
                why.append("type:%s.%s" % (call["name"], key))
            elif typ in ("boolean", "bool") and not isinstance(value, bool):
                why.append("type:%s.%s" % (call["name"], key))
        return why

    def _result_value(self, call: dict[str, Any]) -> dict[str, Any]:
        fn = self.functions.get(call["name"]) or {}
        fields = fn.get("returns") or fn.get("output") or {}
        props = (fields.get("properties") if isinstance(fields, dict)
                 else None) or {}
        if props:
            first_arg = next(iter(call["args"].values()), "ok")
            return {str(k): (first_arg if i == 0 else "sample")
                    for i, k in enumerate(props)}
        return {"result": "ok"}

    def execute(self, call: dict[str, Any]) -> MockResult:
        why = self.check_call(call)
        if why:
            result = MockResult(call["name"], False, {},
                                ";".join(why))
        else:
            value = self._result_value(call)
            self.state[_call_key(call)] = value
            result = MockResult(call["name"], True, value)
        self.history.append(result)
        return result

    def snapshot(self) -> dict[tuple[str, str], Any]:
        return {k: v for k, v in self.state.items()}


class ScriptedUser:
    """Replay a generated episode's user turns and expected calls."""

    def __init__(self, turns: list[dict[str, Any]]):
        self.turns = list(turns)
        self.index = 0
        self.retries = 0
        self.max_retries = 1

    @property
    def done(self) -> bool:
        return self.index >= len(self.turns)

    def current(self) -> dict[str, Any] | None:
        return self.turns[self.index] if not self.done else None

    def observe(self, mode: str, calls: list[dict[str, Any]]) -> None:
        """Advance or hold the scripted turn after the agent acts."""
        turn = self.current()
        if turn is None:
            return
        expected = [c for c in (normalize_call(x)
                                for x in (turn.get("calls") or [])) if c]
        if expected and not calls and self.retries < self.max_retries:
            self.retries += 1
            return
        self.index += 1
        self.retries = 0

    def reply(self) -> str:
        """Text the user simulator emits for the next agent observation."""
        turn = self.current()
        if turn is None:
            return "Thanks, that is all."
        base = _user_text(turn.get("query"))
        return base if self.retries == 0 else (
            base + " Please go ahead and use the tools.")


def _turn_from_row(row: dict[str, Any]) -> dict[str, Any]:
    calls = [c for c in (normalize_call(x)
                         for x in (row.get("calls") or [])) if c]
    return {
        "query": row.get("query") or "",
        "functions": row.get("functions") or [],
        "calls": calls,
        "mode": str(row.get("mode") or ("call" if calls else "direct")),
    }


def episode_from_turn_rows(rows: Iterable[dict[str, Any]]) -> list[dict]:
    return [_turn_from_row(r) for r in rows]


def synthesize_episodes(functions: Iterable[dict[str, Any]], count: int = 20,
                        depth: int = 2, seed: int = 23) -> list[list[dict]]:
    """Build multi-turn episodes from the open APIGenMT generator."""
    gen = APIGenMT(list(functions), seed=seed, max_turns=max(1, depth))
    episodes = []
    for index in range(max(0, int(count))):
        turns = gen.episode(depth=depth)
        if turns:
            episodes.append(episode_from_turn_rows(turns))
        _ = index
    return episodes


class MultiTurnOpenEnv:
    """Episode runner; reward matches final state, tools, legality, extras."""

    def __init__(self, turns: list[dict[str, Any]]):
        self.turns = [_turn_from_row(t) for t in turns]
        functions = {}
        for turn in self.turns:
            for fn in turn.get("functions") or []:
                if isinstance(fn, dict) and fn.get("name"):
                    functions.setdefault(str(fn["name"]), fn)
        self.api = MockAPI(functions.values())
        self.user = ScriptedUser(self.turns)
        self.expected = [
            c for turn in self.turns for c in turn.get("calls") or []]
        self.got: list[dict[str, Any]] = []
        self.illegal: list[str] = []
        self.turn_index = 0
        self._expected_state = self._gold_state()

    def _gold_state(self) -> dict[tuple[str, str], Any]:
        gold = MockAPI(self.api.functions.values())
        for call in self.expected:
            gold.execute({"name": call["name"], "args": dict(call["args"])})
        return gold.snapshot()

    def reset(self) -> str:
        self.api = MockAPI(self.api.functions.values())
        self.user = ScriptedUser(self.turns)
        self.got = []
        self.illegal = []
        self.turn_index = 0
        return self.user.reply()

    def functions_for_turn(self) -> list[dict[str, Any]]:
        turn = self.user.current()
        return list(turn.get("functions") or []) if turn else []

    def step(self, mode: str, calls: Iterable[dict[str, Any]]
             ) -> tuple[str, float, bool, dict[str, Any]]:
        clean = [c for c in (normalize_call(x) for x in calls) if c]
        turn = self.user.current()
        expected_now = list((turn or {}).get("calls") or [])
        for call in clean:
            result = self.api.execute(call)
            if not result.ok:
                self.illegal.append(result.error)
            self.got.append(call)
        # A turn's action is legal for its mode when the offered tools cover
        # every call; unknown tools are already collected in ``illegal``.
        if expected_now and not clean and mode == "call":
            self.illegal.append("empty_call_mode")
        self.user.observe(mode, clean)
        self.turn_index += 1
        done = self.user.done
        reward, info = self.compute_reward()
        if not done:
            # Terminal-only reward: an intermediate turn cannot be compared
            # against the full episode's expected multiset without
            # penalising calls that are still to come.  The final-state /
            # tool / legality check is the checker-style terminal reward.
            reward = 0.0
            info = {**info, "terminal": False, "turn": self.turn_index}
        else:
            info = {**info, "terminal": True, "turn": self.turn_index}
        return self.user.reply(), float(reward), done, info

    def compute_reward(self) -> tuple[float, dict[str, Any]]:
        expected_counter = Counter(_call_key(c) for c in self.expected)
        got_counter = Counter(_call_key(c) for c in self.got)
        tool_exact = expected_counter == got_counter

        state_match = True
        for key, value in self._expected_state.items():
            if self.api.state.get(key) != value:
                state_match = False
                break

        total = len(self.got)
        illegal_calls = len(self.illegal)
        legal_fraction = (
            (total - illegal_calls) / total if total else 1.0)
        extra_count = max(0, sum((got_counter - expected_counter).values()))
        missing_count = max(0, sum((expected_counter - got_counter).values()))
        extra_read_only = 0
        extra_mutating = 0
        for key, count in (got_counter - expected_counter).items():
            call = _unpack_key(key)
            fn = self.api.functions.get(call["name"])
            if is_read_only(call["name"], fn):
                extra_read_only += count
            else:
                extra_mutating += count
        success = bool(state_match and tool_exact and not illegal_calls)
        reward = 0.0
        if success:
            reward += 2.0
        reward += 0.75 * float(state_match)
        reward += 0.75 * float(tool_exact)
        reward += 0.50 * legal_fraction
        reward -= 0.15 * extra_read_only
        reward -= 0.30 * extra_mutating
        reward -= 0.10 * missing_count
        reward -= 0.20 * illegal_calls
        info = {
            "success": success,
            "state_match": state_match,
            "tool_exact": tool_exact,
            "legal_fraction": legal_fraction,
            "illegal_calls": illegal_calls,
            "extra_calls": extra_count,
            "extra_read_only": extra_read_only,
            "extra_mutating": extra_mutating,
            "missing_calls": missing_count,
            "why": list(self.illegal[:8]),
        }
        return reward, info
