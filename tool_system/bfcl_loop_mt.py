"""BFCL v4 multi-turn through the big loop, as a client would drive it: messages and tools go in,
calls come out, the simulated tools run them, the results go back in. The loop is told neither the
category nor that this is a benchmark. Prints counts only, never a question or an answer.

    python tool_system/bfcl_loop_mt.py --each 10 --part 0 --parts 4 --json OUT

`--each`: entries of each category, drawn by the hash of their ids.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import tempfile
import time
from pathlib import Path

STEPS = 20      # the official limit
MORE = "I have updated some more functions you can choose from. What about now?"       # the official words


class _Quiet:
    """The trace: only how often each stage decided what, no words."""
    turn_id = ""

    def __init__(self) -> None:
        self.count: collections.Counter = collections.Counter()

    def decision(self, node, status, value="", **_k):
        if node == "call_head":
            self.count["%s %s" % (status, "none" if value == "none" else "some")] += 1

    def __getattr__(self, _name):
        return lambda *_a, **_k: None


def _tool(doc: dict) -> dict:
    return {"type": "function", "function": {k: doc[k] for k in ("name", "description", "parameters")}}


def episode(entry: dict, funcs: list, holdout: dict, ctl, run, trace) -> list[list[list[str]]]:
    """The calls of each turn, step by step."""
    import api_big_loop
    from bfcl_runner import format_call

    messages: list[dict] = []
    tools, decoded = [_tool(f) for f in funcs], []
    for at, said in enumerate(entry["question"]):
        if at in holdout:
            tools = tools + [_tool(f) for f in holdout[at]]
            said = [{"role": "user", "content": MORE}]
        messages.extend(copy.deepcopy(said))
        steps: list[list[str]] = []
        for _ in range(STEPS):
            reply = api_big_loop.turn({"messages": copy.deepcopy(messages), "tools": tools}, ctl, "bench", trace, chat=entry["id"])
            calls = reply.get("tool_calls") or []
            messages.append({"role": "assistant", "content": str(reply.get("content") or ""), **({"tool_calls": calls} if calls else {})})
            if not calls:
                break
            made = [format_call(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]
            steps.append(made)
            for call, result in zip(calls, run(made)):
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        decoded.append(steps)
    return decoded


def shape(got: list, want: list) -> str:
    """How the first wrong turn went wrong, in counts and names: nothing of the entry itself."""
    names = lambda calls: collections.Counter(c.split("(")[0] for c in calls)
    flat = [c for step in got for c in step]
    if not flat and want:
        return "no call"
    if flat and not want:
        return "called when nothing should be"
    a, b = names(flat), names(want)
    if a == b:
        return "right functions, other values"
    if not b - a:
        return "calls too many"
    if not a - b:
        return "calls missing"
    return "wrong function"


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--each", type=int, default=10)
    args.add_argument("--part", type=int, default=0)
    args.add_argument("--parts", type=int, default=1)
    args.add_argument("--check", action="store_true", help="score the right answers themselves: every entry must pass")
    args.add_argument("--json", type=Path, required=True)
    a = args.parse_args()
    import os

    import bfcl_v4_official
    bfcl_v4_official.V3._prepare_bfcl()
    bfcl_v4_official.install_v4_checker_shims()
    from bfcl_isolation import reset_mock_defaults, snapshot_mock_defaults
    from bfcl_runner import _multi_turn_functions
    from bfcl_support import MULTI_TURN, load_instances
    snapshot_mock_defaults()
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
    from rebartools import tool_ctl

    data = os.environ["BFCL_OFFICIAL_DATA"]
    chosen = []
    for category in MULTI_TURN:
        entries = load_instances(os.path.join(data, "BFCL_v4_%s.json" % category))
        answers = {r["id"]: r["ground_truth"] for r in load_instances(os.path.join(data, "possible_answer", "BFCL_v4_%s.json" % category))}
        entries.sort(key=lambda e: hashlib.sha1(e["id"].encode()).hexdigest())
        chosen += [(category, e, answers[e["id"]]) for e in entries[:a.each]]
    rows = []
    for category, entry, want in chosen[a.part::a.parts]:
        reset_mock_defaults()
        funcs, holdout = _multi_turn_functions(entry, data)
        began = time.time()

        def run(calls, entry=entry, category=category):
            return execute_multi_turn_func_call(calls, entry["initial_config"], entry["involved_classes"], "rebar_loop",
                                                entry["id"], long_context="long_context" in category)[0]
        quiet = _Quiet()
        row = {"category": category, "ok": False}
        try:
            decoded = [[w] if w else [] for w in want] if a.check else episode(entry, funcs, holdout, None if a.check else tool_ctl.ToolCtl(user="bench", data=tempfile.mkdtemp()), run, quiet)
            row["ok"] = bool(multi_turn_checker(decoded, want, entry, category, "rebar_loop_check").get("valid"))
            row["turns"] = [shape(g, w) if sorted(c for s in g for c in s) != sorted(w) else "same" for g, w in zip(decoded, want)]
        except Exception as exc:        # counted as wrong, and named
            row["crashed"] = "%s: %s" % (type(exc).__name__, str(exc)[:120])
        row["stages"] = dict(quiet.count)
        row["s"] = round(time.time() - began, 1)
        rows.append(row)
        a.json.write_text(json.dumps(rows))
        print("%s %s %.0fs" % (category, "right" if row["ok"] else row.get("crashed", "wrong"), row["s"]), flush=True)


if __name__ == "__main__":
    main()
