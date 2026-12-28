import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_call_is_logged_with_arguments_results_errors_and_no_secrets(tmp_path):
    code = """
from organ.graph import calltrace
assert calltrace.install()
calltrace.set_turn("t1")
from organ.internal import math_organ
math_organ.solve("what is 21% of 200?")
from organ.graph.operations import OPS
from organ.internal import steps
try:
    steps.run("nope", {}, steps.World())
except KeyError:
    pass
steps.run("add", {"a": "sk-abcdefghijklmnopqrstuvwx", "b": "2"}, steps.World())
"""
    env = dict(os.environ, REBAR_GRAPH_TRACE_DIR=str(tmp_path), REBAR_GRAPH_TRACE_CALLS="1",
               PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=ROOT)
    rows = [json.loads(x) for f in tmp_path.glob("calls-*.jsonl") for x in f.read_text().splitlines()]
    calls = {r["id"]: r for r in rows if r["type"] == "call"}
    ends = {r["id"]: r for r in rows if r["type"] != "call"}
    assert set(calls) == set(ends)
    solve = next(r for r in calls.values() if ":solve:" in r["fn"] and "math_organ" in r["fn"])
    assert solve["turn"] == "t1" and solve["args"]["text"] == "what is 21% of 200?"
    assert any(r["parent"] == solve["id"] for r in calls.values())
    assert any(r["type"] == "error" and "KeyError" in r["error"] for r in ends.values())
    assert "abcdefghijklmnop" not in json.dumps(rows)
