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
    env = dict(os.environ, REBAR_OBSERVE_DIR=str(tmp_path), REBAR_OBSERVE="info,calls=trace",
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


def _trace(tmp_path, extra_env=None):
    code = """
from organ.graph import calltrace
assert calltrace.install()
calltrace.set_turn("t1")
from organ.internal import steps
steps.run("add", {"a": "21", "b": "2"}, steps.World())
"""
    env = dict(os.environ, REBAR_OBSERVE_DIR=str(tmp_path), REBAR_OBSERVE="info,calls=trace",
               PYTHONPATH=str(ROOT))
    env.update(extra_env or {})
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=ROOT)
    return [json.loads(x) for f in tmp_path.glob("calls-*.jsonl")
            for x in f.read_text().splitlines()]


def test_default_traces_moves_and_organ_entries_not_helpers(tmp_path):
    rows = _trace(tmp_path / "default")
    calls = [r["fn"] for r in rows if r["type"] == "call"]
    assert any("organ/internal/steps.py:run:" in fn for fn in calls)
    assert all(fn.split("/", 1)[0] in ("organ", "tool_system") for fn in calls)
    assert all(not fn.rsplit(":", 2)[1].rsplit(".", 1)[-1].startswith("_")
               for fn in calls)

    full_rows = _trace(tmp_path / "full", {"REBAR_GRAPH_TRACE_FULL": "1"})
    full_calls = [r["fn"] for r in full_rows if r["type"] == "call"]
    assert len(full_calls) > len(calls)
    assert any(fn.rsplit(":", 2)[1].rsplit(".", 1)[-1].startswith("_")
               for fn in full_calls)


def test_extra_trace_root_uses_relative_entry_filter(tmp_path):
    extra = tmp_path / "extra"
    (extra / "organ").mkdir(parents=True)
    (extra / "organ" / "extra_entry.py").write_text(
        "def entry():\n    return _helper()\n\ndef _helper():\n    return 7\n",
        encoding="utf-8")
    (extra / "outside.py").write_text("def outside():\n    return 1\n", encoding="utf-8")
    code = """
import importlib.util
from organ.graph import calltrace
assert calltrace.install()
calltrace.set_turn("t1")
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
load("extra_entry", %r).entry()
load("outside", %r).outside()
""" % (str(extra / "organ" / "extra_entry.py"), str(extra / "outside.py"))
    env = dict(os.environ, REBAR_OBSERVE_DIR=str(tmp_path / "tout"),
               REBAR_OBSERVE="info,calls=trace", REBAR_TRACE_ROOTS=str(extra),
               PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=ROOT)
    calls = [json.loads(x)["fn"] for f in (tmp_path / "tout").glob("calls-*.jsonl")
             for x in f.read_text().splitlines() if json.loads(x)["type"] == "call"]
    assert any("organ/extra_entry.py:entry:" in fn for fn in calls)
    assert not any("_helper" in fn or "outside.py:outside" in fn for fn in calls)


def test_trace_folder_is_capped_by_deleting_oldest(tmp_path):
    trace = tmp_path / "cap"
    trace.mkdir()
    old = trace / "calls-2000-01-01-1.jsonl"
    old.write_text('{"old": true}\n' * 200, encoding="utf-8")
    os.utime(old, (1, 1))
    old_graph = trace / "graph-trace-2000-01-01.jsonl"
    old_graph.write_text('{"old": true}\n' * 200, encoding="utf-8")
    os.utime(old_graph, (1, 1))
    code = """
from organ.graph import calltrace
assert calltrace.install()
calltrace.set_turn("t1")
from organ.internal import steps
for i in range(40):
    steps.run("add", {"a": "1", "b": "2"}, steps.World())
"""
    env = dict(os.environ, REBAR_OBSERVE_DIR=str(trace), REBAR_OBSERVE="info,calls=trace",
               REBAR_GRAPH_TRACE_MAX_BYTES="1500", PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=ROOT)
    assert not old.exists()
    assert not old_graph.exists()
    files = list(trace.glob("calls-*.jsonl"))
    assert files
    assert len(files) > 1
    assert sum(p.stat().st_size for p in files) <= 1500


def test_writer_is_asynchronous_daemon_thread(tmp_path):
    code = """
import threading
from organ.graph import calltrace
assert calltrace.install()
calltrace.set_turn("t1")
assert calltrace._WRITER is not None
assert calltrace._WRITER is not threading.current_thread()
assert calltrace._WRITER.daemon
from organ.internal import steps
steps.run("add", {"a": "1", "b": "2"}, steps.World())
"""
    env = dict(os.environ, REBAR_OBSERVE_DIR=str(tmp_path),
               REBAR_OBSERVE="info,calls=trace", PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=ROOT)
    assert list(tmp_path.glob("calls-*.jsonl"))
