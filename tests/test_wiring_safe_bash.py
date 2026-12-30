"""Integration gates for the safe bash/file DSL wiring.

These run the real in-process engine (``tool_system/engine_inproc.py``), not
the bridge alone: a request goes through the product's routing entry point,
the two-tier gate and the session referents, the way a person's turn does.
"""
import os
import sys
import time

import pytest

from core_py import referents

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MCP_HOME = os.environ.get("REBAR_MCP_HOME") or os.path.join(
    os.path.dirname(ROOT), "rebar-mcp")


def _engine_available():
    if not os.path.isdir(MCP_HOME):
        return False
    try:
        import importlib.util
        return importlib.util.find_spec("rebar_mcp_server") is not None \
            or os.path.isdir(os.path.join(MCP_HOME, "rebar_mcp_server"))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _engine_available(),
    reason="rebar-mcp checkout not available (set REBAR_MCP_HOME)")


@pytest.fixture()
def ctl(tmp_path, monkeypatch):
    monkeypatch.setenv("REBAR_MCP_HOME", MCP_HOME)
    monkeypatch.setenv("REBAR_TOTEM", "0")
    monkeypatch.setenv("REBAR_LEARN", "0")
    monkeypatch.setenv("REBAR_SCHEDULE", "0")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("REBAR_DATA_ROOT", str(data))
    tool_system = os.path.join(ROOT, "tool_system")
    if tool_system not in sys.path:
        sys.path.insert(0, tool_system)
    from engine_inproc import ToolCtl
    controller = ToolCtl(user="bash-wire-test", data=str(data))
    yield controller


@pytest.fixture()
def workspace(tmp_path):
    ws = tmp_path / "workspace"
    (ws / "notes").mkdir(parents=True)
    (ws / "src").mkdir()
    (ws / "notes" / "todo.md").write_text(
        "# TODO\n- [ ] rotate the staging key\n", encoding="utf-8")
    (ws / "src" / "app.py").write_text(
        "def add(a, b):\n    # TODO: handle unicode\n    return a + b\n",
        encoding="utf-8")
    (ws / "data.csv").write_text("id,name\n1,ann\n2,bob\n", encoding="utf-8")
    return ws


def _turn(ctl, text, session="s"):
    started = time.perf_counter()
    result = ctl.turn(text, session_id=session)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert isinstance(result, dict), result
    return result, elapsed_ms


def test_safe_read_runs_and_lands_in_referents(ctl, workspace):
    _turn(ctl, "show me %s/data.csv" % workspace)      # the first turn of a process loads the models: about a second, once
    result, elapsed_ms = _turn(
        ctl, "show me %s/notes/todo.md" % workspace)
    assert result["status"] == "done", result
    assert result["tool"] == "bash"
    assert "rotate the staging key" in result["stdout"]
    table = referents.session_table(ctl, "s")
    assert "rotate the staging key" in table.last_bash_stdout
    assert table.meta["last_bash_stdout"]["provenance"] == "bash"
    assert elapsed_ms < 250, "safe read took %.1fms" % elapsed_ms


def test_write_is_blocked_pending_confirmation(ctl, workspace):
    target = workspace / "notes" / "new.md"
    result, _ = _turn(ctl, "write %s with hello" % target)
    assert result["status"] == "pending_confirm", result
    assert result["provenance"]["tier"] == "write"
    assert result["provenance"]["paths"]
    assert result["preview"]["plan_text"].startswith("write ")
    assert "new.md" in result["preview"]["plan_text"]
    assert not target.exists(), "a pending write must not touch the workspace"


def test_confirmation_executes_the_plan(ctl, workspace):
    target = workspace / "notes" / "new.md"
    first, _ = _turn(ctl, "write %s with hello" % target)
    assert first["status"] == "pending_confirm"
    second, _ = _turn(ctl, "confirm")
    assert second["status"] == "done", second
    assert target.read_text(encoding="utf-8") == "hello"
    assert ctl.pending is None


def test_refusal_preserves_workspace_state(ctl, workspace):
    target = workspace / "notes" / "todo.md"
    before = target.read_bytes()
    first, _ = _turn(ctl, "remove %s" % target)
    assert first["status"] == "pending_confirm", first
    second, _ = _turn(ctl, "no")
    assert second["status"] == "declined", second
    assert target.read_bytes() == before
    assert ctl.pending is None


def test_outside_workspace_is_refused_not_read(ctl):
    result, _ = _turn(ctl, "show me /etc/shadow")
    assert result["status"] == "abstain", result
    assert result["reason"] == "outside_workspace"
    assert "root:" not in (result.get("stdout") or "")


@pytest.mark.parametrize("phrase,expected", [
    ("show me the first 1 line of {ws}/data.csv", "id,name"),
    ("tell me the size of {ws}/data.csv", "bytes"),
    ("find TODO comments in {ws}", "handle unicode"),
    ("grep TODO in {ws}", "handle unicode"),
    ("which python is on the PATH?", "python"),
    ("is port 8080 in use?", "8080"),
])
def test_everyday_phrases_map_to_structured_operations(ctl, workspace,
                                                       phrase, expected):
    result, _ = _turn(ctl, phrase.format(ws=workspace))
    assert result["status"] in ("done", "ask"), result
    assert expected.lower() in (
        (result.get("stdout") or "") + (result.get("reply") or "")
        + (result.get("question") or "")).lower()


def test_long_output_is_summarized_but_raw_output_is_kept(ctl, workspace):
    lines = ["row %d" % i for i in range(1, 41)]
    target = workspace / "long.txt"
    target.write_text("\n".join(lines), encoding="utf-8")
    result, _ = _turn(ctl, "show me %s" % target)
    assert result["status"] == "done", result
    assert len(result["stdout"].splitlines()) == 40
    assert "…" in result["reply"]
    assert len(result["reply"].splitlines()) < 40


def test_product_engine_copy_blocks_traversal_and_shell(tmp_path):
    from core_py.safe_bash.engine import Engine, Policy
    root = tmp_path / "root"
    root.mkdir()
    (root / "notes.txt").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("SECRET", encoding="utf-8")
    with Engine(Policy(str(root))) as engine:
        traversal = engine.run("read ../secret.txt")
        assert not traversal["ok"]
        assert traversal["reason"] == "traversal"
        shell = engine.run("read notes.txt; rm -rf .")
        assert not shell["ok"]
        assert shell["reason"] == "shell_metachar"
        ok = engine.run("read notes.txt")
        assert ok["ok"] and ok["effects"][0]["rows"] == ["alpha"]


def test_large_multiline_paste_is_detached_then_written_verbatim(ctl, workspace):
    body = "\n".join("pasted line %d with enough words to pass the budget"
                     % i for i in range(1, 6))
    target = workspace / "notes" / "paste.md"
    first, _ = _turn(ctl, "write %s with %s" % (target, body))
    assert first["status"] == "pending_confirm", first
    assert "insert" in first["preview"]["plan_text"]
    second, _ = _turn(ctl, "confirm")
    assert second["status"] == "done", second
    assert target.read_text(encoding="utf-8").rstrip("\n") == body
