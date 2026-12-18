"""The ownership gate: tools live in rebar-mcp, and a turn only crosses MCP.

These gates pin the architecture decision rather than a wording:

  1. no runtime module in this repository imports the `tools` package;
  2. the served `ToolCtl` composes no tool mixins - it is a proxy;
  3. importing the engine loads no `tools` module into `sys.modules`;
  4. a real turn round-trips through the MCP server in a separate process.

The dev suites that still import tool internals (currency/export and a few
benches) are excluded by name: they are measurements of the tool layer, not
runtime code, and they resolve `tools` from the rebar-mcp checkout.

Gate 4 needs rebar-mcp: REBAR_MCP_HOME, else the sibling checkout. It skips
(not fails) when neither is there, because the repository under test is rebar.
"""
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))

_SUITE_SUFFIXES = ("_test.py", "_battery.py", "_bench.py")
_RUNTIME_DIRS = ("core_py", "model", "organ", "tool_system", "scripts",
                 "calc", "training")


def _runtime_files():
    for d in _RUNTIME_DIRS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, d)):
            dirnames[:] = [n for n in dirnames
                           if n not in ("__pycache__", ".git")]
            for name in filenames:
                if not name.endswith(".py"):
                    continue
                if name.endswith(_SUITE_SUFFIXES) or "bench" in name:
                    continue
                yield os.path.join(dirpath, name)


def test_no_runtime_module_imports_tools():
    offenders = []
    for path in _runtime_files():
        with open(path, encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh, 1):
                stripped = line.strip()
                if stripped.startswith(("from tools", "import tools")):
                    offenders.append("%s:%d %s"
                                     % (os.path.relpath(path, ROOT), n,
                                        stripped[:80]))
    assert not offenders, "\n".join(offenders)


def test_served_engine_is_a_proxy():
    import rebartools.tool_ctl as tool_ctl
    assert tool_ctl.ToolCtl.__bases__ == (object,)
    source = open(tool_ctl.__file__, encoding="utf-8").read()
    assert "from tools" not in source and "import tools" not in source
    assert "mcp_client" in source


def test_importing_engine_loads_no_tools_module():
    import rebartools.tool_ctl  # noqa: F401
    loaded = [m for m in sys.modules if m == "tools" or m.startswith("tools.")]
    assert not loaded, loaded


def test_no_registry_or_archives_are_vendored_here():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                         text=True).stdout.splitlines()
    offenders = [p for p in out
                 if p.endswith("tools_registry.json")
                 or "/tool_data/" in p or p.startswith("tools/")]
    assert not offenders, offenders


def _mcp_home():
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return env
    sibling = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    return sibling if os.path.isdir(sibling) else None


@pytest.mark.skipif(_mcp_home() is None,
                    reason="rebar-mcp not available (set REBAR_MCP_HOME)")
def test_a_turn_round_trips_through_the_mcp_server():
    os.environ.setdefault("REBAR_MCP_HOME", _mcp_home())
    os.environ["REBAR_TOTEM"] = "0"
    import rebartools.tool_ctl as tool_ctl
    from rebartools import mcp_client
    data = tempfile.mkdtemp(prefix="ownership_", dir="/var/tmp")
    ctl = tool_ctl.ToolCtl(user="gate", data=data)
    got = ctl.handle("add milk to my shopping list")
    assert got.get("status") == "done" and got.get("tool") == "shopping", got
    proc = mcp_client.client()._proc
    assert proc is not None and proc.poll() is None
    assert proc.pid != os.getpid(), "the engine must be another process"
    listed = ctl.handle("what is on my shopping list")
    assert listed.get("count") == 1, listed
