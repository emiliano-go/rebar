"""The REBAR engine in this process, for suites that must shape it.

The product reaches its engine over MCP: `rebartools.tool_ctl.ToolCtl` is a
proxy, and a proxy is the right thing to test the wire with. It is the wrong
thing to test engine rules with, because a suite that monkeypatches an engine
attribute, installs a hook callable, or changes an environment variable after
the first turn is changing the test process while the engine keeps running in
its server child. Those gates then measure the shipped defaults instead of the
setup they wrote, and fail for a reason that is not the code's.

So a suite that exercises the engine's own rules opens it directly, exactly
as rebar-mcp's own tests do (`rebar_mcp_server.engine.ToolCtl`). The wire
between client and engine stays covered by rebar-mcp's roundtrip test. The
checkout is found the way the proxy finds it: REBAR_MCP_HOME, then the
installed package, then the sibling checkout.

Nothing here imports the `rebartools` package: its __init__ eagerly imports
the proxy, and the engine's docs layer reads `rebartools.tool_ctl` out of
sys.modules as a historical patch point - with the proxy loaded in this
process, that read would cross the wire back into a server instead of using
the in-process engine.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def rebar_mcp_home():
    """Where the rebar-mcp checkout (or installed package) lives."""
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    spec = importlib.util.find_spec("rebar_mcp_server")
    if spec and spec.submodule_search_locations:
        pkg = list(spec.submodule_search_locations)[0]
        return os.path.dirname(os.path.abspath(pkg))
    sibling = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    if os.path.isdir(sibling):
        return os.path.abspath(sibling)
    raise ImportError(
        "cannot find rebar-mcp: set REBAR_MCP_HOME (looked in %r)" % sibling)


HOME = rebar_mcp_home()
for _path in (HOME, ROOT, HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from rebar_mcp_server.engine import ToolCtl  # noqa: E402,F401


def __getattr__(name):
    """Everything else the engine module re-exports (BUNDLED, rules, ...)."""
    from rebar_mcp_server import engine as _engine
    return getattr(_engine, name)
