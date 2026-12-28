"""Where the package's own files live, safe to import before any env is read.

The engine reads REBAR_REGISTRY_FILE and REBAR_TOOL_DATA once, at import time,
so a suite that redirects them has to seed its copy *before* importing the
engine. Importing this module instead is free of side effects, which keeps that
ordering trap out of the suites entirely.

Layout since tools moved to their own repository: the rules layer lives here
(`core_py/`), and the tool implementations, their registry and the archives
they seed live in rebar-mcp. This module locates that checkout/package
(REBAR_MCP_HOME, then an installed rebar_mcp_server, then the sibling
checkout) and never imports anything from it.
"""
from core_py.loud import fell_back as _fell_back
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(HERE)
#: The checkout root, for callers that resolve a conventional build output.
REPO_ROOT = _REPO


def _mcp_home():
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    try:
        import importlib.util
        spec = importlib.util.find_spec("rebar_mcp_server")
    except Exception:
        _fell_back()
        spec = None
    if spec and spec.submodule_search_locations:
        pkg = list(spec.submodule_search_locations)[0]
        return os.path.dirname(os.path.abspath(pkg))
    cand = os.path.join(os.path.dirname(_REPO), "rebar-mcp")
    if os.path.isdir(cand):
        return cand
    return None


MCP_HOME = _mcp_home()
BUNDLED = (os.path.join(MCP_HOME, "tools_registry.json") if MCP_HOME
           else os.path.join(_REPO, "tool_system", "rebartools",
                             "tools_registry.json"))
DATA = (os.path.join(MCP_HOME, "tool_data") if MCP_HOME
        else os.path.join(_REPO, "tool_system", "rebartools", "tool_data"))
