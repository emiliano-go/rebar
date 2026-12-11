"""Where the package's own files live, safe to import before any env is read.

The engine reads REBAR_REGISTRY_FILE and REBAR_TOOL_DATA once, at import time,
so a suite that redirects them has to seed its copy *before* importing the
engine. Importing this module instead is free of side effects, which keeps that
ordering trap out of the suites entirely.

Layout since the tools/engine split: the engine lives here
(`rebar/tool_system/rebartools/`), and the tools it runs - the registry and
its bundled data - live in the sibling checkout (`rebar-mcp/rebartools/`).
The registry is resolved package-local first (a deployment that vendors its
own copy), then in the sibling tools repo.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _sibling_tools():
    repo = os.path.dirname(HERE)  # system/ sits directly under the repo root
    cand = os.path.join(os.path.dirname(repo), "rebar-mcp", "rebartools")
    return cand if os.path.isdir(cand) else None


_LOCAL = os.path.join(HERE, "tools_registry.json")
_SIB = _sibling_tools()
BUNDLED = _LOCAL if os.path.exists(_LOCAL) else \
    (os.path.join(_SIB, "tools_registry.json") if _SIB else _LOCAL)
DATA = os.path.join(os.path.dirname(HERE), "tool_system", "rebartools", "tool_data")
