"""Where the package's own files live, safe to import before any env is read.

The engine reads REBAR_REGISTRY_FILE and REBAR_TOOL_DATA once, at import time,
so a suite that redirects them has to seed its copy *before* importing the
engine. Importing this module instead is free of side effects, which keeps that
ordering trap out of the suites entirely.

Layout since the tools/engine split: the engine lives here (`core_py/`), the
tool package shim lives at `tool_system/rebartools/`, and the shipped tool
registry is vendored beside that package. A checkout that still has the older
sibling `rebar-mcp/rebartools` remains a fallback rather than a requirement.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(HERE)


def _sibling_tools():
    cand = os.path.join(os.path.dirname(_REPO), "rebar-mcp", "rebartools")
    return cand if os.path.isdir(cand) else None


_LOCAL = os.path.join(HERE, "tools_registry.json")
_VENDORED = os.path.join(_REPO, "tool_system", "rebartools",
                         "tools_registry.json")
_SIB = _sibling_tools()
if os.path.exists(_LOCAL):
    BUNDLED = _LOCAL
elif os.path.exists(_VENDORED):
    BUNDLED = _VENDORED
elif _SIB:
    BUNDLED = os.path.join(_SIB, "tools_registry.json")
else:
    BUNDLED = _VENDORED
DATA = os.path.join(_REPO, "tool_system", "rebartools", "tool_data")
