"""The rebar record tools, outside the model that routes to them.

`ToolCtl` is the engine: it validates a registry, routes a request to a tool,
extracts typed values from the words, and writes the archives. `server` exposes
the same contract over MCP.
"""
import os as _os
import sys as _sys
_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _root not in _sys.path:
    _sys.path.insert(0, _root)

from . import tool_ctl

ToolCtl = tool_ctl.ToolCtl

__all__ = ["ToolCtl", "tool_ctl"]
__version__ = "1.0.0"
