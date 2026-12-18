"""The model's handle on the record tools, which live in rebar-mcp.

`ToolCtl` here is a proxy: a turn is sent over MCP to the tool server
(`rebar_mcp_server.server` in the rebar-mcp repository), which owns the
engine, the registry and the archives. This package keeps the name every
caller already imports; it implements no tool itself.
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
