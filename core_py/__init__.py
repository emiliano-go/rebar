"""The system layer: the tool-agnostic engine core - registry contract,
routing, the handle pipeline (gates, execution, fallback/repair),
extraction, storage (jsonl/capture), policy and the MCP surface.
Tools are reached over MCP by tool_system/rebartools/tool_ctl.py
(the composition root) into a runnable deployment; a different
usecase composes the same system core with different tools.
"""

# call-by-call log for audits (REBAR_OBSERVE=info,calls=trace), in every process that runs the engine
import os as _os

from core_py import observe as _observe

_observe.check()        # a bad or retired setting is an error at start, not a silent nothing
if _observe.directory() and _observe.enabled("trace", "calls"):
    from organ.graph import calltrace as _calltrace

    _calltrace.install()
