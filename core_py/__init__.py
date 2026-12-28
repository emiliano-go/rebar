"""The system layer: the tool-agnostic engine core - registry contract,
routing, the handle pipeline (gates, execution, fallback/repair),
extraction, storage (jsonl/capture), policy and the MCP surface.
Tools are reached over MCP by tool_system/rebartools/tool_ctl.py
(the composition root) into a runnable deployment; a different
usecase composes the same system core with different tools.
"""

# call-by-call log for audits (REBAR_GRAPH_TRACE_CALLS=1), in every process that runs the engine
import os as _os

if _os.environ.get("REBAR_GRAPH_TRACE_CALLS") == "1":
    from organ.graph import calltrace as _calltrace

    _calltrace.install()
