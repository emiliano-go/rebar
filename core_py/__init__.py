"""The system layer: the tool-agnostic engine core - registry contract,
routing, the handle pipeline (gates, execution, fallback/repair),
extraction, storage (jsonl/capture), policy and the MCP surface.
Composed with a tools/ layer by tool_system/rebartools/tool_ctl.py
(the composition root) into a runnable deployment; a different
usecase composes the same system core with different tools.
"""
