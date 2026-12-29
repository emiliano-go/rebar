"""Graph architecture: typed plan contracts, strict tool-schema checks and an evidence store.

Tracing is off by default. Set REBAR_OBSERVE_DIR (with graph=trace) to a directory and every graph turn
(route decisions, executor validation, calls and results, organ choices) is appended as
JSON lines to graph-trace-YYYY-MM-DD.jsonl there. See organ/graph/trace.py and read the
files with scripts/trace_view.py.
"""
