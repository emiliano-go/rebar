"""Build clean schema-grounded rows from open ToolACE conversations.

This replaces the quarantined Savant corpora for schema-grounded heads
(method selector, function planner, value completion, multi-turn planner).
Every tool name and function schema is checked against the same committed
BFCL firewall used by the trainers; matching tools are dropped before a row
is written.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

from training.eval_guard import (
    benchmark_index,
    refuse_benchmark,
    sanitize_tool_name,
    schema_hash,
)


_CALL_RE = re.compile(r"^\[([A-Za-z_][A-Za-z0-9_.]*)\((.*)\)\]$", re.DOTALL)


def _parse_call(value: str):
    text = value.strip()
    match = _CALL_RE.match(text)
    if not match:
        return None
    name, arg_text = match.group(1), match.group(2)
    try:
        expr = ast.parse("f(%s)" % arg_text, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(expr, ast.Call) or expr.args or any(
            kw.arg is None for kw in expr.keywords):
        return None
    try:
        args = {kw.arg: ast.literal_eval(kw.value) for kw in expr.keywords}
    except (ValueError, SyntaxError, TypeError):
        return None
    return name, args


def build(out_path: str, *, limit: int = 0) -> dict:
    from training.decision.toolace import conversations

    out = Path(refuse_benchmark(out_path))
    names, hashes = benchmark_index()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = calls = 0
    dropped_tools = set()
    with out.open("w", encoding="utf-8") as fh:
        for tools, turns in conversations(False):
            clean = []
            for tool in tools:
                name = str(tool.get("name") or "")
                if (not name or name in names
                        or sanitize_tool_name(name) in names
                        or schema_hash(tool) in hashes):
                    dropped_tools.add(name)
                elif all(t["name"] != name for t in clean):
                    clean.append(tool)
            if not clean:
                continue
            by_name = {t["name"]: t for t in clean}
            last_user = ""
            for turn in turns:
                value = str(turn.get("value") or "")
                role = turn.get("from")
                if role == "user":
                    last_user = value.strip()
                elif role == "assistant" and last_user:
                    parsed = _parse_call(value)
                    if parsed is None:
                        continue
                    name, args = parsed
                    if name not in by_name:
                        continue
                    row = {
                        "query": last_user,
                        "functions": clean,
                        "calls": [{"name": name, "args": args}],
                        "source": "toolace_open_schema_rows",
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows += 1
                    calls += 1
                    if limit and rows >= limit:
                        meta = {
                            "source": "ToolACE (Apache-2.0), open training split",
                            "rows": rows,
                            "calls": calls,
                            "dropped_tools": sorted(dropped_tools),
                            "firewall": "training/bfcl_eval_firewall.json",
                            "output": str(out),
                        }
                        out.with_suffix(out.suffix + ".meta.json").write_text(
                            json.dumps(meta, indent=2, sort_keys=True) + "\n")
                        return meta
    meta = {
        "source": "ToolACE (Apache-2.0), open training split",
        "rows": rows,
        "calls": calls,
        "dropped_tools": sorted(dropped_tools),
        "firewall": "training/bfcl_eval_firewall.json",
        "output": str(out),
    }
    out.with_suffix(out.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/open_schema_rows/open_schema_rows.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    print(json.dumps(build(args.out, limit=args.limit), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
