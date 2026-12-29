#!/usr/bin/env python3
"""Read graph trace files written under REBAR_OBSERVE_DIR (with graph=trace).

  trace_view.py DIR --turn TURN_ID [--mermaid]   print one turn as a tree; with --mermaid,
                                                 also print its graph as a Mermaid flowchart
  trace_view.py DIR --counts                     per-day counts of turns by outcome

DIR holds graph-trace-YYYY-MM-DD.jsonl files (see organ/graph/trace.py). Stdlib only.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import sys
from pathlib import Path
from typing import Any

FILE_GLOB = "graph-trace-*.jsonl"


def read_records(directory: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob(FILE_GLOB)):
        with path.open(encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{lineno}: not JSON ({exc.msg})") from exc
    return records


def turn_records(records: list[dict[str, Any]], turn_id: str) -> list[dict[str, Any]]:
    return [r for r in records if r.get("turn") == turn_id]


def _short(value: Any, limit: int = 160) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def render_tree(records: list[dict[str, Any]]) -> str:
    """One line per record, nested under the turn; graph observations indented under it."""
    lines: list[str] = []
    for record in records:
        kind = record.get("type")
        if kind == "turn_start":
            meta = record.get("meta") or {}
            lines.append(f"turn {record.get('turn')}  {_short(meta, 240)}")
        elif kind == "decision":
            cands = record.get("candidates")
            line = (f"  |- [{record.get('organ')}] {record.get('what')} -> "
                    f"{_short(record.get('chosen'), 120)}")
            if cands is not None:
                line += f"  of {_short(cands, 120)}"
            if record.get("reason"):
                line += f"  ({record['reason']})"
            if record.get("scores") is not None:
                line += f"  scores={_short(record['scores'], 120)}"
            if record.get("ms") is not None:
                line += f"  {record['ms']} ms"
            lines.append(line)
        elif kind == "event":
            lines.append(f"  |- event [{record.get('organ')}] {record.get('name')} "
                         f"{_short(record.get('data') or {}, 200)}")
        elif kind == "graph":
            obs = record.get("observations") or []
            lines.append(f"  |- graph: {len(obs)} observation(s), "
                         f"{len(record.get('evidence') or [])} evidence item(s)")
            for o in obs:
                lines.append(f"  |    {o.get('node_id')} [{o.get('status')}] "
                             f"{o.get('reason') or ''} {_short(o.get('value'), 100)}".rstrip())
        elif kind == "turn_end":
            answer = record.get("answer")
            lines.append(f"  `- outcome={record.get('outcome')}"
                         + (f"  answer={_short(answer, 200)}" if answer is not None else ""))
        else:
            lines.append(f"  ?- {kind}: {_short(record, 200)}")
    return "\n".join(lines)


def _mermaid_id(node_id: str) -> str:
    return "n_" + "".join(c if c.isalnum() else "_" for c in str(node_id))


def _label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ")


def render_mermaid(records: list[dict[str, Any]]) -> str:
    """Flowchart of every graph record in the turn: nodes are plan nodes, edges are
    depends_on (solid) and input references (dotted, labelled with the path)."""
    out = ["flowchart TD"]
    seen: set[str] = set()
    for record in records:
        if record.get("type") != "graph":
            continue
        delta = record.get("delta") or {}
        status = {o.get("node_id"): o for o in record.get("observations") or []}
        for node in delta.get("add_nodes") or []:
            nid = str(node.get("id"))
            ident = _mermaid_id(nid)
            if nid not in seen:
                seen.add(nid)
                obs = status.get(nid, {})
                outcome = obs.get("status", "not run")
                reason = obs.get("reason") or ""
                label = f"{nid}: {node.get('operation')}<br/>{outcome}"
                if reason:
                    label += f"<br/>{_label(reason)}"
                out.append(f'  {ident}["{_label(label)}"]')
            for dep in node.get("depends_on") or []:
                out.append(f"  {_mermaid_id(str(dep))} --> {ident}")
            for name, ref in (node.get("inputs") or {}).items():
                src = _mermaid_id(str(ref.get("node_id")))
                path = ".".join(str(p) for p in ref.get("path") or [])
                out.append(f'  {src} -. "{_label(name)} = {_label(path)}" .-> {ident}')
    if len(out) == 1:
        out.append('  empty["no graph record in this turn"]')
    return "\n".join(out)


def render_counts(records: list[dict[str, Any]]) -> str:
    table: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for record in records:
        if record.get("type") != "turn_end":
            continue
        day = _day_of(record)
        table[day][str(record.get("outcome"))] += 1
    if not table:
        return "no closed turns"
    lines = []
    for day in sorted(table):
        counts = table[day]
        total = sum(counts.values())
        parts = ", ".join(f"{name}={n}" for name, n in sorted(counts.items()))
        lines.append(f"{day}  total={total}  {parts}")
    return "\n".join(lines)


def _day_of(record: dict[str, Any]) -> str:
    stamp = datetime.datetime.fromtimestamp(float(record["ts"]), datetime.timezone.utc)
    return stamp.strftime("%Y-%m-%d")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--turn", help="turn id to print")
    parser.add_argument("--mermaid", action="store_true", help="also print the graph as Mermaid")
    parser.add_argument("--counts", action="store_true", help="per-day counts by outcome")
    args = parser.parse_args(argv)
    if not args.directory.is_dir():
        parser.error(f"not a directory: {args.directory}")
    records = read_records(args.directory)
    if args.counts:
        print(render_counts(records))
        return 0
    if not args.turn:
        parser.error("give --turn TURN_ID or --counts")
    chosen = turn_records(records, args.turn)
    if not chosen:
        print(f"no records for turn {args.turn!r}", file=sys.stderr)
        return 1
    print(render_tree(chosen))
    if args.mermaid:
        print()
        print(render_mermaid(chosen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
