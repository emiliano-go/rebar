"""Multi-turn training rows for the planner: context, shortlist, targets.

The Savant multi-turn rows already carry the previous tool result inside the
request text (``Previous result: {...}\\nUser: ...``), in three spellings.
This module normalises them into the one prompt shape the runtime builds in
:func:`organ.mt_plan.compose_query`, shortlists the offered catalogue so the
planner head's ``max_tools`` budget holds the most likely methods, and hands
the result to ``training.function_planner_data.build_example`` - the same
target construction single-turn training uses.

BFCL evaluation rows are excluded by function identity through
``training.eval_guard``; nothing here reads a BFCL file.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

from organ.mt_plan import compose_query

#: The three context spellings the Savant multi-turn sources use.
_CONTEXT = re.compile(
    r"^(Previous result|Previous tool result|Tool result):\s*(.*?)\s*\nUser:\s*(.*)$",
    re.S)
_RETURNED = re.compile(
    r"^The last tool call returned\s*(.*?)\.?\s*\nUser:\s*(.*)$", re.S)
_USER = re.compile(r"^(.*?)\nUser:\s*(.*)$", re.S)


def split_query(query: str) -> tuple[str, str]:
    """(previous context, current turn) from one stored request."""
    query = str(query or "")
    match = _CONTEXT.match(query)
    if match:
        return match.group(2).strip(), match.group(3).strip()
    match = _RETURNED.match(query)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    match = _USER.match(query)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return "", query.strip()


def normalise_query(query: str) -> str:
    """One canonical multi-turn prompt for a stored request."""
    previous, turn = split_query(query)
    return compose_query(turn, previous=[previous] if previous else [])


def _functions(row: dict) -> list[dict]:
    funcs = row.get("functions") or row.get("tools") or []
    if isinstance(funcs, dict):
        funcs = [v[0] if isinstance(v, (tuple, list)) else v
                 for v in funcs.values()]
    out = []
    for fn in funcs:
        if isinstance(fn, (tuple, list)) and fn:
            fn = fn[0]
        if isinstance(fn, dict) and fn.get("name"):
            out.append(fn)
    return out


def _calls(row: dict) -> list[dict]:
    calls = row.get("calls")
    if calls is None and row.get("target"):
        calls = [{"name": row.get("target"), "args": row.get("args") or {}}]
    out = []
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        name = call.get("name") or call.get("function") or call.get("tool")
        if not name:
            continue
        args = call.get("args")
        if args is None:
            args = call.get("arguments") or call.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        out.append({"name": str(name), "args": dict(args or {})})
    return out


def shortlist_functions(
    query: str,
    functions: list[dict],
    calls: list[dict],
    selector=None,
    k: int = 8,
    force_gold: bool = True,
) -> list[dict]:
    """The catalogue restricted to ``k`` methods, gold kept when forced.

    ``selector`` is any object with ``rank(query, specs)`` - the method
    selector machinery.  Without one the catalogue order is kept, so a row
    still trains when the organ is absent.
    """
    by_name = {str(fn["name"]): fn for fn in functions}
    gold = [call["name"] for call in calls if call["name"] in by_name]
    ranked: list[str] = []
    if selector is not None and by_name:
        try:
            ranked = [name for name, _score in selector.rank(query, by_name)]
        except Exception:
            ranked = []
    if not ranked:
        ranked = list(by_name)
    if force_gold:
        keep = []
        for name in gold:
            if name not in keep:
                keep.append(name)
        for name in ranked:
            if len(keep) >= k:
                break
            if name not in keep:
                keep.append(name)
        if len(keep) < k:
            for name in by_name:
                if len(keep) >= k:
                    break
                if name not in keep:
                    keep.append(name)
    else:
        keep = ranked[:k]
    return [by_name[name] for name in keep if name in by_name]


def shortlist_rows(
    rows: Iterable[dict],
    selector=None,
    k: int = 8,
    force_gold: bool = True,
) -> list[dict]:
    """Restrict every row's catalogue; drop rows whose calls all fall out."""
    out = []
    for row in rows:
        functions = row["functions"]
        calls = row["calls"]
        short = shortlist_functions(row["query"], functions, calls,
                                    selector=selector, k=k,
                                    force_gold=force_gold)
        names = {str(fn["name"]) for fn in short}
        kept = [call for call in calls if call["name"] in names]
        if calls and not kept:
            continue
        out.append({"query": row["query"], "functions": short, "calls": kept})
    return out


def load_mt_rows(
    paths: Iterable[str | Path],
    selector=None,
    k: int = 8,
    force_gold: bool = True,
    exclude_function_names: set[str] | None = None,
    limit: int | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Normalised, shortlisted rows ready for ``build_example``."""
    from training.function_planner_data import _sanitize
    from training.eval_guard import (
        benchmark_index, refuse_training_source, schema_hash,
    )

    benchmark_names, benchmark_hashes = benchmark_index()
    exclude = {str(n) for n in (exclude_function_names or set())}
    exclude |= benchmark_names
    exclude |= {_sanitize(n) for n in list(exclude)}
    rows: list[dict] = []
    stats = {"files": 0, "read": 0, "no_calls": 0, "no_tools": 0,
             "eval_overlap": 0, "benchmark_schema": 0, "kept": 0}
    for path in paths:
        path = Path(refuse_training_source(path))
        if not path.is_file():
            continue
        stats["files"] += 1
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if limit and stats["kept"] >= limit:
                    break
                if not line.strip():
                    continue
                stats["read"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                calls = _calls(row)
                functions = _functions(row)
                if not calls:
                    stats["no_calls"] += 1
                    continue
                if not functions:
                    stats["no_tools"] += 1
                    continue
                if benchmark_hashes and any(
                        isinstance(fn, dict)
                        and schema_hash(fn) in benchmark_hashes
                        for fn in functions):
                    stats["benchmark_schema"] += 1
                    continue
                names = {str(fn["name"]) for fn in functions}
                names |= {_sanitize(n) for n in names}
                if names & exclude:
                    stats["eval_overlap"] += 1
                    continue
                query = normalise_query(row.get("query") or "")
                shortlisted = shortlist_rows(
                    [{"query": query, "functions": functions, "calls": calls}],
                    selector=selector, k=k, force_gold=force_gold)
                if not shortlisted:
                    stats["no_tools"] += 1
                    continue
                rows.extend(shortlisted)
                stats["kept"] += 1
    return rows, stats


def load_nocall_rows(paths: Iterable[str | Path],
                     limit: int | None = None) -> list[dict]:
    """Rows whose request needs no call (Savant irrelevance), unshortlisted."""
    from training.eval_guard import (
        benchmark_index, refuse_training_source, schema_hash,
    )

    _names, benchmark_hashes = benchmark_index()
    rows = []
    for path in paths:
        path = Path(refuse_training_source(path))
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if limit and len(rows) >= limit:
                    return rows
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if _calls(row):
                    continue
                functions = _functions(row)
                if functions:
                    if benchmark_hashes and any(
                            isinstance(fn, dict)
                            and schema_hash(fn) in benchmark_hashes
                            for fn in functions):
                        continue
                    rows.append({"query": str(row.get("query") or ""),
                                 "functions": functions, "calls": []})
    return rows


def synthesise_multicall(rows: list[dict], seed: int = 0,
                         max_calls: int = 3) -> list[dict]:
    """Multi-call turns from pairs of rows that share one catalogue.

    The Savant multi-turn rows are single-call, so the head would never
    learn a second call slot from them.  Two requests that offer the same
    methods are independent enough to be said in one turn; the merged turn
    keeps the first request's context and both calls.
    """
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = tuple(sorted(str(fn["name"]) for fn in row["functions"]))
        groups.setdefault(key, []).append(row)
    rng = random.Random(seed)
    out = []
    for group in groups.values():
        group = list(group)
        rng.shuffle(group)
        for i in range(0, len(group) - 1, 2):
            a, b = group[i], group[i + 1]
            calls = a["calls"] + b["calls"]
            if len(calls) > max_calls:
                continue
            previous, turn_a = split_query(a["query"])
            _prev_b, turn_b = split_query(b["query"])
            out.append({
                "query": compose_query(
                    (turn_a + " " + turn_b).strip(),
                    previous=[previous] if previous else []),
                "functions": a["functions"],
                "calls": calls,
            })
    return out


def context_nocall_rows(rows: list[dict], no_call_rows: list[dict],
                        seed: int = 0) -> list[dict]:
    """Abstention examples: a chatter request with conversation context.

    The no-call source rows (Savant irrelevance) say nothing actionable.
    A context line from a multi-turn row is prepended when the two offer a
    shared method, so the model learns "context plus chatter is still no
    call" instead of learning to ignore context.
    """
    rng = random.Random(seed)
    by_name = []
    for row in rows:
        by_name.append(({str(fn["name"]) for fn in row["functions"]}, row))
    out = []
    for row in no_call_rows:
        if _calls(row):
            continue
        functions = _functions(row)
        if not functions:
            continue
        names = {str(fn["name"]) for fn in functions}
        context = ""
        shared = [(n, r) for n, r in by_name if n & names]
        if shared:
            _n, source = rng.choice(shared)
            context, _turn = split_query(source["query"])
        out.append({
            "query": compose_query(str(row.get("query") or ""),
                                   previous=[context] if context else []),
            "functions": functions,
            "calls": [],
        })
    return out
