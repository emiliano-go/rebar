"""Build state-conditioned pointer-training rows from open multi-turn data.

The first artifact of the neural MT-head plan.  It turns open controller rows
into rows the FunctionPlanner can train on:

* a deterministic typed-state ledger with numbered spans and provenance;
* a frozen E5 shortlist of candidate tools;
* preserved mode labels (call/no-call/ask/missing-function);
* a BFCL function-name firewall.

The pointer labels themselves are derived by
``training.function_planner_data.build_example`` from the enriched query text.
No BFCL episode, gold call or generated row is read into training; BFCL names
are only used for the exclusion check.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.mt_planner_data import split_query  # noqa: E402

#: Modes the current FunctionPlanner can supervise.  ``mode_name`` keeps the
#: four-way split the next head version will use.
MODE_MAP = {
    "call": ("call", 0),
    "clarify": ("ask", 1),
    "need_slot": ("ask", 1),
    "need_method": ("missing_function", 3),
    "direct": ("no_call", 2),
    "no_call": ("no_call", 2),
}

_ID_KEYS = {"id", "order_id", "tweet_id", "user_id", "item_id", "truck_id",
            "file_id", "result_id", "session_id", "transaction_id"}
_PATH_KEYS = {"file", "file_name", "filename", "path", "folder", "dir",
              "directory", "url", "uri"}
_TIME_KEYS = {"date", "time", "timestamp", "start", "end", "created_at"}
_NAME_KEYS = {"name", "title", "city", "street", "company", "symbol",
              "contact", "email", "phone"}
_SKIP_KEYS = {"description", "content", "contents", "body", "text",
              "answer", "biography", "summary"}


def _functions(row: dict) -> list[dict]:
    funcs = row.get("functions") or row.get("tools") or []
    if isinstance(funcs, dict):
        funcs = [v[0] if isinstance(v, (tuple, list)) else v
                 for v in funcs.values()]
    out = []
    for fn in funcs:
        if isinstance(fn, (tuple, list)) and fn:
            fn = fn[0]
        if isinstance(fn, dict) and "function" in fn:
            fn = fn["function"]
        if isinstance(fn, dict) and fn.get("name"):
            out.append(fn)
    return out


def _calls(row: dict) -> list[dict]:
    calls = row.get("calls")
    if calls is None:
        calls = []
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


def _scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) and value is not None


def _clean(value: Any, limit: int = 120) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text[:limit]


def _value_type(key: str, value: Any) -> str:
    low = str(key or "").lower()
    tail = low.rsplit(".", 1)[-1]
    if tail in _ID_KEYS or tail.endswith("_id") or tail == "id":
        return "id"
    if tail in _PATH_KEYS or tail.endswith("_path"):
        return "path"
    if tail in _TIME_KEYS or tail.endswith("_at"):
        return "datetime"
    if tail in _NAME_KEYS:
        return "name"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return "text"


def _walk_scalars(obj: Any, prefix: str = "",
                  limit: int = 24) -> Iterable[tuple[str, Any]]:
    """Yield leaf scalars from a result/args object, bounded and quiet."""
    if limit <= 0:
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in _SKIP_KEYS:
                continue
            yield from _walk_scalars(
                value, f"{prefix}.{key}" if prefix else str(key), limit)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj[:8]):
            yield from _walk_scalars(value, f"{prefix}[{i}]", limit)
    elif _scalar(obj):
        yield prefix, obj


def _ledger_value_lines(state: dict, current_turn: int,
                        max_values: int = 16) -> list[dict]:
    """Typed values with source turn, recency, age and producing tool."""
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(key: str, value: Any, *, source_turn: int, produced_by: str,
            kind: str | None = None, line_limit: int = 140) -> None:
        if not _scalar(value):
            return
        if isinstance(value, str) and len(value) > line_limit:
            value = value[:line_limit]
        low_key = str(key or "").lower()
        tail = low_key.rsplit(".", 1)[-1]
        if tail in _SKIP_KEYS:
            return
        dedup = (tail, str(value))
        if dedup in seen:
            return
        seen.add(dedup)
        rows.append({
            "key": tail,
            "value": value,
            "type": kind or _value_type(low_key, value),
            "source_turn": int(source_turn),
            "produced_by": str(produced_by or "state"),
            "age": max(0, int(current_turn) - int(source_turn)),
        })

    history = state.get("tool_history") or []
    if isinstance(history, list):
        for item in reversed(history):
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "tool")
            turn = item.get("turn")
            try:
                source_turn = int(turn)
            except Exception:
                source_turn = max(0, current_turn - 1)
            # Outputs (created IDs, paths) are newer/more salient than the
            # inputs that produced them, so emit results first.
            result = item.get("result")
            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except Exception:
                    result = None
            for key, value in _walk_scalars(result or {}):
                add(key, value, source_turn=source_turn, produced_by=name)
            for key, value in _walk_scalars(item.get("args") or {}):
                add(key, value, source_turn=source_turn, produced_by=name)

    last_args = state.get("last_args") or {}
    if isinstance(last_args, dict) and last_args:
        for key, value in _walk_scalars(last_args):
            add(key, value, source_turn=max(0, current_turn - 1),
                produced_by=state.get("last_method") or "last_call")

    results = state.get("recent_results") or []
    if isinstance(results, list):
        for offset, result in enumerate(reversed(results)):
            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except Exception:
                    result = None
            for key, value in _walk_scalars(result or {}):
                add(key, value, source_turn=max(1, current_turn - 1),
                    produced_by=state.get("last_method") or "tool_result")

    entities = state.get("entities") or []
    if isinstance(entities, list):
        for ent in entities:
            if isinstance(ent, dict):
                kind = str(ent.get("kind") or "entity")
                val = ent.get("value")
                if val is None:
                    val = ent.get("name")
                add(kind, val, source_turn=max(1, current_turn - 1),
                    produced_by="entity", kind=kind)
            elif _scalar(ent):
                add("entity", ent, source_turn=max(1, current_turn - 1),
                    produced_by="entity", kind="name")

    facts = state.get("user_facts") or {}
    if isinstance(facts, dict):
        for key, value in _walk_scalars(facts):
            add(key, value, source_turn=max(1, current_turn - 1),
                produced_by="user", kind=None)

    goal = state.get("goal") or {}
    slots = goal.get("slots") if isinstance(goal, dict) else None
    if isinstance(slots, dict):
        for key, value in _walk_scalars(slots):
            add(key, value, source_turn=max(1, current_turn - 1),
                produced_by="goal", kind=None)

    # newest first; recency_rank is the copyable salience feature.
    rows = rows[:max_values]
    for rank, row in enumerate(rows, 1):
        row["recency_rank"] = rank
    return rows


def ledger_text(values: list[dict]) -> str:
    """Canonical typed-ledger block with numbered spans and provenance."""
    if not values:
        return ""
    lines = ["Typed state ledger (newest first; provenance is part of each span):"]
    for value in values:
        rendered = json.dumps(value["value"], ensure_ascii=False)
        lines.append(
            "[L%d] key=%s value=%s type=%s source_turn=%s recency_rank=%s "
            "age=%s produced_by=%s"
            % (value["recency_rank"], value["key"], rendered, value["type"],
               value["source_turn"], value["recency_rank"], value["age"],
               value["produced_by"]))
    return "\n".join(lines)


def enrich_row(row: dict, max_values: int = 16) -> dict:
    """Attach the typed ledger and canonical query to one open row."""
    state = row.get("state") if isinstance(row.get("state"), dict) else {}
    raw_query = str(row.get("query") or "").strip()
    context, turn = split_query(raw_query)
    turn = re.sub(r"^\s*User:\s*", "", turn or raw_query,
                  flags=re.I)
    try:
        current_turn = int(state.get("turn") or 1)
    except Exception:
        current_turn = 1
    values = _ledger_value_lines(state, current_turn, max_values=max_values)
    block = ledger_text(values)
    parts = []
    if block:
        parts.append(block)
    elif context:
        parts.append("Previous tool result: " + _clean(context, 600))
    # Keep the current request intact so its argument values stay copyable.
    parts.append("User: " + _clean(turn or raw_query, 4000))
    query = "\n".join(parts)
    return {
        "query": query,
        "ledger_lines": block.splitlines() if block else [],
        "ledger_spans": values,
        "ledger_range": [0, len(block)] if block else None,
        "current_turn": current_turn,
    }


class _MethodView:
    def __init__(self, fn: dict) -> None:
        self.name = str(fn.get("name") or "")
        schema = fn.get("parameters") or {}
        props = schema.get("properties") if isinstance(schema, dict) else {}
        params = ", ".join(
            "%s:%s" % (p, (d or {}).get("type", "any"))
            for p, d in (props or {}).items())[:240]
        desc = str(fn.get("description") or "")
        self.description = (desc + (" | params: " + params if params else ""))


def _rank_candidates(turn: str, functions: list[dict],
                     use_e5: bool) -> tuple[list[str], str]:
    names = [str(fn.get("name")) for fn in functions]
    ranked = list(names)
    source = "order"
    if use_e5 and len(names) > 1:
        try:
            from organ.mt_retrieval_rank import rank_methods
            scores = rank_methods(
                turn, [_MethodView(fn) for fn in functions])
            ranked = [name for _score, name in sorted(
                zip(scores, names), reverse=True)]
            source = "e5"
        except Exception as exc:
            print("E5 ranking unavailable (%s); keeping catalogue order"
                  % type(exc).__name__, file=sys.stderr, flush=True)
    return ranked, source


def select_candidates(row: dict, functions: list[dict], calls: list[dict],
                      raw_mode: str, k: int, use_e5: bool,
                      force_gold: bool) -> tuple[list[dict], dict]:
    """E5 top-k, optionally force-including the gold methods for training."""
    context, turn = split_query(str(row.get("query") or ""))
    ranked, source = _rank_candidates(turn, functions, use_e5)
    by_name = {str(fn["name"]): fn for fn in functions}
    gold = [call["name"] for call in calls if call["name"] in by_name]
    top = ranked[:k]
    keep = list(gold) if force_gold else []
    for name in top:
        if len(keep) >= k:
            break
        if name not in keep:
            keep.append(name)
    if force_gold and len(keep) < k:
        for name in ranked:
            if len(keep) >= k:
                break
            if name not in keep:
                keep.append(name)
    candidates = [by_name[name] for name in keep if name in by_name]
    return candidates, {
        "candidate_source": source,
        "candidate_topk": k,
        "candidate_names": [str(fn["name"]) for fn in candidates],
        "gold_in_topk": bool(gold) and all(g in top for g in gold),
        "gold_in_candidates": bool(gold) and all(g in keep for g in gold),
        "forced_gold": force_gold,
    }


def _bfcl_names(data: str | None = None) -> set[str]:
    if data:
        os.environ["REBAR_BFCL_DATA"] = str(data)
    elif not os.environ.get("REBAR_BFCL_DATA"):
        default = "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"
        if Path(default).is_dir():
            os.environ["REBAR_BFCL_DATA"] = default
    try:
        from training.eval_guard import bfcl_eval_function_names
        names = {str(n) for n in bfcl_eval_function_names()}
        if not names:
            print("BFCL name filter returned no names (check --bfcl-data)",
                  file=sys.stderr, flush=True)
        return names
    except Exception as exc:
        print("eval_guard unavailable (%s); no BFCL filter" % exc,
              file=sys.stderr, flush=True)
        return set()


def transform_rows(paths: Iterable[str], limit: int = 0, k: int = 12,
                   use_e5: bool = True, force_gold: bool = True,
                   filter_bfcl: bool = True, max_values: int = 16,
                   bfcl_data: str | None = None,
                   shuffle_candidates: bool = True, seed: int = 42,
                   ) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    exclude = _bfcl_names(bfcl_data) if filter_bfcl else set()
    out: list[dict] = []
    stats = {"files": 0, "read": 0, "kept": 0, "dropped_no_functions": 0,
             "dropped_bfcl_overlap": 0, "dropped_mode": 0,
             "gold_in_topk": 0, "gold_in_candidates": 0, "ledger_rows": 0}
    for path in paths:
        p = Path(path)
        if not p.is_file():
            continue
        stats["files"] += 1
        with p.open(encoding="utf-8") as fh:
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
                functions = _functions(row)
                if not functions:
                    stats["dropped_no_functions"] += 1
                    continue
                names = {str(fn["name"]) for fn in functions}
                if exclude and names & exclude:
                    stats["dropped_bfcl_overlap"] += 1
                    continue
                raw_mode = str(row.get("mode") or
                               ("call" if row.get("calls") else "no_call"))
                if raw_mode not in MODE_MAP:
                    stats["dropped_mode"] += 1
                    continue
                mode_name, mode_target = MODE_MAP[raw_mode]
                calls = _calls(row)
                if mode_name == "call" and not calls:
                    stats["dropped_mode"] += 1
                    continue
                if mode_name != "call":
                    calls = []
                enriched = enrich_row(row, max_values=max_values)
                candidates, cand_stats = select_candidates(
                    row, functions, calls, raw_mode, k, use_e5, force_gold)
                if not candidates:
                    stats["dropped_no_functions"] += 1
                    continue
                if shuffle_candidates:
                    rng.shuffle(candidates)
                    cand_stats["candidate_names"] = [
                        str(fn["name"]) for fn in candidates]
                cand_names = {str(fn["name"]) for fn in candidates}
                kept_calls = [call for call in calls
                              if call["name"] in cand_names]
                if calls and not kept_calls:
                    stats["dropped_mode"] += 1
                    continue
                out.append({
                    "id": row.get("id") or f"row-{stats['kept'] + 1}",
                    "query": enriched["query"],
                    "functions": candidates,
                    "calls": kept_calls,
                    "mode": raw_mode,
                    "mode_name": mode_name,
                    "mode_target": mode_target,
                    "source": row.get("source") or "",
                    "ledger_lines": enriched["ledger_lines"],
                    "ledger_spans": enriched["ledger_spans"],
                    "ledger_range": enriched["ledger_range"],
                    "current_turn": enriched["current_turn"],
                    **cand_stats,
                })
                stats["kept"] += 1
                stats["ledger_rows"] += bool(enriched["ledger_spans"])
                stats["gold_in_topk"] += bool(cand_stats["gold_in_topk"])
                stats["gold_in_candidates"] += bool(
                    cand_stats["gold_in_candidates"])
    return out, stats


def validate_labels(rows: list[dict], sample: int = 100,
                    max_len: int = 2048, max_tools: int = 12,
                    max_params: int = 10, max_calls: int = 3,
                    max_spans: int = 4, max_actions: int = 12,
                    ) -> dict:
    """Build real planner examples and report pointer-label coverage."""
    if not rows:
        return {"examples": 0}
    from transformers import AutoTokenizer
    from training.function_planner_data import build_example
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / ".cache" / "modernbert-base"))
    stats = {"attempted": 0, "examples": 0, "bound_args": 0,
             "unbound_args": 0, "unmapped_calls": 0, "truncated": 0}
    for row in rows[:sample]:
        stats["attempted"] += 1
        try:
            ex = build_example(
                row, tokenizer, max_length=max_len, max_tools=max_tools,
                max_params=max_params, max_calls=max_calls,
                max_spans=max_spans, max_actions=max_actions)
        except Exception:
            continue
        if ex is None:
            continue
        stats["examples"] += 1
        st = ex.get("stats") or {}
        for key in ("bound_args", "unbound_args", "unmapped_calls"):
            stats[key] += int(st.get(key, 0))
        stats["truncated"] += int(bool(st.get("truncated")))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True,
                    help="open JSONL source(s); BFCL files are never read here")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--max-ledger-values", type=int, default=16)
    ap.add_argument("--label-sample", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-tools", type=int, default=12)
    ap.add_argument("--max-params", type=int, default=10)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--max-actions", type=int, default=12)
    ap.add_argument("--no-e5", action="store_true")
    ap.add_argument("--no-force-gold", action="store_true")
    ap.add_argument("--no-bfcl-filter", action="store_true")
    ap.add_argument("--bfcl-data", default="")
    ap.add_argument("--no-shuffle-candidates", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows, stats = transform_rows(
        args.source, limit=args.limit, k=args.k, use_e5=not args.no_e5,
        force_gold=not args.no_force_gold, filter_bfcl=not args.no_bfcl_filter,
        max_values=args.max_ledger_values,
        bfcl_data=args.bfcl_data or None,
        shuffle_candidates=not args.no_shuffle_candidates, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"stats": stats, "out": str(out),
              "sources": args.source, "k": args.k,
              "force_gold": not args.no_force_gold}
    if args.label_sample:
        report["label_stats"] = validate_labels(
            rows, sample=args.label_sample, max_len=args.max_len,
            max_tools=args.max_tools, max_params=args.max_params,
            max_calls=args.max_calls, max_spans=args.max_spans,
            max_actions=args.max_actions)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1),
                                     encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
