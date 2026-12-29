"""Open-only state-conditioned multi-turn examples.

The loader turns APIGen-MT trajectories (CC-BY-NC-4.0, tau-bench retail/airline)
and local open single-turn function data into per-turn planner rows carrying:

- a state summary built by :class:`organ.dialogue_state.DialogueState`;
- offered function schemas;
- the gold call list (possibly empty);
- the response mode label;
- dependency provenance for call arguments used by the dependency head.

BFCL v4 multi-turn episodes, gold calls and BFCL-derived Savant corpora are
never read here.  Function-name exclusions are applied before a row is kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from organ.dialogue_state import DialogueState
from organ.mt_plan import compose_query
from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.function_planner_data import _functions_from_row, _calls_from_row

MODE_LABELS = ("call", "clarify", "no_call", "missing_function")
MODE_INDEX = {label: i for i, label in enumerate(MODE_LABELS)}
MODE_INDEX["direct"] = MODE_INDEX["no_call"]


def _parse_json(value: Any, default: Any = None) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value is None:
        return default
    try:
        return json.loads(str(value))
    except Exception:
        return default


def _tools(raw: Any) -> list[dict]:
    data = _parse_json(raw, raw)
    if isinstance(data, dict) and "functions" in data:
        data = data["functions"]
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        if isinstance(item, dict) and item.get("name"):
            out.append(item)
    return out


def _call(raw: Any) -> dict | None:
    data = _parse_json(raw, raw)
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        return None
    name = data.get("name") or data.get("function")
    if not name:
        return None
    args = data.get("arguments", data.get("args", {}))
    args = _parse_json(args, args)
    return {"name": str(name), "args": dict(args or {}) if isinstance(args, dict) else {}}


def _dependencies(state: DialogueState, call: Mapping[str, Any]) -> list[dict]:
    rows = []
    for arg, value in (call.get("args") or {}).items():
        if isinstance(value, (dict, list)):
            continue
        found = None
        for entity in reversed(state.entities):
            if entity.value == value:
                found = entity
                break
        if found is not None:
            rows.append({
                "arg": str(arg), "kind": found.kind,
                "turn": found.turn, "tool": found.producer,
                "field": found.field, "value": value,
            })
    return rows


def _row(query: str, tools: list[dict], calls: list[dict], mode: str,
         dependencies: list[dict], state: DialogueState,
         source: str) -> dict:
    return {
        "query": query,
        "functions": tools,
        "calls": calls,
        "mode": mode,
        "mode_target": MODE_INDEX[mode],
        "dependencies": dependencies,
        "state": state.to_dict(),
        "source": source,
    }


def load_apigen_mt(path: str | Path, limit: int | None = None,
                   exclude_names: set[str] | None = None) -> tuple[list[dict], dict]:
    """Per-assistant-turn rows from an APIGen-MT ShareGPT-like file."""
    exclude = {str(n) for n in (exclude_names or set())}
    exclude |= {sanitize_tool_name(n) for n in list(exclude)}
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise ValueError("APIGen-MT file must be a JSON list")
    rows: list[dict] = []
    stats = {"dialogues": 0, "rows": 0, "calls": 0, "nocall": 0,
             "overlap": 0, "skipped": 0}
    for dialogue in raw:
        if limit and len(rows) >= limit:
            break
        stats["dialogues"] += 1
        tools = _tools(dialogue.get("tools"))
        names = {str(t.get("name")) for t in tools}
        names |= {sanitize_tool_name(n) for n in names}
        if not tools or (exclude and names & exclude):
            stats["overlap"] += 1
            continue
        state = DialogueState()
        current_user = ""
        recent_obs: list[Any] = []
        pending_call: dict | None = None
        for turn in dialogue.get("conversations") or []:
            role = str(turn.get("from") or "")
            value = turn.get("value")
            if role == "human":
                current_user = str(value or "").strip()
                state.observe_user(current_user)
                continue
            if role == "observation":
                obs = _parse_json(value, value)
                recent_obs.append(obs)
                if pending_call is not None:
                    state.record_call(pending_call["name"],
                                      pending_call.get("args") or {}, obs)
                    pending_call = None
                continue
            if role == "function_call":
                call = _call(value)
                if call is None:
                    stats["skipped"] += 1
                    continue
                pending_call = call
                deps = _dependencies(state, call)
                query = compose_query(
                    current_user, previous=recent_obs[-3:],
                    state_lines=[state.summary()] if state.summary() else [],
                )
                rows.append(_row(query, tools, [call], "call", deps,
                                 state, "apigen-mt"))
                stats["rows"] += 1
                stats["calls"] += 1
                if limit and len(rows) >= limit:
                    break
                continue
            if role == "gpt":
                text = str(value or "").strip()
                reply = "clarify" if text.endswith("?") or "?" in text else "direct"
                query = compose_query(
                    current_user, previous=recent_obs[-3:],
                    state_lines=[state.summary()] if state.summary() else [],
                )
                rows.append(_row(query, tools, [], reply, [], state,
                                 "apigen-mt"))
                stats["rows"] += 1
                stats["nocall"] += 1
                if limit and len(rows) >= limit:
                    break
    return rows, stats


def load_open_single_turn(paths: Iterable[str | Path], limit: int | None = None,
                          exclude_names: set[str] | None = None
                          ) -> tuple[list[dict], dict]:
    """Open single-turn function rows as state-empty call turns."""
    from training.function_planner_data import load_function_rows
    raw, stats = load_function_rows(paths, limit=limit,
                                    exclude_function_names=exclude_names)
    rows = []
    for item in raw:
        state = DialogueState()
        rows.append(_row(item["query"], item["functions"], item["calls"],
                         "call", [], state, "open-single"))
    return rows, stats


def augment_single_turn(rows: list[dict], variants: int = 3,
                        catalog_size: int = 16, seed: int = 1) -> list[dict]:
    """Add distractor schemas to open single-turn rows.

    Open corpora usually offer 2-5 tools per row; BFCL offers 18-30.  Sampling
    other open functions into the catalogue teaches schema-conditioned
    selection without naming any BFCL function.
    """
    import random
    rng = random.Random(seed)
    pool: dict[str, dict] = {}
    for row in rows:
        for fn in row.get("functions") or []:
            name = str(fn.get("name") or "")
            if name:
                pool.setdefault(name, fn)
    names = sorted(pool)
    out: list[dict] = []
    for row in rows:
        base = {str(fn.get("name")): fn
                for fn in row.get("functions") or [] if fn.get("name")}
        target = max(len(base), min(catalog_size, len(pool)))
        for _ in range(max(1, int(variants))):
            chosen = dict(base)
            if len(chosen) < target:
                extras = [n for n in names if n not in chosen]
                rng.shuffle(extras)
                for name in extras[: target - len(chosen)]:
                    chosen[name] = pool[name]
            funcs = list(chosen.values())
            rng.shuffle(funcs)
            out.append(_row(
                row["query"], funcs, row.get("calls") or [], "call",
                list(row.get("dependencies") or []),
                DialogueState.from_dict(row.get("state") or {}),
                "open-single"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apigen-mt", default="")
    ap.add_argument("--open-single", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-data", default="")
    args = ap.parse_args()
    if args.eval_data:
        import os
        os.environ["BFCL_OFFICIAL_DATA"] = args.eval_data
    exclude = set()
    try:
        exclude = bfcl_eval_function_names(args.eval_data or None)
    except Exception:
        exclude = set()
    rows = []
    stats = {}
    if args.apigen_mt:
        got, stats["apigen_mt"] = load_apigen_mt(
            args.apigen_mt, limit=args.limit or None,
            exclude_names=exclude)
        rows.extend(got)
    if args.open_single:
        got, stats["open_single"] = load_open_single_turn(
            args.open_single, limit=args.limit or None,
            exclude_names=exclude)
        rows.extend(got)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), **stats}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
