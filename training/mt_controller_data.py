"""Turn the audited open MT rows into controller-training examples.

Each example adds explicit act/mode labels, typed call/argument-source labels,
and a bounded DialogueState projection.  No BFCL row is read here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from organ.dialogue_state import DialogueState
from organ.mt_schema_world import SchemaWorld, split_call
from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name

ALLOWED_SOURCES = {"apigen-mt", "open-single", "synthetic-open"}


def normalize_call(raw: Any) -> dict | None:
    name, args = split_call(raw)
    if not name:
        return None
    return {"name": name, "args": dict(args or {})}


def _row_mode(row: dict, calls: list[dict], missing: list[str],
              world: SchemaWorld) -> str:
    if calls:
        if missing and len(calls) == 1:
            return "need_slot"
        return "call"
    raw = str(row.get("mode") or "").strip().lower()
    if raw in ("clarify", "need_slot", "need_method", "recover"):
        # Clarify is only a positive label when the ledger actually proves a
        # missing slot/method.  Otherwise it collapses into no_call and the
        # controller must not learn a blanket ask behaviour.
        try:
            state = DialogueState.from_dict(row.get("state") or {})
        except Exception:
            state = DialogueState()
        has_need = bool(state.pending)
        if state.goal is not None and state.goal.missing():
            has_need = True
        if any(not world.validate_call(c["name"], c["args"]).ok
               for c in calls):
            has_need = True
        return "need_slot" if has_need else "no_call"
    return "no_call"


def _user_act(row: dict, mode: str) -> str:
    explicit = str(row.get("user_act") or "").strip().lower()
    if explicit:
        return explicit
    if mode == "call":
        q = str(row.get("query") or "").strip().lower()
        if q.startswith(("yes", "sure", "go ahead", "please proceed",
                         "do it", "ok")):
            return "confirm"
        return "request"
    if mode == "need_slot":
        return "need_info"
    return "statement"


def _entity_source(value: Any, param: str, state: DialogueState,
                   query: str, card, row: dict) -> tuple[str, dict | None]:
    text = str(value) if isinstance(value, (str, int, float)) else ""
    if text and text in str(query or ""):
        return "current_span", None
    for entity in state.entities:
        if not entity.valid:
            continue
        if str(entity.value) == text:
            return "ledger_entity", {
                "arg": param, "turn": entity.turn,
                "method": entity.producer, "field": entity.field,
                "source": entity.source}
    for item in reversed(state.recent_results or []):
        if text and text in str(item):
            return "prior_result", {"arg": param, "turn": state.turn,
                                    "field": "result"}
    if card is not None and card.enum_values(param) and value in card.enum_values(param):
        return "enum", None
    return "unknown", None


def label_row(row: dict) -> dict:
    functions = [f for f in (row.get("functions") or [])
                 if isinstance(f, dict) and f.get("name")]
    world = SchemaWorld.from_offered(functions)
    calls = [c for c in (normalize_call(x)
                         for x in (row.get("calls") or [])) if c]
    state = DialogueState.from_dict(row.get("state") or {})
    missing: list[str] = []
    for call in calls:
        check = world.validate_call(call["name"], call["args"])
        missing.extend(i.detail for i in check.issues
                       if i.code == "missing_required")
    mode = _row_mode(row, calls, missing, world)
    query = str(row.get("query") or "")
    arg_sources: list[dict] = []
    dependencies: list[dict] = []
    mutating: list[bool] = []
    for call in calls:
        card = world.get(call["name"])
        mutating.append(bool(card and card.mutating))
        sources = {}
        for param, value in call["args"].items():
            source, dependency = _entity_source(
                value, param, state, query, card, row)
            sources[param] = source
            if dependency is not None:
                dependencies.append({"call": call["name"], **dependency})
        arg_sources.append(sources)
    out = dict(row)
    out.update({
        "mode": mode,
        "user_act": _user_act(row, mode),
        "calls": calls if mode in ("call", "repair") else [],
        "arg_sources": arg_sources,
        "dependencies": dependencies,
        "mutating": mutating,
        "state_summary": state.summary(),
        "state_contract_version": state.contract_version,
    })
    if "mode_target" not in out:
        out["mode_target"] = {
            "call": 0, "repair": 0,
            "need_slot": 1, "need_method": 3,
            "no_call": 2}.get(mode, 2)
    return out


def build_examples(paths: Iterable[str],
                   eval_data: str | None = None) -> tuple[list[dict], dict]:
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    reverse = {sanitize_tool_name(n): n for n in exclude}
    rows: list[dict] = []
    stats = {"read": 0, "kept": 0, "rejected": 0,
             "eval_overlap": 0, "source_not_allowed": 0, "bad_json": 0}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["read"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    stats["rejected"] += 1
                    stats["bad_json"] += 1
                    continue
                if str(row.get("source") or "") not in ALLOWED_SOURCES:
                    stats["rejected"] += 1
                    stats["source_not_allowed"] += 1
                    continue
                names = {str(f.get("name")) for f in row.get("functions") or []
                         if isinstance(f, dict) and f.get("name")}
                if names & exclude or {sanitize_tool_name(n) for n in names} & set(reverse):
                    stats["rejected"] += 1
                    stats["eval_overlap"] += 1
                    continue
                rows.append(label_row(row))
                stats["kept"] += 1
    return rows, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-data", default="")
    args = ap.parse_args()
    rows, stats = build_examples(args.inputs, args.eval_data or None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(stats, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
