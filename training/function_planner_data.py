"""Training data and supervised targets for the function planner.

Rows are schema-grounded function-calling examples from Savant plus open
datasets (Glaive/Hermes).  BFCL evaluation rows are excluded by function
identity before anything is encoded, using ``training.eval_guard``.

For every row this module builds the same structure the planner consumes:

* the encoded prompt (query span + one span per tool and per parameter),
* per (tool, call-slot) multiplicity labels,
* per (tool, slot, parameter) presence labels,
* start/end token targets for every argument value that is copyable from
  the query.

Values that cannot be located in the query keep their presence label but
carry no pointer target: they are honestly counted as unbound rather than
taught to disappear.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch.utils.data import Dataset

from model.function_planner import (
    _TYPE_INDEX,
    char_span_to_tokens,
    coerce_value,
    encode_planner_example,
    locate_value_span,
    type_family,
    values_equal,
)


def _calls_from_row(row: dict) -> list[dict] | None:
    calls = row.get("calls")
    if calls is None and row.get("target"):
        calls = [{"name": row.get("target"), "args": row.get("args") or {}}]
    if calls is None:
        return None
    out = []
    for call in calls:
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


def _functions_from_row(row: dict) -> list[dict]:
    funcs = row.get("functions") or row.get("tools") or []
    if isinstance(funcs, dict):
        funcs = [v[0] if isinstance(v, (tuple, list)) else v for v in funcs.values()]
    out = []
    for fn in funcs:
        if isinstance(fn, (tuple, list)) and fn:
            fn = fn[0]
        if not isinstance(fn, dict):
            continue
        if "function" in fn and isinstance(fn["function"], dict):
            fn = fn["function"]
        if fn.get("name"):
            out.append(fn)
    return out


def _sanitize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def locate_span_by_normalization(
    query_text: str,
    decl: dict,
    gold: Any,
    max_words: int = 12,
) -> tuple[int, int] | None:
    """Char span whose text normalises to ``gold``, shortest match first.

    This is what lets a row with a non-literal gold value ("last day of next
    month", "two hundred and fifty") still supervise the pointer: the span is
    chosen by the same deterministic normaliser used at inference.
    """
    words = list(re.finditer(r"\S+", query_text))
    for length in range(1, min(max_words, len(words)) + 1):
        for i in range(0, len(words) - length + 1):
            a = words[i].start()
            b = words[i + length - 1].end()
            got = coerce_value(query_text[a:b], decl, context=query_text)
            if got is not None and values_equal(got, gold, decl):
                return a, b
    return None


def load_function_rows(
    paths: Iterable[str | Path],
    limit: int | None = None,
    exclude_function_names: set[str] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Read jsonl rows, drop zero-tool/zero-call rows and eval identities."""
    exclude = {str(n) for n in (exclude_function_names or set())}
    exclude |= {_sanitize(n) for n in list(exclude)}
    rows: list[dict] = []
    stats = {"files": 0, "read": 0, "no_calls": 0, "no_tools": 0,
             "eval_overlap": 0, "kept": 0}
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        stats["files"] += 1
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["read"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                calls = _calls_from_row(row)
                tools = _functions_from_row(row)
                query = str(row.get("query") or row.get("Instruction") or
                            row.get("prompt") or "").strip()
                if calls is None or not query:
                    stats["no_calls"] += 1
                    continue
                if not tools:
                    stats["no_tools"] += 1
                    continue
                names = {str(f["name"]) for f in tools}
                names |= {_sanitize(n) for n in names}
                if exclude and names & exclude:
                    stats["eval_overlap"] += 1
                    continue
                rows.append({"query": query, "functions": tools, "calls": calls})
                stats["kept"] += 1
                if limit and len(rows) >= limit:
                    return rows, stats
    return rows, stats


def build_example(
    row: dict,
    tokenizer,
    max_length: int = 512,
    max_tools: int = 8,
    max_params: int = 10,
    max_calls: int = 3,
    max_enum: int = 8,
) -> dict[str, Any] | None:
    """Encode one row and derive every supervised target."""
    ex = encode_planner_example(
        tokenizer, row["query"], row["functions"], max_length=max_length,
        max_tools=max_tools, max_params=max_params)
    tools = ex["meta"]["tools"]
    if not tools:
        return None
    entries_by_tool = ex.pop("entries_by_tool")
    meta = ex["meta"]
    query_text = meta["query_text"]
    offsets = meta["query_offsets"]
    query_start = meta["query_start"]
    name_to_index = {str(fn["name"]): i for i, fn in enumerate(tools)}
    for i, fn in enumerate(tools):
        name_to_index.setdefault(_sanitize(fn["name"]), i)

    by_tool: dict[int, list[dict]] = {}
    unmapped = 0
    for call in row.get("calls") or []:
        idx = name_to_index.get(str(call["name"]))
        if idx is None:
            idx = name_to_index.get(_sanitize(str(call["name"])))
        if idx is None:
            unmapped += 1
            continue
        by_tool.setdefault(idx, []).append(call)

    T = len(tools)
    P = ex["param_type"].shape[1]
    S = max_calls
    active = torch.zeros(T, S)
    active_mask = torch.zeros(T, S)
    presence = torch.zeros(T, S, P)
    presence_mask = torch.zeros(T, S, P)
    span_start = torch.full((T, S, P), -100, dtype=torch.long)
    span_end = torch.full((T, S, P), -100, dtype=torch.long)
    enum_target = torch.full((T, S, P), -100, dtype=torch.long)
    bool_target = torch.full((T, S, P), -100, dtype=torch.long)
    # Enum choices per parameter, capped at the head's class budget; the last
    # class means "no enum value".
    enum_choices = [
        [list((e[1].get("enum") or []))[:max_enum] for e in entries]
        for entries in entries_by_tool]
    meta["param_decls"] = [[e[1] for e in entries]
                           for entries in entries_by_tool]
    meta["param_enums"] = enum_choices
    meta["param_families"] = [
        [type_family(e[1]) for e in entries] for entries in entries_by_tool]
    bound_args = 0
    unbound_args = 0
    normalized_args = 0

    for ti, _fn in enumerate(tools):
        entries = entries_by_tool[ti]
        calls_i = by_tool.get(ti, [])
        for slot in range(S):
            if slot < len(calls_i):
                active[ti, slot] = 1
                active_mask[ti, slot] = 1
                args = calls_i[slot].get("args") or {}
                used: set[tuple[int, int]] = set()
                for pi, (pname, decl, _span, _req) in enumerate(entries):
                    presence_mask[ti, slot, pi] = 1
                    choices = enum_choices[ti][pi]
                    has_arg = pname in args and args[pname] is not None
                    if choices:
                        enum_target[ti, slot, pi] = len(choices)
                        if has_arg:
                            for ci, choice in enumerate(choices):
                                if values_equal(args[pname], choice, decl):
                                    enum_target[ti, slot, pi] = ci
                                    break
                    if has_arg and type_family(decl) == _TYPE_INDEX["boolean"]:
                        bool_target[ti, slot, pi] = int(bool(args[pname]))
                    if not has_arg:
                        continue
                    presence[ti, slot, pi] = 1
                    char_span = locate_value_span(query_text, args[pname], used)
                    if char_span is None:
                        char_span = locate_span_by_normalization(
                            query_text, decl, args[pname])
                        if char_span is not None:
                            normalized_args += 1
                    if char_span is None:
                        unbound_args += 1
                        continue
                    tok_span = char_span_to_tokens(offsets, char_span)
                    if tok_span is None:
                        unbound_args += 1
                        continue
                    used.add(char_span)
                    span_start[ti, slot, pi] = query_start + tok_span[0]
                    span_end[ti, slot, pi] = query_start + tok_span[1]
                    bound_args += 1
            elif slot == len(calls_i):
                # One explicit negative slot teaches the stop decision.
                active_mask[ti, slot] = 1
            else:
                break

    ex.update({
        "active": active,
        "active_mask": active_mask,
        "presence": presence,
        "presence_mask": presence_mask,
        "span_start": span_start,
        "span_end": span_end,
        "enum_target": enum_target,
        "bool_target": bool_target,
        "gold_calls": row.get("calls") or [],
        "stats": {"unmapped_calls": unmapped, "bound_args": bound_args,
                  "normalized_args": normalized_args,
                  "unbound_args": unbound_args,
                  "truncated": ex.pop("truncated")},
    })
    return ex




class FunctionPlannerDataset(Dataset):
    def __init__(self, examples: Sequence[dict[str, Any]]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]


def collate_examples(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pad a batch to (max source, max tools, max params, max calls)."""
    B = len(batch)
    max_s = max(x["input_ids"].numel() for x in batch)
    max_t = max(x["tool_mask"].shape[0] for x in batch)
    max_p = max(x["param_token_mask"].shape[1] for x in batch)
    S = batch[0]["active"].shape[1]
    pad_id = 0
    out = {
        "input_ids": torch.full((B, max_s), pad_id, dtype=torch.long),
        "attention_mask": torch.zeros(B, max_s, dtype=torch.long),
        "query_mask": torch.zeros(B, max_s, dtype=torch.bool),
        "tool_mask": torch.zeros(B, max_t, max_s),
        "param_token_mask": torch.zeros(B, max_t, max_p, max_s),
        "param_type": torch.zeros(B, max_t, max_p, dtype=torch.long),
        "param_required": torch.zeros(B, max_t, max_p, dtype=torch.long),
        "active": torch.zeros(B, max_t, S),
        "active_mask": torch.zeros(B, max_t, S),
        "presence": torch.zeros(B, max_t, S, max_p),
        "presence_mask": torch.zeros(B, max_t, S, max_p),
        "span_start": torch.full((B, max_t, S, max_p), -100, dtype=torch.long),
        "span_end": torch.full((B, max_t, S, max_p), -100, dtype=torch.long),
        "enum_target": torch.full((B, max_t, S, max_p), -100,
                                  dtype=torch.long),
        "bool_target": torch.full((B, max_t, S, max_p), -100,
                                  dtype=torch.long),
        "meta": [x["meta"] for x in batch],
        "gold_calls": [x["gold_calls"] for x in batch],
    }
    for i, x in enumerate(batch):
        s = x["input_ids"].numel()
        t = x["tool_mask"].shape[0]
        p = x["param_token_mask"].shape[1]
        out["input_ids"][i, :s] = x["input_ids"]
        out["attention_mask"][i, :s] = x["attention_mask"]
        out["query_mask"][i, :s] = x["query_mask"]
        out["tool_mask"][i, :t, :s] = x["tool_mask"]
        out["param_token_mask"][i, :t, :p, :s] = x["param_token_mask"]
        out["param_type"][i, :t, :p] = x["param_type"]
        out["param_required"][i, :t, :p] = x["param_required"]
        out["active"][i, :t] = x["active"]
        out["active_mask"][i, :t] = x["active_mask"]
        out["presence"][i, :t, :, :p] = x["presence"]
        out["presence_mask"][i, :t, :, :p] = x["presence_mask"]
        out["span_start"][i, :t, :, :p] = x["span_start"]
        out["span_end"][i, :t, :, :p] = x["span_end"]
        out["enum_target"][i, :t, :, :p] = x["enum_target"]
        out["bool_target"][i, :t, :, :p] = x["bool_target"]
    return out
