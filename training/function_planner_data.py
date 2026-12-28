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
    QUERY_PREFIX,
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
                if benchmark_hashes and any(
                        isinstance(fn, dict)
                        and schema_hash(fn) in benchmark_hashes
                        for fn in tools):
                    stats["benchmark_schema"] += 1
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


def canonical_value_text(value: Any) -> str:
    """The canonical spelling the value decoder must be able to emit."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False,
                          sort_keys=isinstance(value, dict))
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _as_bool(value: Any) -> bool | None:
    """Polarity of a gold argument, or None when it is not boolean-shaped.

    ``bool("false")`` is True, so a string gold must be read, not cast.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "on"):
        return True
    if text in ("false", "0", "no", "n", "off", ""):
        return False
    return None


def _find_fragment(query: str, fragment: str, start: int = 0) -> int | None:
    """First occurrence at or after ``start``, preferring word-bounded matches."""
    positions = [start + m.start()
                 for m in re.finditer(re.escape(fragment), query[start:])]
    if not positions:
        return None
    for pos in positions:
        before = query[pos - 1] if pos > 0 else " "
        after = query[pos + len(fragment)] if pos + len(fragment) < len(query) else " "
        if not before.isalnum() and not after.isalnum():
            return pos
    return positions[0]


def token_text_matches(
    query_text: str,
    offsets: Sequence[tuple[int, int]],
    tok: tuple[int, int],
    fragment: str,
    decl: Any,
) -> bool:
    """Whether copying the whole token span normalises to ``fragment``.

    The pointer copies tokens, not characters: a fragment that starts or ends
    inside a token can never be reconstructed at inference, so its target is
    rejected instead of teaching the head a span that decodes to other text.
    """
    token_text = query_text[offsets[tok[0]][0]:offsets[tok[1]][1]]
    got = coerce_value(token_text, decl, context=query_text)
    want = coerce_value(fragment, decl, context=query_text)
    if got is None or want is None:
        return token_text.strip() == fragment.strip()
    return values_equal(got, want, decl)


def _word_bounded(query: str, pos: int, length: int) -> bool:
    before = query[pos - 1] if pos > 0 else " "
    after = query[pos + length] if pos + length < len(query) else " "
    return not before.isalnum() and not after.isalnum()


def assign_fragment_spans(
    query: str,
    fragments: Sequence[str],
    search_start: int = 0,
) -> list[tuple[int, int]] | None:
    """One distinct, non-overlapping query occurrence per fragment.

    The runtime pointer selects spans left to right and refuses overlaps, so a
    decomposition whose fragments cannot be laid out that way is not
    realisable and must be rejected rather than trained on.  Fragments are
    assigned in query order and the result is returned in fragment order.
    """
    first = [_find_fragment(query, frag, search_start) for frag in fragments]
    if any(pos is None for pos in first):
        return None
    order = sorted(range(len(fragments)),
                   key=lambda k: (first[k], -len(fragments[k])))
    spans: list[tuple[int, int] | None] = [None] * len(fragments)
    cursor = search_start
    for k in order:
        frag = fragments[k]
        pos = _find_fragment(query, frag, cursor)
        if pos is None:
            return None
        spans[k] = (pos, pos + len(frag))
        cursor = pos + len(frag)
    return spans  # type: ignore[return-value]


def decompose_value_actions(
    gold_text: str,
    query: str,
    max_spans: int,
    max_actions: int,
    search_start: int = 0,
) -> tuple[list[str], list[int]] | None:
    """Greedy copy+literal decomposition of a canonical value.

    Returns ``(copied_fragments, action_ids)`` or None when the value needs
    material that is neither in the query nor in the literal vocabulary.
    Action ids follow the head's layout: 1..K copy, 1+K..K+L literal.
    """
    from model.function_planner import VALUE_LITERALS

    literals = sorted(VALUE_LITERALS, key=len, reverse=True)
    actions: list[int] = []
    fragments: list[str] = []
    i = 0
    while i < len(gold_text):
        best = None
        best_pos = None
        for j in range(len(gold_text), i, -1):
            frag = gold_text[i:j]
            if not frag.strip():
                continue
            pos = _find_fragment(query, frag, search_start)
            if pos is not None:
                best, best_pos = frag, pos
                break
        lit = next((l for l in literals if gold_text.startswith(l, i)), None)
        # A one-character copy from the middle of a word ("t" from "star") is
        # noise that trains a pointer to a different token than it means.  A
        # literal of equal or greater length is preferred there.
        bounded = best is not None and _word_bounded(query, best_pos, len(best))
        use_copy = best is not None and (
            len(best) > 1 or bounded or lit is None)
        if use_copy and (lit is None or len(best) >= len(lit)):
            if best not in fragments:
                if len(fragments) >= max_spans:
                    return None
                fragments.append(best)
            actions.append(1 + fragments.index(best))
            i += len(best)
        elif lit is not None:
            actions.append(1 + max_spans + VALUE_LITERALS.index(lit))
            i += len(lit)
        else:
            return None
        if len(actions) > max_actions:
            return None
    if not actions:
        return None
    # Span indices are query order, not gold order: the runtime selects spans
    # left to right, so training and inference must agree on what COPY k means.
    # The same assignment also proves the fragments fit into distinct,
    # non-overlapping spans, which is all the pointer can ever select.
    positions = assign_fragment_spans(query, fragments, search_start)
    if positions is None:
        return None
    order = sorted(range(len(fragments)), key=lambda k: positions[k][0])
    remap = {old: new for new, old in enumerate(order)}
    fragments = [fragments[k] for k in order]
    actions = [(1 + remap[a - 1]) if 1 <= a <= max_spans else a
               for a in actions]
    return fragments, actions


def build_example(
    row: dict,
    tokenizer,
    max_length: int = 512,
    max_tools: int = 8,
    max_params: int = 10,
    max_calls: int = 3,
    max_enum: int = 8,
    max_spans: int = 4,
    max_actions: int = 12,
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
    K = max_spans
    L = max_actions
    from model.function_planner import VALUE_LITERALS
    stop_action = 1 + K + len(VALUE_LITERALS)
    active = torch.zeros(T, S)
    active_mask = torch.zeros(T, S)
    presence = torch.zeros(T, S, P)
    presence_mask = torch.zeros(T, S, P)
    span_start = torch.full((T, S, P, K), -100, dtype=torch.long)
    span_end = torch.full((T, S, P, K), -100, dtype=torch.long)
    span_gate = torch.zeros(T, S, P, K)
    action_target = torch.full((T, S, P, L), -100, dtype=torch.long)
    enum_target = torch.full((T, S, P), -100, dtype=torch.long)
    bool_target = torch.full((T, S, P), -100, dtype=torch.long)
    source_target = torch.full((T, S, P), -100, dtype=torch.long)
    ledger_range = row.get("ledger_range")
    if isinstance(ledger_range, (list, tuple)) and len(ledger_range) == 2:
        ledger_range = (
            int(ledger_range[0]) + len(QUERY_PREFIX),
            int(ledger_range[1]) + len(QUERY_PREFIX),
        )
    else:
        ledger_range = None

    def _in_ledger(span: tuple[int, int]) -> bool:
        return bool(ledger_range is not None
                    and span[0] >= ledger_range[0]
                    and span[1] <= ledger_range[1])
    enum_choices = [
        [list((e[1].get("enum") or []))[:max_enum]
         if isinstance(e[1], dict) else [] for e in entries]
        for entries in entries_by_tool]
    meta["param_decls"] = [[e[1] for e in entries]
                           for entries in entries_by_tool]
    meta["param_enums"] = enum_choices
    meta["param_families"] = [
        [type_family(e[1]) for e in entries] for entries in entries_by_tool]
    bound_args = 0
    unbound_args = 0
    normalized_args = 0
    action_args = 0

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
                    source_kind = None
                    if choices:
                        enum_target[ti, slot, pi] = len(choices)
                        if has_arg:
                            for ci, choice in enumerate(choices):
                                if values_equal(args[pname], choice, decl):
                                    enum_target[ti, slot, pi] = ci
                                    source_kind = 2
                                    break
                    if has_arg and type_family(decl) == _TYPE_INDEX["boolean"]:
                        bt = _as_bool(args[pname])
                        if bt is not None:
                            bool_target[ti, slot, pi] = int(bt)
                            source_kind = 3
                    if not has_arg:
                        source_target[ti, slot, pi] = 4
                        continue
                    presence[ti, slot, pi] = 1
                    gold = args[pname]
                    decomp = decompose_value_actions(
                        canonical_value_text(gold), query_text, K, L - 1,
                        search_start=len(QUERY_PREFIX))
                    placed = False
                    if decomp is not None:
                        fragments, actions = decomp
                        positions = assign_fragment_spans(
                            query_text, fragments, len(QUERY_PREFIX))
                        spans_ok = positions is not None
                        if spans_ok:
                            for k, (frag, pos) in enumerate(
                                    zip(fragments, positions)):
                                tok = char_span_to_tokens(
                                    offsets, (pos[0], pos[0] + len(frag)))
                                if tok is None:
                                    spans_ok = False
                                    break
                                # The pointer copies whole tokens, not the
                                # character fragment: a fragment whose token
                                # text normalises differently cannot be
                                # reconstructed at inference.
                                if not token_text_matches(
                                        query_text, offsets, tok, frag, decl):
                                    spans_ok = False
                                    break
                                span_start[ti, slot, pi, k] = query_start + tok[0]
                                span_end[ti, slot, pi, k] = query_start + tok[1]
                                span_gate[ti, slot, pi, k] = 1
                        if spans_ok:
                            placed = True
                            bound_args += 1
                            if source_kind is None:
                                source_kind = (1 if all(_in_ledger(pos)
                                                        for pos in positions)
                                               else 0)
                            # Every decomposable value supervises the action
                            # sequence, including a plain single copy: the
                            # decoder must also learn to stop, and the copy
                            # rows are the only abundant action data.
                            action_target[ti, slot, pi, :len(actions)] = \
                                torch.tensor(actions, dtype=torch.long)
                            if len(actions) < L:
                                action_target[ti, slot, pi, len(actions)] = \
                                    stop_action
                            action_args += 1
                    if not placed:
                        char_span = locate_value_span(query_text, gold, used)
                        if char_span is None:
                            char_span = locate_span_by_normalization(
                                query_text, decl, gold)
                            if char_span is not None:
                                normalized_args += 1
                        if char_span is not None:
                            tok = char_span_to_tokens(offsets, char_span)
                            if tok is not None and not token_text_matches(
                                    query_text, offsets, tok,
                                    canonical_value_text(gold), decl):
                                tok = None
                            if tok is not None:
                                used.add(char_span)
                                span_start[ti, slot, pi, 0] = query_start + tok[0]
                                span_end[ti, slot, pi, 0] = query_start + tok[1]
                                span_gate[ti, slot, pi, 0] = 1
                                bound_args += 1
                                if source_kind is None:
                                    source_kind = (1 if _in_ledger(char_span)
                                                   else 0)
                                source_target[ti, slot, pi] = source_kind
                                continue
                        unbound_args += 1
                    if source_kind is None:
                        text = canonical_value_text(gold)
                        source_kind = (3 if all(ch in VALUE_LITERALS
                                               for ch in text) else 4)
                    source_target[ti, slot, pi] = source_kind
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
        "span_gate": span_gate,
        "action_target": action_target,
        "enum_target": enum_target,
        "bool_target": bool_target,
        "source_target": source_target,
        "gold_calls": row.get("calls") or [],
        "stats": {"unmapped_calls": unmapped, "bound_args": bound_args,
                  "normalized_args": normalized_args,
                  "action_args": action_args,
                  "unbound_args": unbound_args,
                  "dropped_calls": sum(max(0, len(c) - S)
                                       for c in by_tool.values()),
                  "truncated": ex.pop("truncated")},
        "mode_target": int(row.get("mode_target", -1)),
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
    """Pad a batch to (max source, tools, params, calls, spans, actions)."""
    B = len(batch)
    max_s = max(x["input_ids"].numel() for x in batch)
    max_t = max(x["tool_mask"].shape[0] for x in batch)
    max_p = max(x["param_token_mask"].shape[1] for x in batch)
    max_k = max(x["span_start"].shape[-1] for x in batch)
    max_l = max(x["action_target"].shape[-1] for x in batch)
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
        "span_start": torch.full((B, max_t, S, max_p, max_k), -100,
                                 dtype=torch.long),
        "span_end": torch.full((B, max_t, S, max_p, max_k), -100,
                               dtype=torch.long),
        "span_gate": torch.zeros(B, max_t, S, max_p, max_k),
        "action_target": torch.full((B, max_t, S, max_p, max_l), -100,
                                    dtype=torch.long),
        "enum_target": torch.full((B, max_t, S, max_p), -100,
                                  dtype=torch.long),
        "bool_target": torch.full((B, max_t, S, max_p), -100,
                                  dtype=torch.long),
        "source_target": torch.full((B, max_t, S, max_p), -100,
                                    dtype=torch.long),
        "meta": [x["meta"] for x in batch],
        "gold_calls": [x["gold_calls"] for x in batch],
        "mode_target": torch.tensor(
            [int(x.get("mode_target", -1)) for x in batch], dtype=torch.long),
    }
    for i, x in enumerate(batch):
        s = x["input_ids"].numel()
        t = x["tool_mask"].shape[0]
        p = x["param_token_mask"].shape[1]
        k = x["span_start"].shape[-1]
        l = x["action_target"].shape[-1]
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
        out["span_start"][i, :t, :, :p, :k] = x["span_start"]
        out["span_end"][i, :t, :, :p, :k] = x["span_end"]
        out["span_gate"][i, :t, :, :p, :k] = x["span_gate"]
        out["action_target"][i, :t, :, :p, :l] = x["action_target"]
        out["enum_target"][i, :t, :, :p] = x["enum_target"]
        out["bool_target"][i, :t, :, :p] = x["bool_target"]
        out["source_target"][i, :t, :, :p] = x["source_target"]
    return out
