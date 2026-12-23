"""Grading helpers for the function planner (Savant held-out and BFCL).

BFCL is never a training source; these functions only score predictions.
"""
from __future__ import annotations

import json
from typing import Any, Iterable, Sequence

from model.function_planner import _params_of, values_equal


def _container_hit(v: Any, got: Any) -> bool:
    """One accepted gold container value against what the call bound.

    BFCL wraps every expected value in a list of accepted spellings, and a
    container answer nests that convention (dict leaves are lists, list items
    may be lists).  Structural equality on raw JSON would mark a correct call
    wrong, so compare shape first and let each leaf accept any listed value.
    (Same convention as tool_system/bfcl_run.py.)
    """
    if v == got:
        return True
    if isinstance(v, dict) and isinstance(got, dict):
        return set(v) == set(got) and all(
            _container_hit(x, got[k]) for k in v
            for x in (v[k] if isinstance(v[k], list) else [v[k]]))
    if isinstance(v, list):
        if any(_container_hit(x, got) for x in v):
            return True
        if isinstance(got, list):
            return len(v) == len(got) and all(
                _container_hit(a, b) for a, b in zip(v, got))
        return False
    return False


def _accepted_hit(values: Sequence[Any], got: Any, has_arg: bool) -> bool:
    if not has_arg:
        # An omitted optional argument is accepted only when gold allows "".
        return "" in [v for v in values if isinstance(v, str)]
    for v in values:
        if v == "" and got is None:
            return True
        if isinstance(v, (int, float)) and not isinstance(v, bool) \
                and isinstance(got, (int, float)) and not isinstance(got, bool):
            if abs(float(got) - float(v)) < 1e-6:
                return True
        elif isinstance(v, str) and isinstance(got, str):
            if got.strip().lower() == v.strip().lower():
                return True
        elif isinstance(v, (list, dict)):
            if _container_hit(v, got):
                return True
        elif v == got:
            return True
    return False


def _call_name(call: dict) -> str:
    return str(next(iter(call))) if call else ""


def _call_args(call: dict) -> dict:
    return next(iter(call.values())) if call else {}


def _as_call(call: dict) -> dict:
    """Accept both ``{name: args}`` and Savant's ``{name, args}`` shapes."""
    if isinstance(call, dict) and "name" in call:
        return {str(call["name"]): dict(call.get("args") or {})}
    return call


def grade_bfcl(
    pred_calls: Sequence[dict],
    gold_calls: Sequence[dict],
    strict_extra_args: bool = False,
) -> dict[str, Any]:
    """Score one BFCL instance: call-name match and accepted-value args."""
    unused = list(range(len(pred_calls)))
    matched = 0
    args_hit = args_total = 0
    for gold in gold_calls:
        gold = _as_call(gold)
        gname = _call_name(gold)
        gargs = _call_args(gold)
        best = None
        for j in unused:
            if _call_name(pred_calls[j]) == gname:
                best = j
                break
        if best is None:
            args_total += len(gargs)
            continue
        pid = unused.pop(unused.index(best))
        pargs = _call_args(pred_calls[pid])
        ok = True
        for arg, accepted in gargs.items():
            args_total += 1
            has = arg in pargs
            if _accepted_hit(accepted if isinstance(accepted, list) else [accepted],
                             pargs.get(arg), has):
                args_hit += 1
            else:
                ok = False
        if strict_extra_args:
            extra = set(pargs) - set(gargs)
            if extra:
                ok = False
        if ok:
            matched += 1
    call_ok = matched == len(gold_calls) and len(pred_calls) == len(gold_calls)
    gold_names = sorted(_call_name(_as_call(c)) for c in gold_calls)
    pred_names = sorted(_call_name(c) for c in pred_calls)
    return {
        "call_ok": call_ok,
        "tool_ok": gold_names == pred_names,
        "calls_matched": matched,
        "calls_gold": len(gold_calls),
        "args_hit": args_hit,
        "args_total": args_total,
    }


def grade_savant(
    pred_calls: Sequence[dict],
    gold_calls: Sequence[dict],
    tools: Sequence[dict],
) -> dict[str, Any]:
    """Strict held-out scoring: same call multiset and every gold arg equal."""
    decls = {}
    for fn in tools:
        props, _req = _params_of(fn)
        decls[str(fn["name"])] = props

    def args_equal(gname: str, got: dict, gold: dict) -> bool:
        if set(got) != set(gold):
            return False
        props = decls.get(gname, {})
        return all(values_equal(got[k], gold[k], props.get(k)) for k in gold)

    unused = list(range(len(pred_calls)))
    matched = 0
    tool_hits = 0
    arg_hit = arg_total = 0
    for gold in gold_calls:
        gold = _as_call(gold)
        gname, gargs = _call_name(gold), _call_args(gold)
        found = None
        for j in unused:
            if _call_name(pred_calls[j]) == gname and args_equal(
                    gname, _call_args(pred_calls[j]), gargs):
                found = j
                break
        if found is not None:
            unused.pop(unused.index(found))
            matched += 1
        # Arg-level accounting independent of the exact-call decision.
        same_name = [j for j in unused if _call_name(pred_calls[j]) == gname]
        pargs = _call_args(pred_calls[same_name[0]]) if same_name else {}
        for k, v in gargs.items():
            arg_total += 1
            if k in pargs and values_equal(pargs[k], v, decls.get(gname, {}).get(k)):
                arg_hit += 1
    gold_norm = [_as_call(c) for c in gold_calls]
    gold_names = sorted(_call_name(c) for c in gold_norm)
    pred_names = sorted(_call_name(c) for c in pred_calls)
    if gold_names == pred_names:
        tool_hits = 1
    return {
        "call_ok": matched == len(gold_calls) and len(pred_calls) == len(gold_calls),
        "tool_ok": tool_hits,
        "calls_matched": matched,
        "calls_gold": len(gold_calls),
        "args_hit": arg_hit,
        "args_total": arg_total,
    }


def aggregate(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    n = max(1, len(rows))

    def rate(key: str) -> float:
        return sum(float(r.get(key) or 0) for r in rows) / n

    args_hit = sum(r.get("args_hit", 0) for r in rows)
    args_total = sum(r.get("args_total", 0) for r in rows)
    return {
        "n": len(rows),
        "call_em": rate("call_ok"),
        "tool_em": rate("tool_ok"),
        "args_acc": args_hit / max(1, args_total),
        "args_hit": args_hit,
        "args_total": args_total,
    }


def gold_to_accepted(calls: Sequence[dict]) -> list[dict]:
    """Savant/plain calls -> BFCL possible-answer shape (one accepted value)."""
    return [{str(c["name"]): {k: [v] for k, v in (c.get("args") or {}).items()}}
            for c in calls]


def dump_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_bfcl_split(
    bfcl_dir: str,
    split: str = "simple",
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Load one BFCL split with its accepted-answer file.

    ``simple`` uses the local v3 files; other splits use the v4 data tree
    (``BFCL_v4_<split>.json`` plus ``possible_answer/``).  Returns rows with
    ``id``, ``query``, ``functions`` and ``gold`` (BFCL possible-answer shape).
    """
    import os

    instances_path = os.path.join(bfcl_dir, "BFCL_v3_%s.json" % split)
    if not os.path.exists(instances_path):
        instances_path = os.path.join(bfcl_dir, "BFCL_v4_%s.json" % split)
    answers_path = os.path.join(bfcl_dir, "possible_answer",
                                "BFCL_v4_%s.json" % split)
    if not os.path.exists(answers_path):
        # The v3 tree names the same accepted-answer file BFCL_v3_*.
        answers_path = os.path.join(bfcl_dir, "possible_answer",
                                    "BFCL_v3_%s.json" % split)
    if split == "simple" and os.path.exists(
            os.path.join(bfcl_dir, "gold_simple.json")):
        answers_path = os.path.join(bfcl_dir, "gold_simple.json")
    instances = _read_jsonl(instances_path)
    answers = {str(a["id"]): a.get("ground_truth") or []
               for a in _read_jsonl(answers_path)}
    if limit:
        instances = instances[:limit]
    out = []
    for inst in instances:
        turns = inst.get("question") or [[]]
        msgs = turns[0] if turns and isinstance(turns[0], list) else turns
        user = [m for m in msgs if isinstance(m, dict)
                and m.get("role") == "user"]
        query = str((user[-1] if user else msgs[-1]).get("content") or "")
        out.append({
            "id": str(inst.get("id")),
            "query": query,
            "functions": inst.get("function") or [],
            "gold": answers.get(str(inst.get("id"))) or [],
        })
    return out
