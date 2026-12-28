"""Build a balanced open-only controller training set.

Adds synthetic need_slot/need_method rows from open tool schemas, includes
long-conversation episodes, and oversamples no-call rows.  BFCL eval names
are excluded through eval_guard; no BFCL episode/gold call is read.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

from organ.dialogue_state import DialogueState
from organ.mt_plan import compose_query
from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.mt_synthesis import LongConversationMT, verify_controller_row


def _load(paths):
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def _function_library(rows, exclude, reverse):
    library = {}
    for row in rows:
        for fn in row.get("functions") or []:
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            name = str(fn["name"])
            if name in exclude or sanitize_tool_name(name) in reverse:
                continue
            library.setdefault(name, fn)
    return [library[k] for k in sorted(library)]


def _base_row(query, functions, state, mode, user_act, flags):
    query = compose_query(
        query, pending=[p.text for p in state.pending],
        state_lines=state.summary().splitlines())
    row = {
        "query": query,
        "functions": [copy.deepcopy(f) for f in functions],
        "calls": [],
        "state": state.to_dict(),
        "state_summary": state.summary(),
        "mode": mode,
        "mode_target": (3 if mode == "need_method"
                        else 1 if mode == "need_slot" else 2),
        "user_act": user_act,
        "observation": None,
        "success": True,
        "source": "synthetic-open",
        "dependencies": [],
        "arg_sources": [],
        "mutating": [],
        "metadata": {"flags": sorted(flags)},
    }
    ok, why = verify_controller_row(row, functions)
    if not ok:
        raise ValueError("synthetic row failed verification: %s" % why)
    return row


def _need_slot_rows(functions, target, seed=19):
    rng = random.Random(seed)
    usable = []
    for fn in functions:
        params = (fn.get("parameters") or {}).get("properties") or {}
        required = list((fn.get("parameters") or {}).get("required") or ())
        if required:
            usable.append((fn, required, params))
    if not usable:
        return []
    rows = []
    while len(rows) < target:
        fn, required, params = usable[len(rows) % len(usable)]
        others = [f for f in functions if f["name"] != fn["name"]]
        offered = [fn] + rng.sample(others, min(7, len(others)))
        missing = rng.choice(required)
        partial = {}
        for param in required:
            if param == missing:
                continue
            spec = params.get(param) or {}
            kind = spec.get("type") or "string"
            partial[param] = (0 if kind in ("integer", "int") else
                              0.0 if kind in ("number", "float", "double")
                              else [] if kind in ("array", "list") else
                              {} if kind in ("object", "dict") else
                              ("true" if kind == "boolean" else "sample"))
        query = "Please handle %s." % fn["name"]
        state = DialogueState()
        state.observe_user(query)
        state.set_goal(query, method=fn["name"], required=required,
                       slots=partial)
        state.add_pending(query, missing=(missing,), method=fn["name"])
        rows.append(_base_row(
            query, offered, state, "need_slot", "need_info",
            ("missing_slot",)))
    return rows


def _need_method_rows(functions, target, seed=23):
    rng = random.Random(seed)
    if len(functions) < 2:
        return []
    rows = []
    while len(rows) < target:
        fn = functions[len(rows) % len(functions)]
        pool = [f for f in functions if f["name"] != fn["name"]]
        offered = rng.sample(pool, min(max(3, min(12, len(pool))), len(pool)))
        query = "Please use %s." % fn["name"]
        state = DialogueState()
        state.observe_user(query)
        state.set_goal(query, method=fn["name"])
        state.observe_availability([fn["name"]], offered=False)
        state.add_pending(query, method=fn["name"])
        rows.append(_base_row(
            query, offered, state, "need_method", "request",
            ("missing_method",)))
    return rows


def _longconv_rows(functions, count, seed=31):
    rng = random.Random(seed)
    rows = []
    for i in range(int(count)):
        kit = rng.sample(functions, min(6, len(functions)))
        gen = LongConversationMT(kit, seed=seed + i, max_turns=20)
        rows.extend(gen.episode(length=20))
    return rows


def build(inputs, out, need_slot=0, need_method=0, longconv=0,
          no_call_copies=2, eval_data=""):
    rows = _load(inputs)
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    reverse = {sanitize_tool_name(n): n for n in exclude}
    rows = [r for r in rows
            if not ({str(f.get("name")) for f in r.get("functions") or []
                     if isinstance(f, dict)}
                    & exclude
                    or {sanitize_tool_name(str(f.get("name")))
                        for f in r.get("functions") or []
                        if isinstance(f, dict)} & set(reverse))]
    for row in rows:
        if "State:" in str(row.get("query") or ""):
            continue
        try:
            state = DialogueState.from_dict(row.get("state") or {})
        except Exception:
            continue
        lines = state.summary().splitlines()
        if lines:
            extra = ["State: " + line for line in lines]
            pending = [p.text for p in state.pending if p.status == "open"]
            if pending and "Pending request:" not in row["query"]:
                extra.insert(0, "Pending request: " + str(pending[0])[:200])
            row["query"] = str(row.get("query") or "") + "\n" + "\n".join(extra)
    library = _function_library(rows, exclude, reverse)
    no_call = [r for r in rows if r.get("mode") == "no_call"]
    keep = [r for r in rows if r.get("mode") != "no_call"]
    balanced = list(keep)
    if no_call_copies > 0:
        for _ in range(int(no_call_copies)):
            balanced.extend(copy.deepcopy(no_call))
    balanced.extend(_need_slot_rows(library, int(need_slot)))
    balanced.extend(_need_method_rows(library, int(need_method)))
    balanced.extend(_longconv_rows(library, int(longconv)))
    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        for row in balanced:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "rows": len(balanced),
        "modes": dict(Counter(str(r.get("mode")) for r in balanced)),
        "sources": dict(Counter(str(r.get("source")) for r in balanced)),
        "function_library": len(library),
        "out": str(output),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--need-slot", type=int, default=1500)
    ap.add_argument("--need-method", type=int, default=1500)
    ap.add_argument("--longconv", type=int, default=50,
                    help="number of 20-turn long-conversation episodes")
    ap.add_argument("--no-call-copies", type=int, default=2)
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    report = build(args.inputs, args.out, need_slot=args.need_slot,
                   need_method=args.need_method,
                   longconv=args.longconv,
                   no_call_copies=args.no_call_copies,
                   eval_data=args.eval_data)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
