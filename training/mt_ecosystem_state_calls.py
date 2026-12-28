"""Synthetic executable multi-turn ecosystem rows with state observations."""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from training.mt_ecosystem_data import ECOSYSTEMS, VALUES, _tool_doc
from training.mt_ecosystem_calls import _coerce, _render_call


def _simulate(eco_name, op_name, args):
    a = args or {}
    if eco_name == "filesystem":
        if op_name == "ls":
            return "['notes.txt', 'report.txt', 'test_document.txt']"
        if op_name == "find":
            return "[".join(["'" + str(a.get("name", "test")) + "'"]) + "]"
        if op_name == "cat":
            return "file content: sample text"
        if op_name == "grep":
            return f"matched line containing {a.get('pattern', 'test')}"
        if op_name == "wc":
            return "42"
        if op_name == "pwd":
            return "/home/user"
        if op_name == "cd":
            return f"current directory: {a.get('folder', '.')}"
        return "operation completed"
    if eco_name == "trading":
        if op_name == "get_symbol_by_name":
            return "SYM"
        if op_name == "get_stock_info":
            return "price 123.45"
        if op_name == "get_watchlist":
            return "['AAPL', 'GOOG']"
        if op_name == "place_order":
            return "order_id ORD001"
        if op_name == "get_order_details":
            return "order ORD001 status filled"
        return "operation completed"
    if eco_name == "messaging":
        if op_name == "message_login":
            return "logged in"
        if op_name == "send_message":
            return "message_id MSG001"
        if op_name == "get_message":
            return "message body: hello"
        return "operation completed"
    if eco_name == "travel":
        if op_name == "search_direct_flight":
            return "flight FL123 price 450"
        if op_name == "book_flight":
            return "booking confirmed"
        if op_name == "get_flight_cost":
            return "cost 450"
        return "operation completed"
    return "operation completed"


def _state_summary(entities):
    if not entities:
        return ""
    return "State: entities: " + "; ".join(
        f"{k}={v} (t{t} {tool})" for k, v, t, tool in entities[-12:])


def _row_from_turn(rng, eco, alias_map, funcs, turn, op_name, prev_text, entities):
    alias = alias_map[op_name]
    op = eco["tools"][op_name]
    # The target must always be in the offered schema set, even after the
    # candidate list is truncated to 16 tools.
    if not any(f.get("name") == alias for f in funcs):
        funcs = list(funcs)
        target = _tool_doc(op, alias, eco["desc"])
        if len(funcs) >= 16:
            funcs = funcs[:-1] + [target]
        else:
            funcs = funcs + [target]
    q, call = _render_call(rng, eco, op_name, alias)
    out = _simulate(eco["name"], op_name, call["args"])
    state_summary = _state_summary(entities)
    query = q
    if prev_text:
        query = "Previous tool result: " + prev_text + "\n" + query
    if state_summary:
        query = state_summary + "\nUser: " + query
    # add entities from args/results
    for k, v in (call["args"] or {}).items():
        if isinstance(v, (str, int, float)) and str(v):
            entities.append((k, str(v), turn, alias))
    if "MSG" in out:
        entities.append(("message_id", "MSG001", turn, alias))
    if "ORD" in out:
        entities.append(("order_id", "ORD001", turn, alias))
    if "FL" in out:
        entities.append(("flight_number", "FL123", turn, alias))
    return {
        "query": query, "functions": funcs, "calls": [call],
        "mode": "call", "mode_target": 0, "dependencies": [[]],
        "arg_sources": [{}], "mutating": [True],
        "state": {"turn": turn, "entities": [], "pending": [],
                  "last_method": alias, "last_args": call["args"],
                  "tool_errors": [], "user_facts": {}, "_seq": turn},
        "state_summary": state_summary, "user_act": "request",
        "state_contract_version": 1, "source": "synthetic-eco-state",
    }, out


def _trajectory(rng, eco, exclude):
    ops = [o for o in eco["tools"] if all(a not in exclude
                                          for a in eco["tools"][o]["aliases"])]
    if not ops:
        return []
    aliases = {}
    used = set()
    for o in ops:
        for a in rng.sample(eco["tools"][o]["aliases"],
                            len(eco["tools"][o]["aliases"])):
            if a not in used:
                aliases[o] = a; used.add(a); break
    funcs = [_tool_doc(eco["tools"][o], aliases[o], eco["desc"]) for o in ops]
    rng.shuffle(funcs)
    funcs = funcs[:16]
    rows = []
    entities = []
    prev = ""
    turns = rng.randint(2, 4)
    for ti in range(1, turns + 1):
        o = rng.choice([x for x in ops if x in aliases])
        row, out = _row_from_turn(rng, eco, aliases, funcs, ti, o, prev,
                                  entities)
        if any(c["name"] in exclude for c in row["calls"]):
            continue
        rows.append(row)
        prev = out
    return rows


def build(out, n=6000, seed=81, eval_data=""):
    from training.eval_guard import bfcl_eval_function_names
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    rng = random.Random(seed)
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 3:
        attempts += 1
        eco = rng.choices(ECOSYSTEMS, weights=[0.42, 0.18, 0.18, 0.22])[0]
        rows.extend(_trajectory(rng, eco, exclude))
    rows = rows[:n]
    p = Path(out); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "out": str(p),
            "with_state": sum(bool(r["state_summary"]) for r in rows),
            "with_prev": sum("Previous tool result" in r["query"] for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=81)
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.n, args.seed, args.eval_data),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
