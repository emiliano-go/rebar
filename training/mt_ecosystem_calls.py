"""Generate synthetic generic tool-call episodes with exact arguments."""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from training.mt_ecosystem_data import ECOSYSTEMS, VALUES, _tool_doc


def _coerce(value, typ):
    if typ == "integer":
        try:
            return int(value)
        except Exception:
            return value
    if typ == "number":
        try:
            return float(value)
        except Exception:
            return value
    if typ == "boolean":
        if isinstance(value, bool):
            return value
        return str(value).lower() in ("true", "1", "yes", "include", "hidden")
    if typ == "array":
        return value if isinstance(value, list) else [value]
    return str(value)


def _render_call(rng, eco, op_name, alias):
    op = eco["tools"][op_name]
    props = (op.get("parameters") or {}).get("properties") or {}
    template = rng.choice(op["templates"])
    args = {}

    def repl(m):
        key = m.group(1)
        val = rng.choice(VALUES.get(key) or [key])
        if key in props:
            args[key] = _coerce(val, (props[key] or {}).get("type"))
        return str(val)

    query = re.sub(r"\{([a-zA-Z0-9_]+)\}", repl, template)
    # hidden-file flag is implied by the natural-language template
    if op_name == "ls" and "hidden" in query.lower():
        args["a"] = True
    return query, {"name": alias, "args": args}


def _make_row(rng, eco, k, eval_exclude=None):
    ops = list(eco["tools"])
    chosen = [rng.choice(ops) for _ in range(k)]
    target_alias = {}
    used = set()
    for op_name in chosen:
        op = eco["tools"][op_name]
        alias = next(a for a in rng.sample(op["aliases"], len(op["aliases"]))
                     if a not in used)
        used.add(alias)
        target_alias[op_name] = alias
    # functions: all target-ecosystem tools plus a couple of distractors
    funcs = []
    for op_name, op in eco["tools"].items():
        alias = target_alias.get(op_name)
        if alias is None:
            for cand in rng.sample(op["aliases"], len(op["aliases"])):
                if cand not in used:
                    alias = cand; used.add(alias); break
        funcs.append(_tool_doc(op, alias, eco["desc"]))
    for oe in rng.sample([e for e in ECOSYSTEMS if e["name"] != eco["name"]],
                         min(2, len(ECOSYSTEMS) - 1)):
        for op_name, op in rng.sample(list(oe["tools"].items()),
                                      min(2, len(oe["tools"]))):
            for cand in op["aliases"]:
                if cand not in used:
                    used.add(cand)
                    funcs.append(_tool_doc(op, cand, oe["desc"]))
                    break
    target_names = set(target_alias.values())
    target_docs = [f for f in funcs if f.get("name") in target_names]
    other_docs = [f for f in funcs if f.get("name") not in target_names]
    funcs = (target_docs + other_docs)[:16]
    rng.shuffle(funcs)
    parts = []
    calls = []
    for op_name in chosen:
        q, call = _render_call(rng, eco, op_name, target_alias[op_name])
        parts.append(q)
        calls.append(call)
    if k == 1:
        query = parts[0]; deps = [[]]
    elif rng.random() < 0.5:
        query = "First, " + parts[0] + " Then, using that result, " + " Then ".join(parts[1:])
        deps = [[i - 1] if i else [] for i in range(k)]
    else:
        query = "Please do the following: " + " Also, ".join(parts)
        deps = [[] for _ in range(k)]
    return {
        "query": query, "functions": funcs, "calls": calls,
        "mode": "call", "mode_target": 0, "dependencies": deps,
        "arg_sources": [{} for _ in calls],
        "mutating": [True for _ in calls],
        "state": {"turn": 0, "entities": [], "pending": [],
                  "last_method": "", "last_args": {}, "tool_errors": [],
                  "user_facts": {}, "_seq": 0},
        "state_summary": "", "user_act": "request",
        "state_contract_version": 1, "source": "synthetic-eco",
    }


def build(out, n=8000, seed=71, eval_data=""):
    from training.eval_guard import bfcl_eval_function_names
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    # Evaluate generic alias names against the eval guard.  Keep rows whose
    # target tools are not exact BFCL eval function names.
    rng = random.Random(seed)
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 5:
        attempts += 1
        eco = rng.choices(ECOSYSTEMS, weights=[0.42, 0.18, 0.18, 0.22])[0]
        k = rng.choices([1, 2, 3, 4], weights=[3, 3, 2, 2])[0]
        row = _make_row(rng, eco, min(k, len(eco["tools"])), exclude)
        if any(c["name"] in exclude for c in row["calls"]):
            continue
        rows.append(row)
    out_path = Path(out); out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "out": str(out_path),
            "plans": dict(Counter(len(r["calls"]) for r in rows))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=71)
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.n, args.seed, args.eval_data),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
