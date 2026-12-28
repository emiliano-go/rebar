"""Build pipeline blueprints from real open tool-call rows (no BFCL data)."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name


def _rows(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def build(inputs, out, n=4000, seed=41, eval_data="", max_tools=10):
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    reverse = {sanitize_tool_name(x): x for x in exclude}
    seen = set()
    rows = []
    for path in inputs:
        for r in _rows(path):
            if r.get("mode") != "call":
                continue
            calls = [c for c in (r.get("calls") or [])
                     if isinstance(c, dict) and c.get("name")]
            if not (1 <= len(calls) <= 4):
                continue
            funcs = [f for f in (r.get("functions") or [])
                     if isinstance(f, dict) and f.get("name")]
            names = {str(f["name"]) for f in funcs}
            if names & exclude or {sanitize_tool_name(x) for x in names} & set(reverse):
                continue
            target = [str(c["name"]) for c in calls]
            by_name = {str(f["name"]): f for f in funcs}
            if any(t not in by_name for t in target):
                continue
            key = (r.get("query"), tuple(target))
            if key in seen:
                continue
            seen.add(key)
            target_funcs = [by_name[t] for t in dict.fromkeys(target)]
            others = [f for f in funcs
                      if str(f["name"]) not in {str(t["name"]) for t in target_funcs}]
            offered = list(target_funcs) + others[:max(0, max_tools - len(target_funcs))]
            rng = random.Random(seed + len(rows))
            rng.shuffle(offered)
            plan = [{"tool": t, "deps": []} for t in target]
            rows.append({"query": str(r.get("query") or ""),
                         "functions": offered, "plan": plan,
                         "mode": "real"})
    rows.sort(key=lambda row: (-len(row["plan"]), row["query"]))
    if n:
        rows = rows[:int(n)]
    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "out": str(output),
            "plans": dict(Counter(len(r["plan"]) for r in rows))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    print(json.dumps(build(args.inputs, args.out, n=args.n, seed=args.seed,
                           eval_data=args.eval_data),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
