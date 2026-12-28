"""Open synthetic multi-tool pipeline data + deterministic reward.

No BFCL episodes or gold calls are read.  Tools come from the audited open
controller dataset; blueprints are generated from schema descriptions and
random dependency patterns.  The reward is the synthetic environment's
self-verifiable check used by pipeline RL.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.mt_pipeline_env import execution_components


def _tool_library(paths, exclude, reverse):
    library = {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                for fn in row.get("functions") or []:
                    if not isinstance(fn, dict) or not fn.get("name"):
                        continue
                    name = str(fn["name"])
                    if name in exclude or sanitize_tool_name(name) in reverse:
                        continue
                    if name not in library:
                        library[name] = fn
    return list(library.values())


def _short_desc(fn, limit=150):
    text = str(fn.get("description") or fn.get("name") or "")
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0]
    return text


def _task(rng, target, offered):
    pieces = []
    mode = ("single" if len(target) == 1 else
            rng.choice(("parallel", "sequential", "mixed")))
    if mode == "single":
        mode = "single"
        pieces.append("Please " + _short_desc(target[0]) + ".")
        deps = [[]]
    elif mode == "parallel":
        pieces.append("Please do these together: " +
                      "; ".join(_short_desc(fn) for fn in target) + ".")
        deps = [[] for _ in target]
    else:
        for i, fn in enumerate(target):
            if i == 0:
                pieces.append("First, " + _short_desc(fn) + ".")
            elif mode == "sequential" or rng.random() < 0.5:
                pieces.append("Then use the previous result to " +
                              _short_desc(fn) + ".")
            else:
                pieces.append("Also, " + _short_desc(fn) + ".")
        deps = [[] for _ in target]
        for i in range(1, len(target)):
            if mode == "sequential" or rng.random() < 0.55:
                deps[i].append(i - 1)
            if i >= 2 and rng.random() < 0.25:
                deps[i].append(rng.randrange(i))
    query = " ".join(pieces)
    plan = [{"tool": fn["name"], "deps": deps[i]}
            for i, fn in enumerate(target)]
    return {"query": query, "functions": offered, "plan": plan,
            "mode": mode}


def generate(paths, out, n=4000, seed=97, eval_data="", max_tools=10):
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    reverse = {sanitize_tool_name(n): n for n in exclude}
    library = _tool_library(paths, exclude, reverse)
    if len(library) < 2:
        raise RuntimeError("tool library too small")
    rng = random.Random(seed)
    rows = []
    for _ in range(int(n)):
        k = rng.choices([1, 2, 3, 4], weights=[4, 3, 2, 1])[0]
        k = min(k, len(library), 4)
        target = rng.sample(library, k)
        others = [fn for fn in library if fn["name"] not in
                  {t["name"] for t in target}]
        offered = list(target) + rng.sample(
            others, min(max_tools - len(target), len(others)))
        rng.shuffle(offered)
        # Keep target order in plan independent of offered shuffle.
        row = _task(rng, target, offered)
        rows.append(row)
    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "tools": len(library),
            "plans": dict(Counter(len(r["plan"]) for r in rows)),
            "modes": dict(Counter(r["mode"] for r in rows)), "out": str(output)}


def plan_edges(plan):
    """Normalized dependency edge set (call index, dependency index)."""
    edges = set()
    for i, call in enumerate(plan):
        for dep in call.get("deps") or ():
            try:
                dep = int(dep)
            except Exception:
                continue
            if 0 <= dep < i:
                edges.add((i, dep))
    return edges


def evaluate(task, calls, deps):
    """Deterministic synthetic reward for a predicted call graph.

    ``calls`` is a list of tool names; ``deps[c]`` is a list of earlier
    indices.  The target blueprint is available because this is an open
    synthetic environment, not BFCL.
    """
    offered = {str(fn["name"]) for fn in task.get("functions") or []}
    target = [str(c["tool"]) for c in task.get("plan") or []]
    target_edges = plan_edges(task.get("plan") or [])
    calls = [str(c) for c in calls]
    deps = [[int(d) for d in (ds or []) if 0 <= int(d) < i]
            for i, ds in enumerate(deps or [])]
    valid = (1 <= len(calls) <= 4
             and all(c in offered for c in calls)
             and all(0 <= d < i for i, ds in enumerate(deps) for d in ds))
    got_edges = {(i, d) for i, ds in enumerate(deps) for d in ds}
    def f1(a, b):
        inter = len(a & b)
        if not a and not b:
            return 1.0
        return 2.0 * inter / max(1, len(a) + len(b))
    tool_f1 = f1(set(calls), set(target))
    dep_f1 = f1(got_edges, target_edges)
    length_penalty = 0.05 * abs(len(calls) - len(target))
    exact = bool(valid and calls == target and got_edges == target_edges)
    comp = execution_components(task, calls, deps)
    reward = (0.3 * float(valid) + 0.6 * dep_f1 + 0.8 * tool_f1
              - length_penalty + (0.6 if exact else 0.0)
              + 0.2 * comp["multi_call_completion"]
              - 0.05 * comp["hallucinated_tool"])
    return {"reward": float(reward), "valid": bool(valid),
            "tool_f1": float(tool_f1), "dep_f1": float(dep_f1),
            "exact": exact, "multi_call_completion":
            float(comp["multi_call_completion"]),
            "hallucinated_tool": int(comp["hallucinated_tool"]),
            "execution_success": bool(comp["execution_success"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=97)
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    print(json.dumps(generate(args.inputs, args.out, n=args.n,
                              seed=args.seed, eval_data=args.eval_data),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
