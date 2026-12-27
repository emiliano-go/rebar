"""Deterministic synthetic execution environment for pipeline RL.

The environment scores an emitted call graph against the generated open
blueprint: schema validity, exact tool sequence, dependency DAG, and
multi-call completion.  No BFCL episodes or gold data are involved.
"""
from __future__ import annotations


def _plan_edges(plan):
    edges = set()
    for i, call in enumerate(plan or []):
        for dep in call.get("deps") or ():
            try:
                dep = int(dep)
            except Exception:
                continue
            if 0 <= dep < i:
                edges.add((i, dep))
    return edges


def execution_components(task, calls, deps):
    offered = {str(fn.get("name")) for fn in task.get("functions") or []}
    target = [str(c.get("tool")) for c in task.get("plan") or []]
    target_edges = _plan_edges(task.get("plan") or [])
    calls = [str(c) for c in calls]
    deps = [[int(d) for d in (ds or []) if 0 <= int(d) < i]
            for i, ds in enumerate(deps or [])]
    valid = (1 <= len(calls) <= 4
             and all(c in offered for c in calls)
             and all(0 <= d < i for i, ds in enumerate(deps) for d in ds))
    got_edges = {(i, d) for i, ds in enumerate(deps) for d in ds}
    tool_exact = bool(valid and calls == target)
    dep_exact = bool(got_edges == target_edges)
    multi = 0.0
    if len(target) > 1:
        matched = 0
        for i, name in enumerate(calls[:len(target)]):
            if name == target[i] and all(
                    (i, d) in got_edges for d in
                    [x for x in
                     (task.get("plan") or [])[i].get("deps") or []
                     if isinstance(x, int) and 0 <= x < i]):
                matched += 1
        multi = matched / len(target)
    hallucinated = sum(1 for c in calls if c not in offered)
    return {"valid": bool(valid), "tool_exact": tool_exact,
            "dep_exact": dep_exact, "multi_call_completion": float(multi),
            "hallucinated_tool": int(hallucinated),
            "execution_success": bool(valid and tool_exact and dep_exact)}


def simulate(task, calls, deps):
    """One deterministic episode outcome (no external API side effects)."""
    return execution_components(task, calls, deps)
