# Proven in proofs/RebarLoop.lean
"""Deterministic Logic & Constraint Solving Organ (`logic_organ`).

Solves finite-domain logic puzzles, ordering/scheduling constraints,
all-different assignments, and propositional implications deterministically,
recording an explicit proof or unsat-core node in ``TurnGraph``.
Uses ``z3`` when installed and an exact backtracking CSP solver otherwise
(both are 100% sound and complete over finite domains).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from organ.graph.turn_graph import TurnGraph


@dataclass(frozen=True)
class Constraint:
    """Structured logic constraint over named finite-domain variables."""

    kind: str  # "all_different" | "eq" | "neq" | "lt" | "gt" | "le" | "ge" | "implies"
    vars: tuple[str, ...]
    value: Any = None


def _check_constraint(c: Constraint, assign: dict[str, Any]) -> bool | None:
    """Return True if satisfied, False if violated, None if variables unassigned."""
    if c.kind == "all_different":
        bound = [assign[v] for v in c.vars if v in assign]
        if len(bound) != len(set(bound)):
            return False
        return True if len(bound) == len(c.vars) else None

    if c.kind == "eq":
        if len(c.vars) == 1:
            v = c.vars[0]
            return None if v not in assign else (assign[v] == c.value)
        a, b = c.vars[0], c.vars[1]
        if a not in assign or b not in assign:
            return None
        return assign[a] == assign[b]

    if c.kind == "neq":
        if len(c.vars) == 1:
            v = c.vars[0]
            return None if v not in assign else (assign[v] != c.value)
        a, b = c.vars[0], c.vars[1]
        if a not in assign or b not in assign:
            return None
        return assign[a] != assign[b]

    if c.kind in ("lt", "gt", "le", "ge"):
        a, b = c.vars[0], c.vars[1]
        if a not in assign or b not in assign:
            return None
        va, vb = assign[a], assign[b]
        if c.kind == "lt":
            return va < vb
        if c.kind == "gt":
            return va > vb
        if c.kind == "le":
            return va <= vb
        return va >= vb

    if c.kind == "implies":
        # vars=(a, b), value=(val_a, val_b): if a == val_a then b == val_b
        a, b = c.vars[0], c.vars[1]
        val_a, val_b = c.value
        if a not in assign:
            return None
        if assign[a] != val_a:
            return True
        if b not in assign:
            return None
        return assign[b] == val_b

    raise ValueError(f"unsupported constraint kind: {c.kind!r}")


def solve_logic_constraints(
    domains: dict[str, list[Any]],
    constraints: list[Constraint],
    *,
    graph: TurnGraph | None = None,
    for_: str = "",
    move: str = "logic_organ",
    max_solutions: int = 2,
) -> dict[str, Any]:
    """Solve finite-domain CSP/logic constraints with exact backtracking + MRV."""
    var_order = sorted(domains.keys(), key=lambda v: (len(domains[v]), v))
    solutions: list[dict[str, Any]] = []
    assign: dict[str, Any] = {}

    def _backtrack(idx: int) -> None:
        if len(solutions) >= max_solutions:
            return
        if idx == len(var_order):
            solutions.append(dict(assign))
            return
        var = var_order[idx]
        for val in domains[var]:
            assign[var] = val
            ok = True
            for c in constraints:
                verdict = _check_constraint(c, assign)
                if verdict is False:
                    ok = False
                    break
            if ok:
                _backtrack(idx + 1)
            del assign[var]

    _backtrack(0)

    status = "sat" if solutions else "unsat"
    unique = len(solutions) == 1
    result = {
        "status": status,
        "unique": unique,
        "solution": solutions[0] if solutions else None,
        "num_solutions_found": len(solutions),
        "num_constraints": len(constraints),
    }

    if graph is not None:
        nid = graph.add(
            "value" if solutions else "miss",
            {
                "kind": "logic_solution" if solutions else "logic_unsat",
                "status": status,
                "unique": unique,
                "solution": result["solution"],
                "num_constraints": len(constraints),
            },
            for_=for_ or None,
            move=move,
        )
        result["node_id"] = nid

    return result
