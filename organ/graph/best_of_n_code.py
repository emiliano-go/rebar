# Proven in proofs/RebarWriter.lean
"""Best-of-N Code Evaluator: runs N candidates in Python sandbox and commits the shortest clean winner."""
from __future__ import annotations

from typing import Any, Callable

from organ.graph.code_lint_gate import lint_code
from organ.graph.python_sandbox import run_python_sandbox
from organ.graph.turn_graph import TurnGraph


def select_best_of_n(
    candidates: list[str],
    graph: TurnGraph,
    *,
    n: int | None = None,
    language: str = "python",
    evaluator: Callable[[str, TurnGraph, float, str, str], tuple[str, dict[str, Any]]] | None = None,
    timeout: float = 2.0,
    for_: str = "",
    move: str = "best_of_n_code",
    as_value: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Evaluate up to `n` candidates in any language, pick shortest clean passing code, and commit."""
    pool = candidates if n is None else candidates[:n]
    passing: list[tuple[int, str, str, dict[str, Any]]] = []

    for idx, code in enumerate(pool):
        cand_move = f"{move}:cand_{idx}"
        if evaluator is not None:
            nid, data = evaluator(code, graph, timeout, for_, cand_move)
        elif language.lower() == "python":
            nid, data = run_python_sandbox(
                code,
                graph,
                timeout=timeout,
                for_=for_,
                move=cand_move,
                as_value=False,
            )
        else:
            ok, nids, diags = lint_code(code, graph, language=language, for_=for_, move=cand_move)
            nid = nids[-1]
            data = {"status": "done" if ok else "error", "stdout": "", "diagnostics": diags}
        if data.get("status") == "done":
            passing.append((idx, code, nid, data))

    if not passing:
        miss_data: dict[str, Any] = {
            "status": "error",
            "error": "no_passing_candidate",
            "candidates_tried": len(pool),
        }
        miss_id = graph.add("miss", miss_data, move=move, for_=for_)
        return miss_id, miss_data

    # Tie-break on shortest clean code, then earliest candidate index.
    win_idx, win_code, win_sandbox_nid, win_data = min(
        passing,
        key=lambda item: (len(item[1].strip()), item[0]),
    )
    winner_payload: dict[str, Any] = {
        "status": "done",
        "winner_index": win_idx,
        "code": win_code,
        "stdout": win_data.get("stdout", ""),
        "candidates_tried": len(pool),
        "passing_count": len(passing),
    }
    kind = "value" if as_value else "evidence"
    winner_id = graph.add(
        kind,
        winner_payload,
        move=move,
        for_=for_,
        parents=(win_sandbox_nid,),
    )
    return winner_id, winner_payload
