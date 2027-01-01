"""Execute-then-re-loop multi-step solver inside big_loop.

Replaces ungrounded text-only reasoning monologues with grounded execution steps:
1. Graph-JEPA scores ``TurnGraph`` (``State.known``) for readiness and next move.
2. Emits one focused verifiable unit (Python snippet or safe_bash command).
3. Executes in no-network Python sandbox or ``safe_bash`` and commits real output
   (``value``/``evidence``) or ``miss``/``error`` back into ``TurnGraph``.
4. Re-loops (or rewinds on failure) until solved or step budget expires.

Append-only TurnGraph and live-mask invariants proven in ``proofs/RebarWriter.lean``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from organ.graph.bash_projector import project_safe_bash
from organ.graph.jepa_organs import LOOP_MOVES, SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.python_sandbox import run_python_sandbox
from organ.graph.turn_graph import TurnGraph


@dataclass
class ReloopStep:
    round_num: int
    predicted_move: str
    kind: str           # "python" | "bash" | "answer"
    code_or_text: str
    ok: bool
    node_id: str
    output: str


@dataclass
class ReloopResult:
    status: str         # "done" | "missing"
    answer: str
    steps: list[ReloopStep]
    graph: TurnGraph


def run_execute_reloop(
    request: str,
    propose_step: Callable[[TurnGraph, int, str], tuple[str, str]],
    organs: SharedJEPAOrgans | None = None,
    workspace: Path | None = None,
    max_rounds: int = 4,
) -> ReloopResult:
    """Run grounded execute-then-re-loop over a single append-only TurnGraph.

    ``propose_step(graph, round_num, predicted_move)`` returns ``(kind, payload)``
    where ``kind`` is ``"python"``, ``"bash"``, or ``"answer"``.
    """
    graph = TurnGraph()
    req_id = graph.request(request)
    steps: list[ReloopStep] = []

    for r in range(1, max_rounds + 1):
        predicted_move = "code"
        if organs is not None:
            pg = project_turn_graph(graph, device="cpu")
            out = organs.score_loop(pg)
            predicted_move = LOOP_MOVES[int(out["move_logits"].argmax().item())]

        kind, payload = propose_step(graph, r, predicted_move)
        if kind == "answer":
            parents = tuple(
                nid for nid, n in graph.nodes(live_only=True).items()
                if n["kind"] in ("evidence", "value")
            )
            rid = graph.add("reply", {"text": payload}, move="exec_reloop", for_=req_id, parents=parents)
            steps.append(ReloopStep(r, predicted_move, "answer", payload, True, rid, payload))
            return ReloopResult(status="done", answer=payload, steps=steps, graph=graph)

        if kind == "python":
            nid, res = run_python_sandbox(payload, graph, for_=req_id, as_value=True)
            ok = res["status"] == "done"
            out_txt = res.get("stdout", "").strip() if ok else str(res.get("error", ""))
            steps.append(ReloopStep(r, predicted_move, "python", payload, ok, nid, out_txt))
            continue

        if kind == "bash":
            ws = workspace or Path(".")
            nids = project_safe_bash(payload, graph, workspace=ws, for_=req_id)
            ok = len(nids) > 0
            last_id = nids[-1] if isinstance(nids, list) and nids and isinstance(nids[-1], str) else req_id
            steps.append(ReloopStep(r, predicted_move, "bash", payload, ok, last_id, payload))
            continue

    return ReloopResult(status="missing", answer="", steps=steps, graph=graph)
