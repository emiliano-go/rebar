# Proven in proofs/RebarWriter.lean
"""Unified language-agnostic coding move for Rebar's big_loop.

Wires together:
1. ``CodeHead`` (with trained weights from ``models/support_heads/support_heads.pt``)
2. ``CodeEngram`` 2-hop call-graph / spec injection
3. ``select_minimal_diff_candidate`` from ``organ.graph.coding_loop``
4. ``apply_surgical_function_patch`` + ``run_regression_gate`` with automatic rollback
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from organ.graph.big_loop import Move, Obs, State
from organ.graph.code_engram import CodeEngram
from organ.graph.code_head import CodeHead
from organ.graph.coding_loop import CandidateScore, select_minimal_diff_candidate
from organ.graph.jepa_organs import SharedJEPAOrgans
from organ.graph.regression_gate import run_regression_gate
from organ.graph.surgical_patch import PatchReceipt, apply_surgical_function_patch
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore

DEFAULT_SUPPORT_HEADS_PATH = pathlib.Path("models/support_heads/support_heads.pt")


@dataclass
class CodingMoveContext:
    """Shared context for ``run_coding_turn`` and ``build_coding_move``."""

    engram: CodeEngram
    profile: UserProfileStore | None = None
    code_head: CodeHead | None = None
    organs: SharedJEPAOrgans | None = None
    checkpoint_path: pathlib.Path = DEFAULT_SUPPORT_HEADS_PATH
    loaded_weights: bool = False

    def __post_init__(self) -> None:
        if self.code_head is None:
            self.code_head = CodeHead()
        if self.organs is None:
            self.organs = SharedJEPAOrgans()

        ckpt_path = pathlib.Path(self.checkpoint_path)
        if not self.loaded_weights and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                if "code_head" in ckpt:
                    self.code_head.load_state_dict(ckpt["code_head"])
                    self.code_head.eval()
                if "encoder" in ckpt:
                    self.organs.encoder.load_state_dict(ckpt["encoder"])
                    self.organs.eval()
                self.loaded_weights = True


def run_coding_turn(
    request: str,
    graph: TurnGraph,
    ctx: CodingMoveContext,
    *,
    file_path: pathlib.Path | None = None,
    symbol_name: str = "",
    candidates: Sequence[str] = (),
    test_fn: Callable[[str], bool] | None = None,
    compiler_fn: Callable[[str], str] | None = None,
    baseline_passing: Sequence[str] = (),
    run_tests_fn: Callable[[], dict[str, bool]] | None = None,
    for_: str = "",
    move: str = "coding_move",
) -> dict[str, Any]:
    """Execute one unified coding turn over ``TurnGraph``."""
    req_id = for_
    if not req_id:
        req_nodes = [
            nid
            for nid, node in graph.nodes().items()
            if node.get("kind") == "request"
        ]
        if req_nodes:
            req_id = req_nodes[-1]
        else:
            req_id = graph.add("request", {"text": request}, move=move)

    if ctx.profile is not None:
        ctx.profile.inject_into_turn_graph(graph, req_id=req_id)

    assert ctx.code_head is not None
    assert ctx.organs is not None

    # Step 1: Pick the next coding action with CodeHead.
    plan = ctx.code_head.predict_code_step(
        ctx.organs,
        graph,
        for_=req_id,
        move=f"{move}:code_head",
    )
    action = str(plan["action"])

    # Step 2: Inject 2-hop call neighborhood (when symbol is known) or spec engrams.
    if symbol_name:
        engram_result = ctx.engram.inject_call_neighborhood(
            symbol_name,
            graph,
            for_=req_id,
            move=f"{move}:engram",
        )
    else:
        engram_result = ctx.engram.inject_for_spec(
            request,
            graph,
            req_id=req_id,
            move=f"{move}:engram",
        )

    # Step 3: Select the minimal-diff passing candidate if candidates + test_fn are supplied.
    winner: CandidateScore | None = None
    selection_node_id = ""
    if candidates and test_fn is not None:
        original_text = ""
        if file_path is not None:
            p = pathlib.Path(file_path)
            if p.exists():
                original_text = p.read_text(encoding="utf-8")
        winner, selection_node_id = select_minimal_diff_candidate(
            original_text,
            candidates,
            test_fn=test_fn,
            compiler_fn=compiler_fn,
            graph=graph,
            for_=req_id,
            move=f"{move}:select",
        )

    # Step 4: Surgically patch file_path and guard with regression gate (auto-rollback on regression).
    patch_applied = False
    patch_receipt: PatchReceipt | None = None
    patch_reason = ""
    regression_passed: bool | None = None
    regression_node_id = ""
    regressed_tests: list[str] = []

    if file_path is not None and winner is not None and symbol_name:
        patch_applied, patch_receipt, patch_reason = apply_surgical_function_patch(
            pathlib.Path(file_path),
            symbol_name,
            winner.code,
            graph,
            for_=req_id,
            move=f"{move}:patch",
        )
        if patch_applied and patch_receipt is not None and run_tests_fn is not None:
            regression_passed, regression_node_id, regressed_tests = run_regression_gate(
                patch_receipt,
                baseline_passing,
                run_tests_fn,
                graph,
                for_=req_id,
                move=f"{move}:regression_gate",
            )

    return {
        "request_id": req_id,
        "action": action,
        "plan": plan,
        "engram": engram_result,
        "winner": winner,
        "selection_node_id": selection_node_id,
        "patch_applied": patch_applied,
        "patch_receipt": patch_receipt,
        "patch_reason": patch_reason,
        "regression_passed": regression_passed,
        "regression_node_id": regression_node_id,
        "regressed_tests": regressed_tests,
        "rolled_back": regression_passed is False,
        "loaded_weights": ctx.loaded_weights,
    }


def build_coding_move(ctx: CodingMoveContext) -> Move:
    """Wrap ``run_coding_turn`` as a ``big_loop.Move``."""

    def run(part: str, state: State) -> Obs:
        result = run_coding_turn(part, state.graph, ctx)
        status = "done" if not result["rolled_back"] else "missing"
        return Obs(status, "", data=result)

    return Move("coding_move", run)


_DEFAULT_CTX: CodingMoveContext | None = None


def _get_default_ctx() -> CodingMoveContext:
    global _DEFAULT_CTX
    if _DEFAULT_CTX is None:
        _DEFAULT_CTX = CodingMoveContext(engram=CodeEngram())
    return _DEFAULT_CTX


def _has_python_ast_def(text: str) -> bool:
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in tree.body)


def moves(turn: Any) -> dict[str, Move]:
    """Register ``coding_move`` for ``big_loop``: enriches ``TurnGraph`` on code prompts."""

    def run(part: str, state: State) -> Obs | None:
        if not part or not _has_python_ast_def(part):
            return None
        run_coding_turn(part, state.graph, _get_default_ctx())
        return None

    return {"coding_move": Move("coding_move", run)}
