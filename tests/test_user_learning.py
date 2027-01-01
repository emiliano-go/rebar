"""Verify per-user TurnGraph context-injection + CPU-only online head adaptation."""
from __future__ import annotations

import pathlib
import tempfile
import torch

from organ.graph.jepa_organs import LOOP_MOVES, SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import (
    UserProfileStore, online_adapt_move_head, save_user_head_delta,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        store = UserProfileStore(tmp_dir / "user_profile_emiliano.jsonl")
        store.remember("reply_style", "concise bullet points", ["style", "concise", "bullets"])
        store.remember("alias_books", "my books means ledger.sqlite", ["alias", "books", "ledger"])

        # 1. Context-injection into TurnGraph
        g = TurnGraph()
        req = g.request("check my books")
        injected = store.inject_into_turn_graph(g, req)
        assert len(injected) == 2, f"Expected 2 injected profile nodes, got {injected}"
        pg = project_turn_graph(g, device="cpu")
        assert "concise bullet points" in pg.surfaces
        assert "my books means ledger.sqlite" in pg.surfaces
        print(f"Context-injection PASS: injected {injected} into TurnGraph")

        # 2. Forget preference -> not injected on next turn
        store.forget("reply_style")
        g2 = TurnGraph()
        req2 = g2.request("check my books")
        injected2 = store.inject_into_turn_graph(g2, req2)
        assert len(injected2) == 1, f"Expected 1 active profile node after forget, got {injected2}"
        print("Forget preference PASS: forgotten preference excluded from TurnGraph")

        # 3. CPU-only online head adaptation (backbone frozen)
        organs = SharedJEPAOrgans().to("cpu").eval()
        # Snapshot backbone weight to prove zero drift
        backbone_before = organs.encoder.out_proj.weight.detach().clone()

        with torch.no_grad():
            before_move = LOOP_MOVES[int(organs.score_loop(project_turn_graph(g2))["move_logits"].argmax().item())]

        target_move = "code" if before_move != "code" else "bash"
        elapsed_ms = online_adapt_move_head(organs, g2, correct_move=target_move, lr=0.1, steps=8)

        with torch.no_grad():
            after_move = LOOP_MOVES[int(organs.score_loop(project_turn_graph(g2))["move_logits"].argmax().item())]

        backbone_diff = (organs.encoder.out_proj.weight.detach() - backbone_before).abs().max().item()
        assert after_move == target_move, f"Expected {target_move}, got {after_move}"
        assert backbone_diff == 0.0, f"Backbone drifted by {backbone_diff}!"

        delta_bytes = save_user_head_delta(organs, tmp_dir / "user_head_emiliano.pt")
        print(f"Online CPU head adaptation PASS: {before_move!r} -> {after_move!r} in {elapsed_ms:.2f} ms")
        print(f"Backbone drift: {backbone_diff:.1f} | Per-user head delta size: {delta_bytes/1024:.1f} KB")
        print("ALL USER-LEARNING TESTS PASSED!")


if __name__ == "__main__":
    main()
