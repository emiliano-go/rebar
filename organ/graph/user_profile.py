"""Per-user context-injection into TurnGraph + lightweight CPU online head adaptation.

1. Context-injection: injects active user preferences, vocabulary aliases, and style
   rules into ``TurnGraph`` at turn start so Graph-JEPA Encoder C and the Writer see
   them natively in ``State.known``.
2. Online head-only retraining: when the user corrects a turn, freezes the shared
   ``GraphJEPAEncoder`` (zero catastrophic forgetting) and runs a few fast CPU steps
   on the tiny linear head (<5k params, <5 ms), saving a <30 KB per-user head delta.

Append-only TurnGraph and live-mask invariants proven in ``proofs/RebarWriter.lean``.
"""
from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from organ.graph.jepa_organs import LOOP_MOVES, SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.turn_graph import TurnGraph


@dataclass
class UserPref:
    key: str
    value: str
    role_tokens: list[str] = field(default_factory=list)
    active: bool = True


class UserProfileStore:
    """Append-only JSONL store of per-user preferences, aliases, and style rules."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.prefs: dict[str, UserPref] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self.prefs[row["key"]] = UserPref(**row)

    def remember(self, key: str, value: str, role_tokens: list[str] | None = None) -> None:
        pref = UserPref(key=key, value=value, role_tokens=role_tokens or key.split("_"), active=True)
        self.prefs[key] = pref
        self._append(pref)

    def forget(self, key: str) -> None:
        if key in self.prefs:
            self.prefs[key].active = False
            self._append(self.prefs[key])

    def _append(self, pref: UserPref) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"key": pref.key, "value": pref.value,
                                "role_tokens": pref.role_tokens, "active": pref.active}) + "\n")

    def inject_into_turn_graph(self, graph: TurnGraph, req_id: str) -> list[str]:
        """Inject all active user preferences as TurnGraph evidence nodes."""
        injected = []
        for pref in self.prefs.values():
            if not pref.active:
                continue
            nid = graph.add(
                "evidence",
                {"subtype": "profile", "surface": pref.value,
                 "role_tokens": ["user", "preference", *pref.role_tokens[:6]]},
                move="user_profile",
                for_=req_id,
            )
            injected.append(nid)
        return injected


def online_adapt_move_head(
    organs: SharedJEPAOrgans,
    graph: TurnGraph,
    correct_move: str,
    lr: float = 0.08,
    steps: int = 8,
) -> float:
    """Fast CPU-only head adaptation on a single user correction (backbone frozen).

    Returns elapsed milliseconds.
    """
    target_idx = LOOP_MOVES.index(correct_move)
    pg = project_turn_graph(graph, device="cpu")
    organs_cpu = organs.to("cpu")
    # Freeze shared Graph-JEPA backbone so other users/tasks never drift
    for p in organs_cpu.encoder.parameters():
        p.requires_grad_(False)
    for p in organs_cpu.move_scorer.parameters():
        p.requires_grad_(True)

    t0 = time.perf_counter()
    with torch.no_grad():
        z = organs_cpu.encoder(pg)
        pooled = organs_cpu.pool_live(z, pg).detach()

    opt = torch.optim.SGD(organs_cpu.move_scorer.parameters(), lr=lr, momentum=0.5)
    tgt = torch.tensor([target_idx], dtype=torch.long)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(organs_cpu.move_scorer(pooled).unsqueeze(0), tgt)
        loss.backward()
        opt.step()
    return (time.perf_counter() - t0) * 1000.0


def save_user_head_delta(organs: SharedJEPAOrgans, path: pathlib.Path) -> int:
    """Save only the tiny linear heads (<30 KB) for this user."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "move_scorer": organs.move_scorer.state_dict(),
        "memory_rel_head": organs.memory_rel_head.state_dict(),
        "web_hop_head": organs.web_hop_head.state_dict(),
    }
    torch.save(state, path)
    return path.stat().st_size
