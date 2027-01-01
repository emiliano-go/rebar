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
from collections.abc import Sequence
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
    kind: str = "preference"
    context: str = ""
    weight: float = 1.0


class UserProfileStore:
    """Append-only JSONL store of per-user preferences, aliases, styles, tool affinities, and constraints."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.prefs: dict[str, UserPref] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self.prefs[row["key"]] = UserPref(
                    key=row["key"],
                    value=row["value"],
                    role_tokens=row.get("role_tokens", []),
                    active=row.get("active", True),
                    kind=row.get("kind", "preference"),
                    context=row.get("context", ""),
                    weight=float(row.get("weight", 1.0)),
                )

    def remember(
        self,
        key: str,
        value: str,
        role_tokens: list[str] | None = None,
        *,
        kind: str = "preference",
        context: str = "",
        weight: float = 1.0,
    ) -> None:
        pref = UserPref(
            key=key,
            value=value,
            role_tokens=role_tokens or key.split("_"),
            active=True,
            kind=kind,
            context=context,
            weight=float(weight),
        )
        self.prefs[key] = pref
        self._append(pref)

    def remember_alias(self, alias: str, target: str) -> None:
        """Store a recurring person, project, or account alias."""
        clean = alias.strip().lower()
        self.remember(
            f"alias:{clean}",
            f"{alias.strip()} = {target.strip()}",
            role_tokens=["alias", clean],
            kind="alias",
            context=clean,
            weight=1.5,
        )

    def remember_style(self, context: str, rule: str) -> None:
        """Store a per-context output or formatting habit."""
        ctx = context.strip().lower()
        self.remember(
            f"style:{ctx}",
            rule.strip(),
            role_tokens=["style", ctx],
            kind="style",
            context=ctx,
            weight=1.5,
        )

    def remember_constraint(self, key: str, rule: str) -> None:
        """Store a high-priority correction constraint so mistakes do not repeat."""
        clean = key.strip().lower()
        self.remember(
            f"constraint:{clean}",
            rule.strip(),
            role_tokens=["constraint", clean],
            kind="constraint",
            context=clean,
            weight=2.0,
        )

    def record_tool_affinity(self, topic: str, tool_name: str, increment: float = 1.0) -> float:
        """Increment affinity weight between a topic and an MCP tool."""
        t = topic.strip().lower() or "general"
        tool = tool_name.strip()
        key = f"tool_affinity:{t}:{tool}"
        prev = self.prefs.get(key)
        new_weight = (prev.weight if prev and prev.active else 0.0) + float(increment)
        self.remember(
            key,
            tool,
            role_tokens=["tool_affinity", t, tool],
            kind="tool_affinity",
            context=t,
            weight=new_weight,
        )
        return new_weight

    def top_tools_for_topic(self, topic: str, limit: int = 5) -> list[str]:
        """Return the highest-affinity MCP tools for ``topic``."""
        t = topic.strip().lower() or "general"
        matches = [
            p
            for p in self.prefs.values()
            if p.active and p.kind == "tool_affinity" and p.context == t
        ]
        matches.sort(key=lambda p: p.weight, reverse=True)
        return [p.value for p in matches[:limit]]

    def learn_from_turn_graph(self, record: dict) -> int:
        """Extract tool affinities from a completed TurnGraph log record."""
        topic = str(record.get("topic") or "general").strip().lower()
        tools = record.get("tools") or ()
        count = 0
        for tool in tools:
            if isinstance(tool, str) and tool.strip():
                self.record_tool_affinity(topic, tool.strip(), increment=1.0)
                count += 1
        return count

    def forget(self, key: str) -> None:
        if key in self.prefs:
            self.prefs[key].active = False
            self._append(self.prefs[key])

    def _append(self, pref: UserPref) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "key": pref.key,
                        "value": pref.value,
                        "role_tokens": pref.role_tokens,
                        "active": pref.active,
                        "kind": pref.kind,
                        "context": pref.context,
                        "weight": pref.weight,
                    }
                )
                + "\n"
            )

    def inject_into_turn_graph(self, graph: TurnGraph, req_id: str) -> list[str]:
        """Inject all active user preferences as TurnGraph evidence nodes."""
        injected = []
        active_prefs = [p for p in self.prefs.values() if p.active]
        active_prefs.sort(key=lambda p: p.weight, reverse=True)
        for pref in active_prefs:
            nid = graph.add(
                "evidence",
                {
                    "subtype": "profile",
                    "profile_kind": pref.kind,
                    "context": pref.context,
                    "weight": pref.weight,
                    "surface": pref.value,
                    "role_tokens": ["user", pref.kind, *pref.role_tokens[:6]],
                },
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


@dataclass(frozen=True)
class AdaptationGateResult:
    """Outcome of a held-out gated online adaptation step."""

    promoted: bool
    rolled_back: bool
    elapsed_ms: float
    before_errors: int
    after_errors: int
    total: int

    @property
    def before_correct(self) -> int:
        return self.total - self.before_errors

    @property
    def after_correct(self) -> int:
        return self.total - self.after_errors


def _eval_move_head_errors(
    organs_cpu: SharedJEPAOrgans,
    held_out: Sequence[tuple[TurnGraph, str]],
) -> tuple[int, int]:
    """Return exact ``(errors, total)`` counts on held-out ``(graph, expected_move)`` pairs."""
    errors = 0
    total = len(held_out)
    with torch.no_grad():
        for graph, expected_move in held_out:
            target_idx = LOOP_MOVES.index(expected_move)
            pg = project_turn_graph(graph, device="cpu")
            z = organs_cpu.encoder(pg)
            pooled = organs_cpu.pool_live(z, pg)
            pred_idx = int(organs_cpu.move_scorer(pooled).argmax(dim=-1).item())
            if pred_idx != target_idx:
                errors += 1
    return errors, total


def gated_online_adapt_move_head(
    organs: SharedJEPAOrgans,
    graph: TurnGraph,
    correct_move: str,
    held_out: Sequence[tuple[TurnGraph, str]],
    lr: float = 0.08,
    steps: int = 8,
) -> AdaptationGateResult:
    """Run ``online_adapt_move_head`` behind the held-out promotion gate.

    Mirrors the exact cross-multiplied integer error comparison from
    ``proofs/RebarPersonalModelPromotion.lean``: snapshots ``move_scorer``
    weights before adaptation, runs ``online_adapt_move_head``, evaluates on
    ``held_out`` ``(graph, expected_move)`` pairs, and rolls back if held-out
    accuracy regresses (``after_errors * before_total > before_errors * after_total``).
    """
    organs_cpu = organs.to("cpu")
    before_state = {
        k: v.detach().clone() for k, v in organs_cpu.move_scorer.state_dict().items()
    }
    before_errors, before_total = _eval_move_head_errors(organs_cpu, held_out)

    elapsed_ms = online_adapt_move_head(
        organs_cpu,
        graph,
        correct_move,
        lr=lr,
        steps=steps,
    )
    after_errors, after_total = _eval_move_head_errors(organs_cpu, held_out)

    regressed = (
        before_total > 0
        and after_total > 0
        and (after_errors * before_total > before_errors * after_total)
    )
    if regressed:
        organs_cpu.move_scorer.load_state_dict(before_state)
        return AdaptationGateResult(
            promoted=False,
            rolled_back=True,
            elapsed_ms=elapsed_ms,
            before_errors=before_errors,
            after_errors=after_errors,
            total=after_total,
        )
    return AdaptationGateResult(
        promoted=True,
        rolled_back=False,
        elapsed_ms=elapsed_ms,
        before_errors=before_errors,
        after_errors=after_errors,
        total=after_total,
    )
