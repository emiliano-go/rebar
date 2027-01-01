"""Habit mining, proactive pipeline suggestions, and read-only pre-fetch staging.

Mines recurring tool/move motifs from ``turn_graphs.jsonl``, proposes 1-click
``PipelineSpec`` workflows, and runs read-only background pre-fetches through
``big_loop.run()`` while staging write actions for explicit user approval.

Append-only ``TurnGraph`` and live-mask invariants are proven in
``proofs/RebarWriter.lean``.
"""

from __future__ import annotations

import json
import pathlib
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

from organ.graph import big_loop
from organ.graph.pipelines import PipelineRunResult, PipelineSpec, run_pipeline
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore

_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _parse_timestamp(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(float(raw), tz=timezone.utc)
    if isinstance(raw, str) and raw.strip():
        text = raw.strip().replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            return None
    return None


def _canonical_signature(record: dict[str, Any]) -> tuple[str, ...]:
    tools = [str(t).strip() for t in (record.get("tools") or ()) if str(t).strip()]
    if tools:
        return tuple(tools)
    moves = [str(m).strip() for m in (record.get("moves") or ()) if str(m).strip()]
    return tuple(moves)


@dataclass(frozen=True)
class TurnHabit:
    """A recurring multi-turn or multi-tool habit mined from TurnGraph logs."""

    signature: str
    tools: tuple[str, ...]
    sample_prompts: tuple[str, ...]
    occurrences: int
    typical_hour: int | None = None
    typical_weekday: int | None = None
    confidence: float = 0.0

    def inferred_schedule(self) -> str:
        if self.typical_hour is None:
            return "manual"
        hh = f"{self.typical_hour:02d}:00"
        if self.typical_weekday is not None:
            return f"weekly:{_WEEKDAYS[self.typical_weekday]}@{hh}"
        return f"daily@{hh}"


class HabitMiner:
    """Mines recurring user habits from ``turn_graphs.jsonl`` records."""

    def mine_records(
        self,
        records: Sequence[dict[str, Any]],
        *,
        min_occurrences: int = 3,
        max_samples: int = 3,
    ) -> list[TurnHabit]:
        grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            sig = _canonical_signature(rec)
            if not sig:
                continue
            grouped[sig].append(rec)

        habits: list[TurnHabit] = []
        for sig, rows in grouped.items():
            if len(rows) < min_occurrences:
                continue
            prompts = [
                str(r.get("prompt") or r.get("text") or "").strip()
                for r in rows
                if str(r.get("prompt") or r.get("text") or "").strip()
            ]
            if not prompts:
                continue

            hours: list[int] = []
            weekdays: list[int] = []
            for r in rows:
                dt = _parse_timestamp(r.get("timestamp") or r.get("ts"))
                if dt is not None:
                    hours.append(dt.hour)
                    weekdays.append(dt.weekday())

            typical_hour: int | None = None
            typical_weekday: int | None = None
            if hours:
                top_h, h_cnt = Counter(hours).most_common(1)[0]
                if h_cnt / len(hours) >= 0.6:
                    typical_hour = top_h
            if weekdays:
                top_w, w_cnt = Counter(weekdays).most_common(1)[0]
                if w_cnt / len(weekdays) >= 0.6:
                    typical_weekday = top_w

            confidence = min(1.0, len(rows) / float(max(min_occurrences + 2, 5)))
            habits.append(
                TurnHabit(
                    signature=" -> ".join(sig),
                    tools=sig,
                    sample_prompts=tuple(prompts[-max_samples:]),
                    occurrences=len(rows),
                    typical_hour=typical_hour,
                    typical_weekday=typical_weekday,
                    confidence=round(confidence, 3),
                )
            )

        habits.sort(key=lambda h: (h.occurrences, h.confidence), reverse=True)
        return habits

    def mine_jsonl(
        self,
        path: pathlib.Path,
        *,
        min_occurrences: int = 3,
        max_samples: int = 3,
    ) -> list[TurnHabit]:
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            records.append(json.loads(line))
        return self.mine_records(records, min_occurrences=min_occurrences, max_samples=max_samples)

    def propose_pipeline(self, habit: TurnHabit) -> PipelineSpec:
        """Convert a mined habit into a 1-click ``PipelineSpec``."""
        name = "habit_" + "_".join(t.replace(".", "_").replace(":", "_") for t in habit.tools[:3])
        return PipelineSpec.from_messages(
            list(habit.sample_prompts),
            schedule=habit.inferred_schedule(),
            name=name,
            tools=habit.tools,
            metadata={
                "habit_signature": habit.signature,
                "occurrences": habit.occurrences,
                "confidence": habit.confidence,
                "proactive": True,
            },
        )


@dataclass
class StagedAction:
    """A pre-fetched draft awaiting user approval before any write side effect."""

    action_id: str
    spec: PipelineSpec
    draft_text: str
    pending_writes: tuple[str, ...]
    graph: TurnGraph
    status: str = "pending_approval"
    metadata: dict[str, Any] = field(default_factory=dict)


class ProactiveEngine:
    """Coordinates user learning, habit suggestions, and safe read-only pre-fetch."""

    def __init__(
        self,
        profile: UserProfileStore,
        miner: HabitMiner | None = None,
    ) -> None:
        self.profile = profile
        self.miner = miner or HabitMiner()
        self.staged: dict[str, StagedAction] = {}
        self.dismissed_signatures: set[str] = set()
        self.registered_signatures: set[str] = set()

    def observe_turn(self, record: dict[str, Any]) -> int:
        """Learn tool affinities from a completed turn record."""
        return self.profile.learn_from_turn_graph(record)

    def suggest_pipelines(
        self,
        source: pathlib.Path | Sequence[dict[str, Any]],
        *,
        min_occurrences: int = 3,
    ) -> list[PipelineSpec]:
        if isinstance(source, pathlib.Path):
            habits = self.miner.mine_jsonl(source, min_occurrences=min_occurrences)
        else:
            habits = self.miner.mine_records(source, min_occurrences=min_occurrences)

        proposals: list[PipelineSpec] = []
        for habit in habits:
            if habit.signature in self.dismissed_signatures:
                continue
            if habit.signature in self.registered_signatures:
                continue
            proposals.append(self.miner.propose_pipeline(habit))
        return proposals

    def dismiss_suggestion(self, signature: str) -> None:
        self.dismissed_signatures.add(signature)

    def register_pipeline(self, spec: PipelineSpec) -> None:
        sig = str(spec.metadata.get("habit_signature") or "")
        if sig:
            self.registered_signatures.add(sig)

    def run_readonly_prefetch(
        self,
        spec: PipelineSpec,
        moves: Sequence[big_loop.Move],
        *,
        write_tools: Sequence[str] = (),
        head: big_loop.DecisionHead | None = None,
        txn: Any = None,
        **run_kwargs: Any,
    ) -> StagedAction:
        """Run only read-only steps through ``big_loop.run()`` and stage any write tools."""
        write_set = {w.strip() for w in write_tools if w.strip()}
        readonly_tools = tuple(t for t in spec.tools if t not in write_set)
        deferred_writes = tuple(t for t in spec.tools if t in write_set)

        readonly_spec = PipelineSpec(
            name=spec.name,
            prompt=spec.prompt,
            schedule=spec.schedule,
            tools=readonly_tools,
            source_node_ids=spec.source_node_ids,
            source_kind=spec.source_kind,
            metadata={**spec.metadata, "readonly_prefetch": True},
        )

        past = TurnGraph()
        req_id = past.add("request", {"text": spec.prompt}, move="proactive_prefetch")
        self.profile.inject_into_turn_graph(past, req_id)

        run_res = run_pipeline(
            readonly_spec,
            moves,
            head=head,
            txn=txn,
            past=past,
            mcp_tools=readonly_tools,
            **run_kwargs,
        )

        action_id = f"staged_{uuid.uuid4().hex[:10]}"
        action = StagedAction(
            action_id=action_id,
            spec=spec,
            draft_text=str(getattr(run_res.result, "answer", "") or ""),
            pending_writes=deferred_writes,
            graph=run_res.graph,
            status="pending_approval",
            metadata={"readonly_tools": readonly_tools},
        )
        self.staged[action_id] = action
        return action

    def approve_staged(
        self,
        action_id: str,
        moves: Sequence[big_loop.Move],
        *,
        head: big_loop.DecisionHead | None = None,
        txn: Any = None,
        **run_kwargs: Any,
    ) -> PipelineRunResult:
        """Approve a staged action and execute the full pipeline including writes."""
        if action_id not in self.staged:
            raise KeyError(f"Unknown staged action: {action_id}")
        action = self.staged[action_id]
        if action.status != "pending_approval":
            raise ValueError(f"Staged action {action_id} is already {action.status}.")
        action.status = "approved"
        return run_pipeline(
            action.spec,
            moves,
            head=head,
            txn=txn,
            past=action.graph,
            mcp_tools=action.spec.tools,
            **run_kwargs,
        )

    def dismiss_staged(self, action_id: str) -> None:
        """Dismiss a staged action without executing any write tools."""
        if action_id not in self.staged:
            raise KeyError(f"Unknown staged action: {action_id}")
        self.staged[action_id].status = "dismissed"
