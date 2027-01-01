"""Proactive and scheduled pipelines executed directly through ``big_loop.run()``.

Replaces hardcoded pipeline switches with ``PipelineSpec``, which can be:
1. Generated from natural language (``PipelineSpec.from_natural_language``).
2. Built by selecting messages from a past ``TurnGraph`` / chat history
   (``PipelineSpec.from_messages``).

Every scheduled or event-driven run executes directly through ``big_loop.run()``
with full ``TurnGraph`` provenance, rollback, and MCP tool access.
Append-only ``TurnGraph`` and live-mask invariants are proven in
``proofs/RebarWriter.lean``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from organ.graph import big_loop
from organ.graph.turn_graph import TurnGraph


def _extract_message_text(msg: dict[str, Any] | str) -> str:
    if isinstance(msg, str):
        return msg.strip()
    for key in ("content", "text", "message", "body"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_node_id(msg: dict[str, Any] | str) -> str | None:
    if isinstance(msg, dict):
        for key in ("node_id", "id"):
            val = msg.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _commit_id(commit: Any, idx: int) -> str:
    if isinstance(commit, dict):
        return str(commit.get("id", idx))
    return str(getattr(commit, "id", idx))


def _is_live_commit(commit: Any) -> bool:
    if isinstance(commit, dict):
        return bool(commit.get("live", True)) and not bool(commit.get("reverted", False))
    return bool(getattr(commit, "live", True)) and not bool(getattr(commit, "reverted", False))


@dataclass(frozen=True)
class PipelineSpec:
    """Declarative specification for a proactive or scheduled pipeline."""

    name: str
    prompt: str
    schedule: str = "manual"
    tools: tuple[str, ...] = ()
    source_node_ids: tuple[str, ...] = ()
    source_kind: str = "natural_language"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_natural_language(
        cls,
        text: str,
        schedule: str = "manual",
        name: str = "",
        tools: Sequence[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> "PipelineSpec":
        """Create a ``PipelineSpec`` from a natural-language description."""
        clean = text.strip()
        if not clean:
            raise ValueError("Pipeline natural-language description cannot be empty.")
        derived_name = name.strip() or "_".join(clean.lower().split()[:4])
        return cls(
            name=derived_name,
            prompt=clean,
            schedule=schedule.strip() or "manual",
            tools=tuple(tools),
            source_node_ids=(),
            source_kind="natural_language",
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_messages(
        cls,
        messages: Sequence[dict[str, Any] | str],
        schedule: str = "manual",
        name: str = "",
        tools: Sequence[str] = (),
        past: TurnGraph | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "PipelineSpec":
        """Build a ``PipelineSpec`` from selected ``TurnGraph`` or chat history messages."""
        texts: list[str] = []
        node_ids: list[str] = []
        for msg in messages:
            text = _extract_message_text(msg)
            if text:
                texts.append(text)
            nid = _extract_node_id(msg)
            if nid:
                node_ids.append(nid)

        if not texts:
            raise ValueError("Cannot build PipelineSpec from empty message selection.")

        if past is not None and not node_ids:
            # Record live commit node IDs from TurnGraph provenance (RebarWriter.lean).
            node_ids = [
                _commit_id(c, i)
                for i, c in enumerate(getattr(past, "commits", ()))
                if _is_live_commit(c)
            ]

        prompt = "\n".join(texts)
        derived_name = name.strip() or f"from_messages_{len(texts)}"
        return cls(
            name=derived_name,
            prompt=prompt,
            schedule=schedule.strip() or "manual",
            tools=tuple(tools),
            source_node_ids=tuple(node_ids),
            source_kind="turn_graph",
            metadata=dict(metadata or {}),
        )


@dataclass
class PipelineRunResult:
    """Result of executing a ``PipelineSpec`` through ``big_loop.run()``."""

    spec: PipelineSpec
    result: big_loop.Result
    graph: TurnGraph
    rolled_back: bool
    mcp_tools: tuple[str, ...]


def run_pipeline(
    spec: PipelineSpec,
    moves: Sequence[big_loop.Move],
    *,
    head: big_loop.DecisionHead | None = None,
    txn: Any = None,
    past: TurnGraph | None = None,
    mcp_tools: Sequence[str] = (),
    **run_kwargs: Any,
) -> PipelineRunResult:
    """Execute ``spec`` directly through ``big_loop.run()`` with TurnGraph provenance."""
    combined_tools = tuple(dict.fromkeys((*spec.tools, *mcp_tools)))
    result = big_loop.run(
        spec.prompt,
        moves,
        head=head,
        txn=txn,
        past=past,
        **run_kwargs,
    )
    graph = getattr(result, "graph", None) or TurnGraph()
    rolled_back = any(
        not _is_live_commit(c)
        for c in getattr(graph, "commits", ())
    )
    return PipelineRunResult(
        spec=spec,
        result=result,
        graph=graph,
        rolled_back=rolled_back,
        mcp_tools=combined_tools,
    )


class PipelineRegistry:
    """Dynamic registry replacing hardcoded pipeline switches."""

    def __init__(self) -> None:
        self._specs: dict[str, PipelineSpec] = {}

    def register(self, spec: PipelineSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> PipelineSpec:
        if name not in self._specs:
            raise KeyError(f"Unknown pipeline: {name!r}")
        return self._specs[name]

    def list(self) -> list[PipelineSpec]:
        return list(self._specs.values())

    def run(
        self,
        name: str,
        moves: Sequence[big_loop.Move],
        **kwargs: Any,
    ) -> PipelineRunResult:
        return run_pipeline(self.get(name), moves, **kwargs)
