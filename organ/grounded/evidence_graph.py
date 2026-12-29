"""Deterministic evidence graph over common EvidenceHit records."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from organ.grounded.evidence_hit import EvidenceHit, Visibility


@dataclass
class EvidenceGraph:
    nodes: dict[str, EvidenceHit] = field(default_factory=dict)
    edges: list[tuple[str, str, str]] = field(default_factory=list)

    def add(self, hit: EvidenceHit) -> str:
        self.nodes[hit.passage_id] = hit
        return hit.passage_id

    def add_edge(self, source_id: str, target_id: str, kind: str) -> None:
        if source_id in self.nodes and target_id in self.nodes:
            edge = (source_id, target_id, kind)
            if edge not in self.edges:
                self.edges.append(edge)

    def neighbors(self, passage_id: str, kind: str | None = None) -> list[EvidenceHit]:
        out = []
        for a, b, edge_kind in self.edges:
            if kind is not None and edge_kind != kind:
                continue
            if a == passage_id and b in self.nodes:
                out.append(self.nodes[b])
            elif b == passage_id and a in self.nodes:
                out.append(self.nodes[a])
        return out

    def expand(self, seeds: Iterable[EvidenceHit]) -> list[EvidenceHit]:
        """Deterministic one-hop expansion in insertion/edge order."""
        seen = {h.passage_id for h in seeds}
        out = list(seeds)
        for hit in seeds:
            for neighbor in self.neighbors(hit.passage_id):
                if neighbor.passage_id not in seen:
                    seen.add(neighbor.passage_id)
                    out.append(neighbor)
        return out

    def mark_unread(self, passage_id: str, reason: str = "") -> None:
        hit = self.nodes.get(passage_id)
        if hit is not None:
            self.nodes[passage_id] = hit.mark(Visibility.UNREAD)

    @classmethod
    def from_hits(cls, hits: Iterable[EvidenceHit]) -> "EvidenceGraph":
        graph = cls()
        ordered = list(hits)
        for hit in ordered:
            graph.add(hit)
        # deterministic proximity edges inside the same document/section
        by_doc: dict[tuple[str, str], list[EvidenceHit]] = {}
        for hit in ordered:
            by_doc.setdefault((hit.document_id, hit.section_id), []).append(hit)
        for group in by_doc.values():
            group.sort(key=lambda h: (h.offsets[0], h.rank, h.passage_id))
            for left, right in zip(group, group[1:]):
                graph.add_edge(left.passage_id, right.passage_id, "adjacent")
        return graph


__all__ = ["EvidenceGraph"]
