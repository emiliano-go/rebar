"""Append-only evidence store with content digests and provenance."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from organ.graph.errors import StoreError

KINDS = ("text", "record", "number", "collection", "image", "derived")
SUPPORT = ("raw", "extracted", "derived", "verified", "contested")


def _canonical(value: Any, name: str) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise StoreError("not_json", f"{name} is not JSON-compatible") from exc


class EvidenceStore:
    """Append-only list of evidence items. Reads return copies."""

    def __init__(self) -> None:
        self._items: list[dict[str, Any]] = []
        self._index: dict[str, int] = {}

    def add(self, kind: str, value: Any, produced_by: str, source: dict[str, Any] | None = None,
            parents: tuple[str, ...] = (), status: str = "raw") -> str:
        """Append an item and return its id ("ev_1", "ev_2", ...)."""
        if kind not in KINDS:
            raise StoreError("unknown_kind", f"kind must be one of {KINDS}")
        if status not in SUPPORT:
            raise StoreError("unknown_status", f"status must be one of {SUPPORT}")
        if not isinstance(produced_by, str) or not produced_by.strip():
            raise StoreError("empty_producer", "produced_by must be a non-empty string")
        if not isinstance(parents, tuple) or not all(isinstance(p, str) for p in parents):
            raise StoreError("wrong_type", "parents must be a tuple of ids")
        for parent in parents:
            if parent not in self._index:
                raise StoreError("unknown_parent", f"parent {parent} is not in the store")
        if kind == "derived" and not parents:
            raise StoreError("derived_without_parents", "a derived item needs parents")
        if source is not None:
            _canonical(source, "source")
        digest = hashlib.sha256(_canonical(value, "value").encode("utf-8")).hexdigest()
        item_id = f"ev_{len(self._items) + 1}"
        self._index[item_id] = len(self._items)
        self._items.append({
            "id": item_id,
            "kind": kind,
            "value": copy.deepcopy(value),
            "digest": digest,
            "produced_by": produced_by,
            "source": copy.deepcopy(source),
            "parents": tuple(parents),
            "status": status,
        })
        return item_id

    def get(self, item_id: str) -> dict[str, Any]:
        """Return a deep copy of one item."""
        if item_id not in self._index:
            raise StoreError("unknown_id", f"no evidence item {item_id}")
        return copy.deepcopy(self._items[self._index[item_id]])

    def items(self) -> list[dict[str, Any]]:
        """Return deep copies of all items in insertion order."""
        return copy.deepcopy(self._items)
