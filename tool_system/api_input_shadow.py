"""Run the input head beside today's router and only log what it would have done
(REBAR_INPUT_SHADOW=1). It changes no reply and runs no action."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from organ.graph import understand

REGISTRY = os.environ.get("REBAR_TOOL_REGISTRY", "")
_LOADED: list = []


def enabled() -> bool:
    return os.environ.get("REBAR_INPUT_SHADOW", "0").strip() == "1"


def missing() -> str:
    """Why shadow mode cannot start, or ""."""
    if not understand.MODEL.is_file():
        return f"missing {understand.MODEL} (train it: python -m training.understand.train)"
    if not Path(REGISTRY).is_file():
        return "REBAR_TOOL_REGISTRY must name the tool registry file"
    return ""


def loaded() -> tuple[Any, list]:
    """The model and the registry's tools, read once."""
    if not _LOADED:
        data = json.loads(Path(REGISTRY).read_text())
        rows = data["tools"] if isinstance(data, dict) and "tools" in data else data
        if isinstance(rows, dict):
            rows = [dict(v, name=k) for k, v in rows.items()]
        _LOADED.extend((understand.load(), understand.from_registry(rows)))
    return _LOADED[0], _LOADED[1]


def observe(text: str, trace: Any) -> None:
    for got in understand.understand_all(loaded()[0], text, loaded()[1]):
        trace.decision("input_head", "shadow", f"{got.tool}.{got.action}".rstrip("."),
                       reason="would ask" if got.ask else "sure" if got.tool != "none" else "",
                       scores={"sure": round(got.sure, 2)},
                       candidates=sorted(got.values))  # field names only, never the words
