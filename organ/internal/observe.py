"""Look before acting: which tool lists the current place, and which values must be seen there."""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_PLACE = re.compile(r"current\s+(working\s+)?(directory|folder|place|dir)\b", re.IGNORECASE)
_LISTS = re.compile(r"^(ls|dir|list\w*|show_all\w*|show_files)$", re.IGNORECASE)
# arguments that point at something which must already exist
_EXISTING = re.compile(r"source|file|folder|directory|path|^first$|^second$", re.IGNORECASE)
_CREATES = re.compile(r"^(touch|create|make|mkdir|new|write|echo)", re.IGNORECASE)


def observer(tools: Sequence[dict[str, Any]]) -> str:
    """Name of the read-only tool that lists the current place, or "" when none is offered."""
    for tool in tools:
        required = (tool.get("parameters") or {}).get("required")
        if (not required and _LISTS.match(tool["name"])
                and _PLACE.search(tool.get("description") or "")):
            return tool["name"]
    return ""


def names(result: Any) -> list[str]:
    """Every name in a listing result."""
    if isinstance(result, str):
        return [result]
    if isinstance(result, dict):
        return [n for v in result.values() for n in names(v)]
    if isinstance(result, list):
        return [n for v in result for n in names(v)]
    return []


def must_exist(tool_name: str, param: str) -> bool:
    """True when this argument has to name something already there (not a new name)."""
    if _CREATES.match(tool_name) or re.match(r"(new|dir_name|destination|target)", param, re.I):
        return False
    return bool(_EXISTING.search(param))
