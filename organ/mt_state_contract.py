"""Versioned contract and validator for the planner-facing DialogueState."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_PATH = Path(__file__).with_name("mt_state_contract.json")
_CONTRACT = json.loads(_PATH.read_text(encoding="utf-8"))
CONTRACT_VERSION = int(_CONTRACT["version"])
STATE_FIELDS = tuple(_CONTRACT["state_fields"])
GOAL_FIELDS = tuple(_CONTRACT["goal_fields"])
ENTITY_FIELDS = tuple(_CONTRACT["entity_fields"])
PENDING_FIELDS = tuple(_CONTRACT["pending_fields"])
ENTITY_REQUIRED = ("kind", "value", "producer", "turn", "seq")
PENDING_REQUIRED = ("text",)
GOAL_REQUIRED = ("text", "method", "required", "slots")


def contract() -> dict:
    return dict(_CONTRACT)


def validate_state_dict(raw: Any) -> list[str]:
    """Return contract violations; missing keys are allowed for migrations."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return ["state_not_object"]
    version = int(raw.get("contract_version") or 1)
    if version > CONTRACT_VERSION:
        errors.append("unsupported_contract_version:%s" % version)
    if "goal" in raw and raw["goal"] is not None:
        if not isinstance(raw["goal"], dict):
            errors.append("goal_not_object")
        else:
            missing = [f for f in GOAL_REQUIRED if f not in raw["goal"]]
            if missing:
                errors.append("goal_missing:" + ",".join(missing))
    for key, fields in (("entities", ENTITY_REQUIRED),
                        ("pending", PENDING_REQUIRED)):
        rows = raw.get(key) or []
        if not isinstance(rows, list):
            errors.append("%s_not_list" % key)
            continue
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append("%s[%d]_not_object" % (key, index))
                continue
            missing = [f for f in fields if f not in row]
            if missing:
                errors.append("%s[%d]_missing:%s" % (
                    key, index, ",".join(missing)))
    if not isinstance(raw.get("availability", {}), dict):
        errors.append("availability_not_object")
    if not isinstance(raw.get("plan_cursor", []), list):
        errors.append("plan_cursor_not_list")
    if not isinstance(raw.get("tool_history", []), list):
        errors.append("tool_history_not_list")
    return errors
