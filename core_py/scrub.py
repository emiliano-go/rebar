"""A JSON-safe, bounded copy of a value with secrets removed, for anything that is logged."""
from __future__ import annotations

import re
from typing import Any

from core_py.shared import SECRET_RE, SECRET_SHAPE_RE

MAX_STRING = 400
MAX_ITEMS = 50
MAX_DEPTH = 8
MAX_RECORD = 64 * 1024
REDACTED = "[redacted]"
_KEY_SECRET_RE = re.compile(SECRET_RE.pattern, re.IGNORECASE)


def _truncate_text(text: str) -> str:
    if len(text) <= MAX_STRING:
        return text
    return f"{text[:MAX_STRING]}...[truncated {len(text) - MAX_STRING} chars]"


def scrub(value: Any, depth: int = 0) -> Any:
    """JSON-safe, redacted, bounded copy of ``value``."""
    if depth >= MAX_DEPTH:
        return f"[max depth {MAX_DEPTH} reached]"
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else str(value)
    if isinstance(value, str):
        return _truncate_text(SECRET_SHAPE_RE.sub(REDACTED, value))
    if isinstance(value, bytes | bytearray):
        return f"[{len(value)} bytes]"
    if isinstance(value, dict | list | tuple | set | frozenset):
        items = list(value.items()) if isinstance(value, dict) else [(None, v) for v in value]
        out_items = items[:MAX_ITEMS]
        if isinstance(value, dict):
            result: Any = {}
            for key, item in out_items:
                skey = str(key)
                if _KEY_SECRET_RE.search(skey.replace("_", " ").replace("-", " ")):
                    result[skey] = REDACTED
                else:
                    result[skey] = scrub(item, depth + 1)
        else:
            result = [scrub(item, depth + 1) for _k, item in out_items]
        if len(items) > MAX_ITEMS:
            marker = f"[truncated {len(items) - MAX_ITEMS} items]"
            if isinstance(result, dict):
                result["..."] = marker
            else:
                result.append(marker)
        return result
    return scrub(str(value), depth)
