"""Background review of saved memory, run from the server's tick loop.

On by default; REBAR_MEMORY_REVIEW=0 turns it off. Every change is appended to
memory_review.jsonl beside the memory file.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import api_graph_memory as memory
from organ.internal.memory_review import review


def enabled() -> bool:
    return memory.enabled() and os.environ.get("REBAR_MEMORY_REVIEW", "1").strip() != "0"


def review_user(root: str, user: str) -> int:
    """Apply one review pass to a user's statements. Returns how many were retired."""
    with memory._LOCK:
        path = memory._path(root, user)
        if not path.exists():
            return 0
        rows = json.loads(path.read_text())
        live = [(r["id"], r["text"]) for r in rows
                if not r.get("superseded") and not r.get("pending_value")]
        changes = review(live)
        retire = {c.older for c in changes if c.kind != "conflict"}
        if not retire:
            return 0
        for row in rows:
            if row["id"] in retire:
                row["superseded"] = True
        swap = path.with_suffix(".tmp")
        swap.write_text(json.dumps(rows))
        swap.replace(path)
        with open(path.with_name("memory_review.jsonl"), "a") as log:
            for change in changes:
                log.write(json.dumps({"at": int(time.time()), **asdict(change)}) + "\n")
        memory._USERS.pop(str(path), None)  # reload from disk on the next message
        return len(retire)
