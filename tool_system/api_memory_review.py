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
review = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.memory_review', 'review')


def enabled() -> bool:
    return memory.enabled() and os.environ.get("REBAR_MEMORY_REVIEW", "1").strip() != "0"


def review_user(root: str, user: str) -> int:
    """Apply one review pass to a user's statements. Returns how many were retired."""
    with memory._LOCK:
        path = memory._path(root, user)
        turn = memory._USERS.get(str(path))
        if not path.exists() or (turn is not None and turn.pending is not None):
            return 0  # reloading now would drop a correction that waits for yes or no
        rows = json.loads(path.read_text())
        live = [(r["id"], r["text"]) for r in rows
                if not r.get("superseded") and not r.get("pending_value")]
        log_path = path.with_name("memory_review.jsonl")
        logged = set()
        if log_path.exists():
            for line in log_path.read_text().splitlines():
                entry = json.loads(line)
                logged.add((entry["kind"], entry["older"], entry["newer"]))
        changes = [c for c in review(live) if (c.kind, c.older, c.newer) not in logged]
        retire = {c.older for c in changes if c.kind != "conflict"}
        if retire:
            for row in rows:
                if row["id"] in retire:
                    row["superseded"] = True
            swap = path.with_suffix(".tmp")
            swap.write_text(json.dumps(rows))
            swap.replace(path)
            memory._USERS.pop(str(path), None)  # reload from disk on the next message
        if changes:
            with open(log_path, "a") as log:
                for change in changes:
                    log.write(json.dumps({"at": int(time.time()), **asdict(change)}) + "\n")
        return len(retire)
