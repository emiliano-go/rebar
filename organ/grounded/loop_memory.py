"""Plan memory: the move sequences of checked successes, looked up for similar questions.

A plan is the list of move kinds of a run whose every move passed its check and whose answer was
"done". Only the kinds are stored, never literal arguments, so a plan carries over to other names.
Lookup: cosine similarity between the question and each stored question. A plan above THRESHOLD is
a prior for the picker (a bonus on the move of the same kind at the same step), never a forced
script: the picker may still choose another legal move.

The vector is a numpy character-trigram hash (no torch, no network). The concept index of
organ/grounded/concept.py can replace `embed` through `set_embedder`; the e5 model on disk needs
torch, so it is not used on the serving path.
"""
from __future__ import annotations

import json
import os
import re
import zlib
from pathlib import Path

import numpy as np

THRESHOLD = 0.6
DIM = 4096
BONUS = 0.75
_embedder = None


def default_path() -> Path:
    return Path(os.environ.get("REBAR_LOOP_PLANS", str(Path.home() / ".local/share/rebar/loop_plans.jsonl")))


def set_embedder(fn) -> None:
    """Replace the question embedder: fn(text) -> 1-D numpy vector."""
    global _embedder
    _embedder = fn


def embed(text: str) -> np.ndarray:
    if _embedder is not None:
        return np.asarray(_embedder(text), dtype=np.float64)
    v = np.zeros(DIM)
    t = f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "
    for i in range(len(t) - 2):
        v[zlib.crc32(t[i:i + 3].encode()) % DIM] += 1.0     # crc32, not hash(): stable across processes
    n = np.linalg.norm(v)
    return v / n if n else v


def record(question: str, kinds: list[str], path: Path | None = None) -> None:
    """Append one checked success."""
    path = path or default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps({"question": question, "kinds": kinds}, ensure_ascii=False) + "\n")


def lookup(question: str, path: Path | None = None, k: int = 3) -> list[tuple[float, list[str]]]:
    path = path or default_path()
    if not path.exists():
        return []
    q = embed(question)
    scored = []
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        sim = float(np.dot(q, embed(rec["question"])))
        if sim >= THRESHOLD:
            scored.append((sim, rec["kinds"]))
    return sorted(scored, key=lambda t: -t[0])[:k]


def prior(question: str, path: Path | None = None) -> list[str] | None:
    """The kinds of the most similar stored plan, or None."""
    hits = lookup(question, path, k=1)
    return hits[0][1] if hits else None
