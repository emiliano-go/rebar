"""The reasoner's heads for graph memory. REBAR_GRAPH_REASONER=0 turns it off.

One set of heads serves every user. A missing export raises: scripts/export_rust_models.py.
"""
from __future__ import annotations

import datetime
import os

from model import reader_heads
from organ.graph.memory_turn import Reasoning

_HEADS: list = []
_FACTS: dict[str, list[dict]] = {}  # statement text -> extracted facts
_CACHED = 20_000


def _heads():
    if not _HEADS:
        _HEADS.append(reader_heads.load())
    return _HEADS[0]


def _facts(statements):
    out = []
    for s in statements:
        if s.text not in _FACTS:
            if len(_FACTS) >= _CACHED:
                _FACTS.clear()
            _FACTS[s.text] = [reader_heads.evidence_value(f) for f in _heads().extract(s.text)]
        out.extend((s.id, dict(value)) for value in _FACTS[s.text])
    return out


def reasoning() -> Reasoning | None:
    if os.environ.get("REBAR_GRAPH_REASONER", "1").strip() == "0":
        return None
    return Reasoning(plan=lambda q: _heads().plan(q), facts=_facts,
                     today=lambda: datetime.datetime.now().astimezone().date())
