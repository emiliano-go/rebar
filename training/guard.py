"""No head is trained before the rules were checked (~/.claude/rebar-rules, the list the other gates
read too): registered data, a sample read by eye, nothing copied from an exam or a reported message,
no benchmark, and no data changed after an exam of that head was read. Every trainer calls `start`;
`rust_fit.fit` refuses to run without it."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

GATE = Path(os.environ.get("REBAR_RULES", Path.home() / ".claude" / "rebar-rules")) / "gate.py"
_HEAD: list[str] = []


class RuleBroken(RuntimeError):
    pass


def start(head: str, data: list, spec: list) -> None:
    """`data`: every file rows are read from. `spec`: the programs that make rows of them."""
    of = importlib.util.spec_from_file_location("rebar_gate", GATE)
    gate = importlib.util.module_from_spec(of)
    of.loader.exec_module(gate)
    if gate.decide(list(gate.train(head, data, spec))):
        raise RuleBroken("%s is not trained: see the rules named above" % head)
    gate.note("train", head=head, spec=gate.R["_hash"])
    _HEAD.append(head)


def need() -> None:
    if not _HEAD:
        raise RuleBroken("a trainer must call training.guard.start(head, data, spec) first")
