"""The person was shown some files and asked which one. Their answer picks one of those, and the loop asks
the earlier question again with that file only. Read from the past graph: what was offered is on it.

Proof: proofs/RebarChooseFile.lean (the narrowing to one file shown), tied by tests/test_choose_file.py::test_the_same_in_lean.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

from organ.graph import elsewhere
from organ.graph.turn_graph import TurnGraph

from .which_file import nth


def offered(past: TurnGraph) -> tuple[str, ...]:
    """The files the last turn asked about, in the order shown. None when it ended otherwise."""
    nodes = list(past.nodes().values())
    last = max((n["turn"] for n in nodes), default=-1)
    mine = [n for n in nodes if n["turn"] == last and n["kind"] != "request"]
    shown = [n for n in mine if (n["data"].get("data") or {}).get("which_file")]
    return tuple(shown[-1]["data"]["data"]["which_file"]) if shown and shown[-1] is mine[-1] else ()


def reader(find: Callable[[str, Sequence[str]], dict]) -> elsewhere.Reader:
    """`find(text, among)`: ctl.documents_find. A message that says more than which file is not an
    answer to that question, and goes the usual way."""
    def read(message: str, past: TurnGraph) -> elsewhere.Again | None:
        files = offered(past)
        asked = elsewhere.earlier(past) if files else []
        if not asked:
            return None
        at = nth(message, len(files))
        if at is not None:
            return elsewhere.Again(asked[0].node, "documents", files=(files[at],))
        got = find(message, files)
        if got["sure"] and not got["other"]:
            return elsewhere.Again(asked[0].node, "documents", files=tuple(got["files"]))
        return None
    return read


def first(*readers: elsewhere.Reader) -> elsewhere.Reader:
    return lambda message, past: next((a for r in readers if (a := r(message, past))), None)
