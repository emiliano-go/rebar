"""Which moves a message goes to: decided once from what kind of message it is, before any runs.

Commands and questions the engine itself has open come first, whatever the kind; each of those
moves recognises its own exact form. The rest are only for the kinds named here.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

from organ.graph.big_loop import Move

ALWAYS = ("coding_move", "referents", "machine", "autoweb", "window", "doc_window", "docwindow", "compound", "confirm",
          "export", "database", "received", "latex", "web_offer", "askback", "shell", "code", "models_a", "models")
FOR = {
    "change": ("temporal_memory", "analyst_organ", "input", "compound", "shell", "code", "models_a", "models", "business", "linked", "plan", "records", "learn", "memory", "schedule"),
    "ask": ("vision", "business", "stock", "math_organ", "analyst_organ", "temporal_memory", "input", "records", "learn", "memory", "schedule", "figure", "entries", "summarize", "documents"),
    "compute": ("vision", "math", "math_organ", "analyst_organ", "reason", "linked", "stock", "business", "memory", "input", "records", "entries", "documents"),
    "lookup": ("vision", "math", "math_organ", "temporal_memory", "explain_early", "entries", "summarize", "documents", "definition", "research", "followup", "evidence", "claim",
               "explain", "web"),
    "clock": ("assistant", "conversation", "schedule"),
    "chat": ("assistant", "conversation", "explain_early", "followup", "memory", "temporal_memory", "heard"),
    "read": ("document_commands", "analyst_organ", "summarize", "documents", "read_back"),
    "write": ("write",),
    "cannot": ("entries", "decline"),
}
ANY = ("find_file",)         # after a kind's own: any message may speak of one of the person's files
LAST = ("route", "who")         # what nothing answered: the refusal in words
SAVES = ("change", "read")       # taking in documents writes them down
ASKS = ("ask", "lookup", "compute", "clock")
SURE = 0.6                      # below this the second kind is offered too, and nothing is saved unasked


def picker(kind_of: Callable[[str], list[tuple[str, float]]]):
    """`kind_of(part)` -> kinds, likeliest first, with their chances."""
    def pick(part: str, moves: Sequence[Move]) -> tuple[dict, list[Move]]:
        ranked = kind_of(part)
        kind, sure = ranked[0]
        kinds = [kind] if sure >= SURE else [k for k, _ in ranked[:2]]
        own = {n for k in kinds for n in FOR[k]}        # a kind that places one of the first moves itself
        names = [*(n for n in ALWAYS if n not in own), *(n for k in kinds for n in FOR[k]), *ANY, *LAST]
        if kind in SAVES and sure < SURE:       # the input head asks before it saves; records does not
            names = [n for n in names if n != "records"]
        by_name = {m.name: m for m in moves}
        missing = set(names) - set(by_name)
        if missing:
            raise ValueError("no such move: %s" % ", ".join(sorted(missing)))
        saves = kind in SAVES
        chosen = [_reads_only(by_name[n]) if not saves and n not in ALWAYS else by_name[n]
                  for n in dict.fromkeys(names)]
        return {"kind": kind, "sure": round(sure, 3), "second": ranked[1][0] if len(ranked) > 1 else "",
                "saves": saves, "free": ALWAYS}, chosen
    return pick


def marked(text: str, ranked: list[tuple[str, float]]) -> str:
    """The question mark people leave out, put back when the words are a question. The parts that
    tell a question by its mark then all agree, and none of them has to guess again."""
    kind, sure = ranked[0]
    if kind not in ASKS or sure < SURE or text.rstrip().endswith("?"):
        return text
    return text.rstrip(" .!") + "?"


def _reads_only(move: Move) -> Move:
    """Asked to look, not to change: what it finds is judged like any other answer."""
    return replace(move, writes=lambda _part: False)
