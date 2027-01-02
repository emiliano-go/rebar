"""One module per job of the big loop. This file only says which take part and in what order."""
from __future__ import annotations

from dataclasses import replace

from . import (assistant, business, coding_move, compound, conversation, documents, engine_lanes, graph_organs, input_head, latex, learn, memory, planner, plans, pre, referents,
               records, schedule, vision, web, write)
from .base import Turn
from .kinds import LAST

# cheapest and surest first
PLAIN = ("coding_move", "referents", "machine", "autoweb", "window", "doc_window", "docwindow", "compound",
         "confirm", "export", "database", "received", "explain_early", "latex", "linked", "business", "planner", "math", "math_organ", "analyst_organ", "temporal_memory", "reason", "plan",
         "web_offer", "stock", "askback", "definition",
         "conversation", "assistant", "heard", "decline", "records",
         "input",        # next after records: what records cannot use is read by the trained head
         "learn", "memory", "schedule", "figure")
ENGINE_PLAIN = ("vision", "write", "entries", "documents", "shell", "code", "document_commands", "summarize", "research", "followup", "find_file", "models_a", "models", "read_back", "route",
                "claim", "evidence", "explain", "web", "who")      # the last five: what nothing answered
_MODULES = (coding_move, referents, pre, compound, graph_organs, input_head, latex, plans, business, planner, conversation, assistant, memory, schedule, records, learn, write)
_ENGINE_MODULES = (documents, engine_lanes, web, vision)


def build(turn: Turn) -> list:
    found: dict = {}
    for module in _MODULES + _ENGINE_MODULES:
        found.update(module.moves(turn))
    if turn.plain:
        order = PLAIN + ENGINE_PLAIN
    elif turn.images:
        order = ("latex", "vision", "web")
    else:                               # a tool's result coming back
        order = ("planner", "latex", "models_a", "models", "route", "web")
    return [replace(found[name], last=name in LAST) for name in order]      # a name no module builds is a wiring fault
