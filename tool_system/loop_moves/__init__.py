"""One module per job of the big loop. This file only says which take part and in what order."""
from __future__ import annotations

from . import (assistant, business, compound, conversation, documents, engine_lanes, input_head, latex, learn, memory, planner, plans,
               records, schedule, vision, web)
from .base import Turn

# cheapest and surest first
PLAIN = ("compound", "confirm", "latex", "linked", "business", "planner", "math", "reason", "plan", "conversation", "assistant", "records", "learn", "memory",
         "schedule", "input", "figure")
ENGINE_PLAIN = ("documents", "shell", "code", "document_commands", "summarize", "research", "followup", "models", "route", "engine",
                "claim", "evidence", "explain", "web", "who")      # the last five: what nothing answered
_MODULES = (compound, input_head, latex, plans, business, planner, conversation, assistant, memory, schedule, records, learn)
_ENGINE_MODULES = (documents, engine_lanes, web, vision)


def build(turn: Turn) -> list:
    found: dict = {}
    for module in _MODULES + (_ENGINE_MODULES if turn.engine is not None else ()):
        found.update(module.moves(turn))
    if turn.plain:
        order = PLAIN + (ENGINE_PLAIN if turn.engine is not None else ())
    elif turn.images:
        order = ("latex", "vision", "web")
    else:                               # a tool's result coming back
        order = ("planner", "latex", "engine", "web")
    return [found[name] for name in order if name in found]
