"""What a message means beyond which store it is about, chosen by the input head: it ranks a
description of each meaning against the words, the way it ranks stores. No phrase is listed
anywhere; a new meaning is a new description and examples of it.
"""
from __future__ import annotations

from organ.graph.understand import _softmax

# what an answer to "shall I do this?" says
REPLY = {
    "agree": "says yes: do what was just proposed",
    "refuse": "says no: do not do it, leave things as they are",
    "adjust": "wants it done, but with a detail different from what was proposed",
    "other": "does not answer the question: it is about something else",
}
# which figure or view of the saved records is wanted
FIGURE = {
    "list": "wants to see or be told the saved entries themselves",
    "sum": "wants the amounts of the entries added up",
    "count": "wants to know how many entries there are",
    "average": "wants the typical or average amount for one entry",
    "highest": "wants the entry with the largest amount",
    "lowest": "wants the entry with the smallest amount",
    "difference": "wants to know by how much two entries or groups differ",
    "except": "wants the amounts added up with some entries left out",
    "yearly": "wants what a repeating amount comes to over a year",
    "share": "wants an amount split into equal parts",
    "until": "wants to know how long it is from now until a saved date",
    "lasts": "wants to know how long a saved thing takes, from its start to its end",
    "apart": "wants the time between two saved dates",
    "left": "wants to know what remains of an allowance or list, also after a change that is only imagined",
    "threshold": "asks whether the amounts are above or below a limit",
}
# how the thing it is about is given
REFER = {
    "named": "says which thing it is about",
    "last": "asks about or changes the thing just talked about, without saying what that thing is",
    "missing": "does not say which thing it is about, and nothing before tells",
}
SETS = {"reply": REPLY, "figure": FIGURE, "refer": REFER}


def words(text: str, before: str = "") -> str:
    """The text the head reads: the message, with what the assistant said just before it."""
    return "assistant: %s person: %s" % (before, text) if before else text


def choose(model, which: str, text: str, before: str = "") -> tuple[str, float]:
    """(meaning, its chance) out of one set."""
    options = SETS[which]
    said = words(text, before)
    chances = _softmax(model.scores([said] * len(options), list(options.values())))
    best = int(chances.argmax())
    return list(options)[best], float(chances[best])
