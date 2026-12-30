"""What a message means beyond which store it is about, chosen by the input head: it ranks a
description of each meaning against the words, the way it ranks stores. No phrase is listed
anywhere; a new meaning is a new description and examples of it.
"""
from __future__ import annotations

from organ.graph import when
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
# how many of the saved entries a change or removal is meant for
REACH = {
    "one": "means one particular entry",
    "some": "means every entry of a certain kind, day, person or place, but not the rest",
    "all": "means every entry there is, with none left out",
}
# how a sentence is put together: what a stated part says about the thing it belongs to
ROLE = {
    "paid": "is the money given, owed or earned for it",
    "many": "is how many of it there are",
    "when": "is the day or time it happens, happened or is due",
    "long": "is how long it takes or lasts",
    "who": "is a person it is with, for or from",
    "where": "is the place it is at or goes to",
    "mark": "is a code, number or name that identifies it",
}
# and how that thing stands
STATUS = {
    "happened": "has already happened or been done",
    "planned": "is arranged and still to come",
    "needed": "is wanted or needed and nobody has got it or done it yet",
    "holds": "is simply how things are now",
}
# what a message does with the steps already done in this chat (chat_graph.line writes each one)
NEXT = {
    "new": "starts something of its own that needs none of the earlier steps",
    "more": "asks for something else about what an earlier step was about",
    "change": "wants a detail of an earlier entry to be different, or wants it marked as done",
    "undo": "wants what an earlier step saved to be taken away again",
    "again": "wants the same as an earlier step, for another thing",
    "work": "wants a figure worked out or things compared, from the numbers in earlier steps",
    "react": "only says something about it, and wants nothing done",
}
SETS = {"next": NEXT, "reply": REPLY, "figure": FIGURE, "refer": REFER, "reach": REACH, "role": ROLE, "status": STATUS, **when.SETS}


def words(text: str, before: str = "") -> str:
    """The text the head reads: the message, with what the assistant said just before it."""
    return "assistant: %s person: %s" % (before, text) if before else text


def after(text: str, steps: list[str]) -> str:
    """The text the head reads when earlier steps count: what was done, never what was replied."""
    return "done: %s person: %s" % (" | ".join(steps), text) if steps else text


def from_step(step: str) -> str:
    """Said of the earlier step a message goes on from."""
    return "goes on from: " + step


def about(part: str, text: str) -> str:
    """The text the head reads when it is asked about one part of a message."""
    return '"%s" in: %s' % (part, text)


def first() -> str:
    """The questions that walk through a message: its first thing, then the one after each."""
    return "the first thing this message tells about"


def following(thing: str) -> str:
    return 'the next thing this message tells about after "%s"' % thing


def said_of(thing: str, role: str) -> str:
    """The question whose answer is the part that has this role for this thing."""
    return 'of "%s": what %s' % (thing, ROLE[role])


def link(part: str) -> str:
    """The question whose answer, marked in the message, is the thing `part` belongs to."""
    return 'the thing that "%s" is said of' % part


def choose(model, which: str, text: str, before: str = "") -> tuple[str, float]:
    """(meaning, its chance) out of one set."""
    options = SETS[which]
    said = words(text, before)
    chances = _softmax(model.scores([said] * len(options), list(options.values())))
    best = int(chances.argmax())
    return list(options)[best], float(chances[best])
