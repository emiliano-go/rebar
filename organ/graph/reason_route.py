"""The input head with the reasoner and the math organ.

Fixed patterns answer what they read exactly. For any other wording the input head picks the
operation and copies the words for its slots, and code checks and runs it. The head never writes
the answer and never changes a record.
"""
from __future__ import annotations

import datetime
from collections.abc import Callable, Sequence

from organ.graph.operations import OPS
from organ.internal import math_operators, math_organ, steps, think

FLOOR = 0.3  # below this the head has no reading
TRIES = 2  # operations tried when the first does not fit
Head = Callable[[str], list[tuple[str, float, dict[str, str]]]]


def operation_tools():
    from organ.graph.understand import Tool
    return [Tool(op.name, op.description, dict(op.slots), ("run",)) for op in OPS.values()]


def head_from(model) -> Head:
    """`model` has `scores` and `spans`: the Rust head, or the torch one in tests."""
    from organ.graph import understand as u

    tools = operation_tools()
    options = [None, *tools]

    def read(text: str):
        probs = u._softmax(model.scores([text] * len(options), [u.tool_text(t) for t in options]))
        if int(probs.argmax()) == 0:
            return []
        out = []
        for at in probs.argsort()[::-1].tolist()[:TRIES + 1]:
            tool = options[at]
            if tool is None or float(probs[at]) < FLOOR or len(out) == TRIES:
                continue
            names = list(tool.fields)
            start, end, offsets, _ = model.spans(
                [u.slot_text(tool.name, n, tool.fields[n]) for n in names], [text] * len(names))
            values = {}
            for i, name in enumerate(names):
                a = int(start[i].argmax())
                if a == 0:
                    continue
                b = a + int(end[i][a:a + 16].argmax())
                values[name] = text[int(offsets[i][a][0]):int(offsets[i][b][1])]
            out.append((tool.name, float(probs[at]), values))
        return out

    return read


def answer(question: str, statements: Sequence, rows: Callable[[str], list[dict]],
           today: datetime.date, head: Head | None = None, last=None):
    """(steps.Ran or None, (operation, slots) the head picked or None). `last` is the math
    problem of the previous turn, so a follow-up such as "and what about 20 percent?" reuses it."""
    solved = math_organ.solve(question, last)
    if solved is not None and solved.status == "done":
        money = next((n.money for n in math_organ._numbers(question) if n.money), "")
        value = steps._value(solved, 1 if isinstance(solved.problem, math_organ.AddTax) else 0)
        return steps.Ran(solved.text, "done", value, money, solved.steps), None
    thought = think.solve(question, statements, today)
    if thought is not None and thought.status == "done":
        return steps.Ran(thought.text, "done"), None
    missing = steps.Ran((solved or thought).text, "missing") if (solved or thought) else None
    if head is None or math_organ._WRITES.match(question):
        return missing, None

    def read(phrase: str):
        got = head(phrase)
        return (got[0][0], got[0][2]) if got else None

    world = steps.World(statements=statements, rows=rows, today=today, read=read)
    picked = None
    for name, _, slots in head(question):
        picked = picked or (name, slots)
        ran = steps.run(name, slots, world, question)
        if ran is not None and ran.status == "done":
            return ran, (name, slots)
        missing = missing or ran
    for name, slots in _named_pair(question):  # the head's pick did not fit the words
        ran = steps.run(name, slots, world, question)
        if ran is not None and ran.status == "done":
            return ran, (name, slots)
    return missing, picked


def _named_pair(question: str) -> list[tuple[str, dict[str, str]]]:
    """The one plain operation the words name, on the question's two numbers. Only when the
    question has exactly two numbers and names exactly one operation."""
    names = [n for n in math_operators.named(question) if n in math_operators.PLAIN]
    found = math_organ._numbers(question.lower())
    if len(found) != 2 or len(names) != 1:
        return []
    a, b = (question[n.start:n.end] for n in found)
    return [(names[0], {"a": a, "b": b})]
