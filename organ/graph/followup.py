"""A question with a description inside it is two questions. Code only.

    decompose("How tall is the tower that Gustave Eiffel built?")
    -> ("Which tower is the one that Gustave Eiffel built?", "How tall is {value}?")

The big loop asks this when nothing answered the question whole: the inner question is answered
first, its value (a span of a quoted sentence) takes the description's place, and the outer
question is asked again. An inner question may hold a description of its own.
"""
from __future__ import annotations

import re

_DESCRIPTION = re.compile(
    r"\bthe (?P<noun>(?!one\b|same\b|way\b|time\b|thing\b)[^\W\d][\w-]*(?: [^\W\d][\w-]*)?) "
    r"(?P<rel>that|which|who|whom|where|whose) "
    # "that Ana Ruiz is the captain of": after a bare subject, the verb is still the clause's
    r"(?P<clause>(?:(?-i:(?:[A-Z][\w'-]* )+|(?:I|he|she|we|they|you|(?:my|his|her|their|our) \w+) )"
    r"(?:is|are|was|were|has|have|had|did|does|do) )?"
    r"[^?,;]+?)"
    # the main sentence resumes at a verb that is not the clause's own passive ("was born")
    r"(?=[?,;]|$| (?:is|are|was|were|has|have|had|did|does|do|cost|costs)\b(?! (?:born|\w+ed|\w+en)\b))",
    re.IGNORECASE)

# "the captain of the Blue Heron", "Ana Ruiz's ship": a description hung on a name. The noun is
# written small ("the Tower of London" is itself a name), and the thing it hangs on is a name.
_NAME = r"(?:[A-Z][\w-]*(?: (?:[A-Z][\w-]*|\d+))*)"
# What it hangs on may say its kind ("the film ...") and a title may carry its year, which ends it.
_OF_NAME = re.compile(r"\b[Tt]he (?P<noun>[a-z][\w-]*(?: [a-z][\w-]*)?) of "
                      r"(?P<owner>(?:[Tt]he (?:[a-z][\w-]* )?)?(?:(?-i:[A-Z0-9])[^?()]*? \(\d{4}\)|%s(?!['\w])))" % _NAME)
_OWNED = re.compile(r"\b(?P<owner>%s)['\u2019]s (?P<noun>[a-z][\w-]*(?: [a-z][\w-]*)?)(?=[?,;]| (?:is|are|was|were|born|weigh)\b|$)" % _NAME)


def _owned(text: str) -> tuple[str, str] | None:
    found = list(_OF_NAME.finditer(text)) or list(_OWNED.finditer(text))
    if not found:
        return None
    m = found[-1]
    outer = text[:m.start()] + "{value}" + text[m.end():]
    if len(re.findall(r"\w+", outer.replace("{value}", ""))) < 3:   # "What is the X of Y?" already is the inner one
        return None
    return "What is the %s of %s?" % (m["noun"], m["owner"]), outer


def decompose(question: str) -> tuple[str, str] | None:
    """(inner question, outer question with {value}), or None when there is nothing inside."""
    text = question.strip()
    if not text.endswith("?"):
        return None
    found = list(_DESCRIPTION.finditer(text))
    if not found:
        return _owned(text)
    m = found[-1]                               # the innermost description comes last
    if len(m["clause"].split()) < 2:
        return None
    inner = "Which %s is the one %s %s?" % (m["noun"], m["rel"].lower(), m["clause"].strip())
    outer = (text[:m.start()] + "{value}" + text[m.end():]).replace("{value}?", "{value}?")
    if len(re.findall(r"\w+", outer)) < 3:      # "What is the X that ...?" is the inner question
        return None
    return inner, outer
