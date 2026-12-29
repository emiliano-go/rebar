"""Answers that cannot invent: the model picks numbered source sentences, code writes the reply.

`accept` is the twin of `RebarQuote.accept` in proofs/RebarGroundedQuote.lean. Nothing the model
returns is ever shown: only slices of the sources that pass `accept`.
"""
from __future__ import annotations

import re
from typing import Callable, NamedTuple

ENDS, GAPS = ".!?", " \n"
MAX_PICKS = 3
# a full stop after one of these does not end a sentence (a quality guard, outside the proof)
_ABBREVIATION = re.compile(r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|St|Sr|Jr|vs|etc|No|Fig|approx|e\.g|i\.e)|\b[A-Z])\.$")


class Span(NamedTuple):
    src: int
    start: int
    length: int


def accept(source: str, start: int, length: int) -> bool:
    end = start + length
    if not (start >= 0 and length > 0 and end <= len(source)):
        return False
    before, quote, after = source[:start], source[start:end], source[end:]
    if before:
        if before[-1] == " ":
            rest = before[:-1].rstrip(" ")
            if rest and rest[-1] not in ENDS + "\n":
                return False
        elif before[-1] != "\n":
            return False
    if after and after[0] != "\n":
        return after[0] in GAPS and quote[-1] in ENDS
    return True


def spans(sources: list[str]) -> list[Span]:
    """Candidate sentences. Only accepted spans are offered."""
    out = []
    for n, source in enumerate(sources):
        start = 0
        line_start = 0
        for i, char in enumerate(source + "\n"):
            if char == "\n":
                # A soft line wrap inside a paragraph is one sentence. A blank line or a
                # markdown heading starts a new unit; punctuation ends are handled below.
                next_char = source[i + 1] if i + 1 < len(source) else ""
                line = source[line_start:i]
                boundary = next_char in ("", "\n") or next_char == "#" or line.startswith("#")
            else:
                boundary = (char in ENDS and (i + 1 >= len(source) or source[i + 1] in GAPS)
                            and not _ABBREVIATION.search(source[start:i + 1]))
            if not boundary:
                continue
            end = i if char == "\n" else i + 1
            while start < end and source[start] in " \n":
                start += 1
            if (source[line_start:i].lstrip().startswith("#")
                    or source[start:end].lstrip().startswith("#")):
                start = i + 1
                if char == "\n":
                    line_start = i + 1
                continue
            if accept(source, start, end - start):
                out.append(Span(n, start, end - start))
            start = i + 1
            if char == "\n":
                line_start = i + 1
    return out


def reply(sources: list[str], pool: list[Span], picks: list[int]) -> list[tuple[int, str]]:
    """(source number, quoted sentence) for every accepted pick. Empty means: not found."""
    out: list[tuple[int, str]] = []
    for i in picks:
        if not 0 <= i < len(pool):
            continue
        span = pool[i]
        if 0 <= span.src < len(sources) and accept(sources[span.src], span.start, span.length):
            line = (span.src, sources[span.src][span.start:span.start + span.length])
            if line not in out:
                out.append(line)
    return out[:MAX_PICKS]


def _covers(question: str, text: str) -> set[str]:
    """Which words of the question a sentence uses, compared by their first five letters."""
    return _words(question) & _words(text)


def _words(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"\w+", text.lower()) if len(w) > 2}


def distinct(question: str, lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Drop a line another source makes redundant.

    Redundant: it uses strictly fewer of the question's words (it goes off the question), or
    every word it has is in the other line. Two sources that cover the question equally but
    say different things are both kept, as they may disagree. Lines of one source are never
    compared: one reads as the context of the other.
    """
    asked = [_covers(question, text) for _, text in lines]
    said = [_words(text) for _, text in lines]
    kept = []
    for i, (source, _) in enumerate(lines):
        others = [k for k, (other, _) in enumerate(lines) if other != source]
        if any(asked[i] < asked[k] or said[i] < said[k] or (said[i] == said[k] and k < i)
               for k in others):
            continue
        kept.append(lines[i])
    return kept


def grammar(count: int) -> str:
    """The only strings the selector can produce: NONE, or up to MAX_PICKS numbers below count."""
    ids = " | ".join(f'"{i}"' for i in range(count))
    more = ' ("," id)?' * (MAX_PICKS - 1)
    return f'root ::= "NONE" | id{more}\nid ::= {ids}\n'


def answer(question: str, sources: list[str], select: Callable[[str, str, str], str]) -> list[tuple[int, str]]:
    """`select(question, numbered sentences, grammar)` is the model. It can only return numbers."""
    pool = spans(sources)
    if not pool:
        return []
    listing = "\n".join(f"{i}. {sources[s.src][s.start:s.start + s.length]}" for i, s in enumerate(pool))
    said = select(question, listing, grammar(len(pool)))
    return distinct(question, reply(sources, pool, [int(x) for x in re.findall(r"\d+", said)]))
