"""The reply in voice C: fixed, varied sentences around quoted source text.

    respond(question, docs, names, reader, ranker, verifier) -> (text, status)

Everything factual is a slice of a source, or arithmetic shown in full over such slices.
"""
from __future__ import annotations

import re

from core_py.voice_lines import say
from organ.grounded.choose import chooser
from organ.grounded.compute import compute
from organ.grounded.quote import answer, spans


_REFERS = re.compile(r"(It|He|She|They|There|This|That|Its|His|Her|Their)\b")


def with_referent(doc: str, sentences: list[str], doc_number: int) -> list[str]:
    """A sentence that starts by referring back is quoted with what it refers to: one unbroken
    slice of the source, from the last sentence that does not."""
    pool = [s for s in spans([doc])]
    out = []
    for sentence in sentences:
        i = next(i for i, s in enumerate(pool) if doc[s.start:s.start + s.length] == sentence)
        j = i
        while j > 0 and _REFERS.match(doc[pool[j].start:]):
            j -= 1
        text = doc[pool[j].start:pool[i].start + pool[i].length]
        if not any(text in earlier for earlier in out):
            out = [earlier for earlier in out if earlier not in text] + [text]
    return out


def _quoted(docs: list[str], lines: list[tuple[int, str]], names: list[str], r: dict, lang: str) -> str:
    out = []
    for n in dict.fromkeys(n for n, _ in lines):
        for text in with_referent(docs[n], [s for m, s in lines if m == n], n):
            line = say(r, "grounded.quote", lang=lang, source=names[n], text=text)
            out.append(line[:1].upper() + line[1:])
    return "\n".join(out)


def respond(question: str, docs: list[str], names: list[str], reader, ranker, verifier, lang: str = "en", lead: bool = True):
    r = {"ask": question}
    done = compute(question, docs)
    if done:
        expression, result, lines = done
        head = say(r, "grounded.sum", lang=lang, expression=expression, result=str(result))
        return f"{head}\n\n{_quoted(docs, lines, names, r, lang)}", "computed"
    pool = spans(docs)
    lines = answer(question, docs, chooser(docs, pool, reader, ranker, verifier)) if pool else []
    if not lines:
        key = "grounded.none" if pool else "grounded.empty"
        return say(r, key, lang=lang), "declined"
    body = _quoted(docs, lines, names, r, lang)
    if not lead:   # the caller already introduces the answer
        return body, "quoted"
    return f"{say(r, 'grounded.lead', lang=lang)}\n\n{body}", "quoted"
