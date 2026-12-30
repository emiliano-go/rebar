"""The reply in voice C: fixed, varied sentences around quoted source text.

    respond(question, docs, names, reader, ranker, verifier) -> (text, status)

Everything factual is a slice of a source, or arithmetic shown in full over such slices.
"""
from __future__ import annotations

import re

from core_py.voice_lines import say
from organ.grounded.choose import chooser
from organ.grounded.compute import compute
from organ.grounded.decision import (
    Citation,
    DerivedEvidence,
    DeterministicChecks,
    finalize,
)
from organ.grounded.quote import answer, spans


_REFERS = re.compile(r"(It|He|She|They|There|This|That|Its|His|Her|Their)\b")
from organ.grounded.evidence import missing_anchors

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


def _quoted(docs: list[str], lines: list[tuple[int, str]], names: list[str], r: dict, lang: str,
            direct: set[tuple[int, str]] | None = None,
            evidence_out: list[Citation] | None = None) -> str:
    direct = direct or set()
    out = []
    for n in dict.fromkeys(n for n, _ in lines):
        items = []
        pending = []
        for m, text in lines:
            if m != n:
                continue
            if (n, text) in direct:
                if pending:
                    items.extend(with_referent(docs[n], pending, n))
                    pending = []
                items.append(text)
            else:
                pending.append(text)
        if pending:
            items.extend(with_referent(docs[n], pending, n))
        for text in items:
            if evidence_out is not None:
                source = docs[n]
                start = source.find(text)
                if start >= 0:
                    evidence_out.append(
                        Citation(str(n), start, start + len(text), text))
            line = say(r, "grounded.quote", lang=lang, source=names[n], text=text)
            out.append(line[:1].upper() + line[1:])
    return "\n".join(out)


def _heading_above(doc: str, start: int) -> str:
    """The nearest markdown heading line above a position in a document, or ""."""
    heading = ""
    for line in doc[:start].splitlines():
        if line.lstrip().startswith("#"):
            heading = line.lstrip().lstrip("#").strip()
    return heading


def missing_subject(question: str, body: str, docs: list[str], names: list[str],
                    evidence: list) -> list[str]:
    """Question anchors that stand in neither the quoted lines nor the title of their source or the
    heading above each quoted line: a name the document states by its structure still names it."""
    context = [body]
    for cite in evidence:
        n = int(cite.document_id)
        if n < len(names):
            context.append(names[n])
        context.append(_heading_above(docs[n], cite.start))
    return missing_anchors(question, "\n".join(context))


def respond(question: str, docs: list[str], names: list[str], reader, ranker, verifier, lang: str = "en", lead: bool = True, why: dict | None = None):
    r = {"ask": question}
    # keyed by position: titles repeat (sentences of one page, chunks of one file)
    sources = {str(n): doc for n, doc in enumerate(docs)}
    why = {} if why is None else why
    done = compute(question, docs)
    if done:
        why["stage"] = "computed"
        expression, result, lines = done
        head = say(r, "grounded.sum", lang=lang, expression=expression, result=str(result))
        evidence: list[Citation] = []
        body = _quoted(docs, lines, names, r, lang, evidence_out=evidence)
        decision = finalize(
            answer=str(result),
            evidence=tuple(evidence),
            derived_evidence=(DerivedEvidence("compute", (str(expression),), str(result)),),
            checks=DeterministicChecks(
                evidence_visible=bool(evidence),
                quote_valid=len(evidence) == len(lines),
                answer_in_quote=True,
            ),
            sources=sources,
        )
        if not decision.supported:
            why.update(stage="finalize", veto=str(decision))
            return say(r, "grounded.none", lang=lang), "declined"
        return f"{head}\n\n{body}", "computed"
    pool = spans(docs)
    lines = answer(question, docs, chooser(docs, pool, reader, ranker, verifier, why=why)) if pool else []
    if not lines:
        why["stage"] = "selection" if pool else "no_sentences"
        key = "grounded.none" if pool else "grounded.empty"
        return say(r, key, lang=lang), "declined"
    evidence = []
    body = _quoted(docs, lines, names, r, lang, evidence_out=evidence)
    decision = finalize(
        answer=evidence[0].quote if evidence else "",
        evidence=tuple(evidence),
        checks=DeterministicChecks(
            evidence_visible=bool(evidence),
            quote_valid=bool(evidence),
            answer_in_quote=bool(evidence),
        ),
        sources=sources,
    )
    if not decision.supported:
        why.update(stage="finalize", veto=str(decision))
        return say(r, "grounded.none", lang=lang), "declined"
    # a quote about something else is no answer: what the question names must stand in the
    # quoted lines or in their source's title
    absent = missing_subject(question, body, docs, names, evidence)
    if absent:
        why.update(stage="subject", missing=absent, quoted=body)
        return say(r, "grounded.none", lang=lang), "declined"
    why["stage"] = "quoted"
    if not lead:   # the caller already introduces the answer
        return body, "quoted"
    return f"{say(r, 'grounded.lead', lang=lang)}\n\n{body}", "quoted"
