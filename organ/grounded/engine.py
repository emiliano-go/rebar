"""Document questions inside the engine: the retrieved passages go through the quoting loop."""
from __future__ import annotations

import re
from functools import lru_cache

from organ.grounded.reply import respond


_ANCHOR = re.compile(r"""["“']([^"”']{2,60})["”']|\b([A-Za-z]+(?:_[A-Za-z0-9]+)+|[a-z]+[A-Z]\w*|[A-Za-z]*\d[\w-]*|[A-ZÀ-Ý][\wÀ-ÿ-]+)""")
_OPENERS = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are", "was", "were", "do",
            "does", "did", "can", "could", "will", "would", "should", "the", "a", "an", "tell", "list", "show", "give",
            "qué", "cuál", "quién", "cuándo", "dónde", "cómo", "cuánto", "cuánta", "cuántos", "cuántas", "el", "la"}


def anchors(question: str) -> str:
    """The names, codes and quoted words of a question: what tells one passage from a thousand
    alike. Ranked with the common words around them, they are drowned."""
    found = [a or b for a, b in _ANCHOR.findall(question)]
    return " ".join(dict.fromkeys(w for w in found if w.lower() not in _OPENERS))


def retrieve(question: str, search, k: int = 8, concept=None) -> list:
    """`search(query, k)` for the question, and again for its anchors; anchored hits first.

    With `concept(query, k)` (organ/grounded/concept.py: nearest neighbours of the meaning), the
    two channels are merged by reciprocal rank fusion: a passage ranked well by either one is kept.
    """
    names = anchors(question)
    spans = (search(names, k // 2) if names else []) + search(question, k)
    if concept is None:
        return list({text: (text, name) for text, name in spans}.values())
    fused: dict = {}
    for ranked in (list(dict.fromkeys(spans)), list(dict.fromkeys(concept(question, k)))):
        for rank, pair in enumerate(ranked):
            fused[pair] = fused.get(pair, 0.0) + 1.0 / (60 + rank + 1)
    return [pair for pair, _ in sorted(fused.items(), key=lambda kv: -kv[1])][:2 * k]


@lru_cache(maxsize=1)
def _models():
    from model.rust_encoder import MODELS, Ranker, Reader
    from organ.grounded.choose import VERIFIER
    return Reader(MODELS / "reader"), Ranker(MODELS / "ranker"), Ranker(VERIFIER)


def from_spans(question: str, spans: list[tuple[str, str]], lang: str = "en") -> dict:
    """`spans` is the retriever's [(section text with a "### name" header, file name)].
    The result is the docs tool's answer shape; "abstain" when no sentence states it."""
    docs, names = [], []
    for text, name in spans:
        body = text.split("\n", 1)[1] if text.startswith("###") and "\n" in text else text
        if body.strip():
            docs.append(body)
            names.append(name)
    reply, status = respond(question, docs, names, *_models(), lang=lang, lead=False) if docs else ("", "declined")
    used = [(d, n) for d, n in zip(docs, names) if n in reply or n[:1].upper() + n[1:] in reply]
    out = {"tool": "docs", "action": "query", "grounded": status, "value": reply}
    if status == "declined":
        return out | {"status": "abstain"}
    return out | {"status": "done", "source": ", ".join(n for _, n in used), "source_text": used[0][0] if used else "",
                  "evidence": [{"text": d, "file": n} for d, n in used]}


def _decline(question: str, lang: str) -> dict:
    from core_py.voice_lines import say
    return {"tool": "docs", "action": "query", "grounded": "declined", "status": "abstain",
            "value": say({"ask": question}, "grounded.none", lang=lang)}


def answer_question(question: str, search, concept=None, lang: str = "en") -> dict:
    """The document answer for a question: the loop for the shapes it plans, else one retrieval
    and the single-question path (from_spans). Every hop is a verbatim, accepted source sentence."""
    from core_py.voice_lines import say
    from organ.grounded import loop
    p = loop.plan(question)
    if p is None:
        return from_spans(question, retrieve(question, search, concept=concept), lang=lang)
    retrieve_ = lambda q: retrieve(q, search, concept=concept)   # noqa: E731
    value, status, found = loop.run(question, p, retrieve_, _models(), lang=lang)
    if status != "done" or not found:
        return _decline(question, lang)
    r = {"ask": question}
    if p.kind == "table":
        head = None
    elif p.kind == "compare":
        word = "more expensive" if p.parts["more"] else "cheaper"
        head = (f"{value} is the {word} one: {found[0].value} against {found[1].value}.")
    else:
        head = say(r, "grounded.lead", lang=lang)
    quoted = [say(r, "grounded.quote", lang=lang, source=f.name, text=f.text) for f in found]
    quoted = [q[:1].upper() + q[1:] for q in quoted]
    text = "\n".join(quoted)
    reply = f"{head}\n\n{text}" if head else text
    if p.kind == "table":
        reply = text
    out = {"tool": "docs", "action": "query", "grounded": "done", "value": reply, "status": "done",
           "source": ", ".join(dict.fromkeys(f.name for f in found)),
           "source_text": found[-1].doc, "evidence": [{"text": f.doc, "file": f.name} for f in found]}
    if p.kind == "table":
        out["cell"] = found[1].value
    if p.kind == "compare":
        out["winner"] = value
    return out
