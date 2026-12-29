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


def _rrf(groups, k: int) -> list:
    fused: dict = {}
    for ranked in groups:
        for rank, pair in enumerate(dict.fromkeys(ranked)):
            fused[pair] = fused.get(pair, 0.0) + 1.0 / (60 + rank + 1)
    return [pair for pair, _ in sorted(fused.items(), key=lambda kv: -kv[1])][:2 * k]


def retrieve(question: str, search, k: int = 8, concept=None, expand=None) -> list:
    """`search(query, k)` for the question, and again for its anchors; anchored hits first.

    With `concept(query, k)` (organ/grounded/concept.py: nearest neighbours of the meaning), the
    channels are merged by reciprocal rank fusion: a passage ranked well by either one is kept.
    `expand(question)` may return extra queries from a learned rewriter; every distinct query is
    searched and fused by the same rule instead of adding a second answer path.
    """
    names = anchors(question)
    extra = []
    if expand is not None:
        for item in expand(question) or ():
            query = str(item).strip()
            if query and query not in (question, names) and query not in extra:
                extra.append(query)
    if concept is None and not extra:
        spans = (search(names, k // 2) if names else []) + search(question, k)
        return list({text: (text, name) for text, name in spans}.values())
    groups = []
    if names:
        groups.append(search(names, k // 2))
    groups.append(search(question, k))
    for query in extra:
        groups.append(search(query, k))
    if concept is not None:
        groups.append(concept(question, k))
    return _rrf(groups, k)


@lru_cache(maxsize=1)
def _models():
    from model.rust_encoder import MODELS, Ranker, Reader, shared
    from organ.grounded.choose import VERIFIER
    return shared(Reader, MODELS / "reader"), shared(Ranker, MODELS / "ranker"), shared(Ranker, VERIFIER)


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


def answer_question(question: str, search, concept=None, lang: str = "en", expand=None) -> dict:
    """The document answer for a question: retrieve by words and by meaning, then quote.
    REBAR_LOOP=1 enables the looped document graph (organ/grounded/loop.py); default is one pass."""
    import os
    if os.environ.get("REBAR_LOOP", "0") == "1":
        from organ.grounded.loop import docs_answer
        return docs_answer(question, lambda q: retrieve(q, search, concept=concept), _models(), lang=lang)
    return from_spans(question, retrieve(question, search, concept=concept, expand=expand), lang=lang)
