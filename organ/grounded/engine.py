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


def retrieve(question: str, search, k: int = 8) -> list:
    """`search(query, k)` for the question, and again for its anchors; anchored hits first."""
    names = anchors(question)
    spans = (search(names, k // 2) if names else []) + search(question, k)
    return list({text: (text, name) for text, name in spans}.values())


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
