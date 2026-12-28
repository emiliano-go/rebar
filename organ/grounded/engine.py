"""Document questions inside the engine: the retrieved passages go through the quoting loop."""
from __future__ import annotations

from functools import lru_cache

from organ.grounded.reply import respond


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
