"""Deterministic P1 primitives for long-document answers.

Chunker + BM25 retrieval + heading outline + complexity/length router.  These
are deliberately deterministic and CPU-free: they feed the central composer
(section packets) without calling a model.  MiniLM reranking can be layered on
top later without changing the interfaces.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Sequence


def tokenize(text: Any) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def chunk_document(doc_id: str, text: str, target_words: int = 150,
                   ref_prefix: str = "") -> List[Dict[str, Any]]:
    """Split markdown-ish text into stable chunks with heading-based refs."""
    source = str(text or "")
    parts = re.split(r"(?m)^(#{1,4})\s+(.+?)\s*$", source)
    sections: List[tuple] = []
    if len(parts) > 1:
        if parts[0].strip():
            sections.append(("Overview", parts[0].strip()))
        for i in range(1, len(parts) - 1, 3):
            sections.append((parts[i + 1].strip(), parts[i + 2].strip()))
    else:
        sections.append(("", source.strip()))
    out: List[Dict[str, Any]] = []
    for heading, body in sections:
        words = body.split()
        if not words:
            continue
        for start in range(0, len(words), max(20, int(target_words))):
            chunk_words = words[start:start + max(20, int(target_words))]
            ref = "%s%s" % (ref_prefix, ("§%s " % heading) if heading else "")
            ref = ref.strip()
            out.append({
                "id": "%s#%d" % (doc_id, len(out) + 1),
                "doc_id": doc_id,
                "heading": heading,
                "text": " ".join(chunk_words),
                "ref": ref or str(doc_id),
            })
    return out


def bm25_rank(query: str, chunks: Sequence[Dict[str, Any]],
              top_k: int = 5, k1: float = 1.5, b: float = 0.75
              ) -> List[tuple]:
    """Return [(score, chunk), ...] sorted best first."""
    q_tokens = tokenize(query)
    if not q_tokens or not chunks:
        return []
    docs = [tokenize("%s %s" % (c.get("heading", ""), c.get("text", "")))
            for c in chunks]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n)
    df: Dict[str, int] = {}
    for d in docs:
        for term in set(d):
            df[term] = df.get(term, 0) + 1
    scored = []
    for chunk, d in zip(chunks, docs):
        tf: Dict[str, int] = {}
        for term in d:
            tf[term] = tf.get(term, 0) + 1
        score = 0.0
        dl = len(d)
        for term in q_tokens:
            if term not in tf:
                continue
            idf = math.log(1.0 + (n - df.get(term, 0) + 0.5) /
                           (df.get(term, 0) + 0.5))
            denom = tf[term] + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            score += idf * (tf[term] * (k1 + 1.0)) / denom
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: (-item[0], str(item[1].get("id", ""))))
    return scored[:max(1, int(top_k))]


def outline_from_chunks(query: str, chunks: Sequence[Dict[str, Any]],
                        max_sections: int = 5) -> List[Dict[str, Any]]:
    """Deterministic heading outline ordered by best BM25 chunk score."""
    by_heading: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for chunk in chunks:
        heading = str(chunk.get("heading") or "").strip() or "Overview"
        if heading not in by_heading:
            by_heading[heading] = []
            order.append(heading)
        by_heading[heading].append(chunk)
    ranked = bm25_rank(query, chunks, top_k=max(1, len(chunks)))
    heading_score: Dict[str, float] = {}
    for score, chunk in ranked:
        heading = str(chunk.get("heading") or "").strip() or "Overview"
        heading_score[heading] = max(heading_score.get(heading, 0.0), score)
    headings = sorted(order, key=lambda h: (-heading_score.get(h, 0.0),
                                            order.index(h)))
    return [{"topic": h, "chunk_ids": [c["id"] for c in by_heading[h]]}
            for h in headings[:max(1, int(max_sections))]]


_COMPLEX_CUES = re.compile(
    r"\b(compare|contrast|difference|differences|explain|why|how|analy[sz]e|"
    r"evaluate|assess|discuss|impact|implications?|relationship|summari[sz]e|"
    r"outline|pros and cons|risks?|challenges?|both|between|versus|vs\.?)\b",
    re.I,
)
_CAP_RE = re.compile(r"\b[A-Z][A-Za-z0-9]+\b")
_STOP = {
    "What", "Which", "When", "Where", "Who", "Why", "How", "Is", "Are", "Was",
    "Were", "Do", "Does", "Did", "Can", "Could", "Should", "The", "A", "An",
}


def complexity_route(question: str, organ: str = "web",
                     evidence: Sequence[Dict[str, Any]] = (),
                     headings: Sequence[str] = ()) -> Dict[str, Any]:
    """Choose short vs sectioned answer and a word/section budget pre-generation."""
    q = str(question or "")
    words = tokenize(q)
    cues = bool(_COMPLEX_CUES.search(q))
    entities = [w for w in _CAP_RE.findall(q) if w not in _STOP]
    spread = len({str(ev.get("url") or ev.get("title") or "")
                  for ev in evidence if str(ev.get("url") or ev.get("title") or "")})
    score = 0
    reasons: List[str] = []
    if str(organ).lower() in ("document", "archive", "memory"):
        score += 2
        reasons.append("document-organ")
    if cues:
        score += 2
        reasons.append("analytical-cue")
    if len(words) >= 10:
        score += 1
        reasons.append("long-question")
    if spread >= 2:
        score += 1
        reasons.append("multi-source")
    if len(entities) >= 2:
        score += 1
        reasons.append("multi-entity")
    if len(headings) >= 3:
        score += 1
        reasons.append("multi-section-source")
    if score >= 2:
        sections = max(2, min(5, 2 + (score - 2) // 2))
        return {"mode": "sectioned", "sections": sections,
                "length": "long" if sections >= 3 else "medium",
                "word_budget": 500 if sections >= 3 else 250,
                "score": score, "reasons": reasons}
    return {"mode": "short", "sections": 1, "length": "short",
            "word_budget": 120, "score": score, "reasons": reasons}


__all__ = [
    "bm25_rank", "chunk_document", "complexity_route",
    "outline_from_chunks", "tokenize",
]
