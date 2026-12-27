"""Composer handoff payload for the web organ.

The web runner keeps its BFCL-compatible ``answer`` and ``value`` fields, and
also publishes the structured material a centralized answer composer needs:
raw answer surface, candidate reader spans with scores and provenance, ranked
evidence chunks, format hint, and simple abstain/confidence signals.  Pure
data shaping; no BFCL rows or row-specific rules.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HANDOFF_BASE_CHUNKS = 16
HANDOFF_CHUNK_LIMIT = 48

_LEX_STOP = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "with",
    "by", "and", "or", "that", "this", "these", "those", "it", "its",
    "their", "his", "her", "as", "is", "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "what", "which", "who", "whom", "whose",
    "where", "when", "why", "how", "many", "much", "long", "old", "age",
    "years", "year", "according", "format", "your", "answer", "number",
    "months", "month", "name", "list", "all",
})
_WORD_RE = re.compile(r"[a-z0-9]+")


def _passage_row(p: Any, pid: str, rank: int, selected: bool) -> Dict[str, Any]:
    return {
        "id": pid,
        "rank": rank,
        "title": str(getattr(p, "title", "") or ""),
        "url": str(getattr(p, "url", "") or ""),
        "text": str(getattr(p, "text", "") or ""),
        "kind": str(getattr(p, "kind", "") or ""),
        "hop": int(getattr(p, "hop", 0) or 0),
        "selected": bool(selected),
    }


def _lex_terms(text: Any) -> List[str]:
    return [w for w in _WORD_RE.findall(str(text or "").lower())
            if len(w) > 1 and w not in _LEX_STOP]


def _ledger_keys(passages: Iterable[Any]) -> set:
    return {(str(getattr(p, "url", "") or ""),
             str(getattr(p, "text", "") or "")) for p in passages}


def lexical_order(pool: Sequence[Any], query: str,
                  exclude: Optional[set] = None,
                  limit: int = 0) -> List[Tuple[float, Any]]:
    """BM25-lite ordering of passage objects for ``query`` (general, no labels)."""
    terms = _lex_terms(query)
    if not terms:
        return []
    docs = []
    seen = set(exclude or ())
    for p in pool or ():
        if p is None:
            continue
        key = (str(getattr(p, "url", "") or ""),
               str(getattr(p, "text", "") or ""))
        if key in seen:
            continue
        seen.add(key)
        title = _lex_terms(getattr(p, "title", ""))
        text = _lex_terms(getattr(p, "text", ""))
        docs.append((Counter(title + text), len(title) + len(text), p))
    if not docs:
        return []
    n_docs = len(docs)
    df = Counter()
    for counts, _, _ in docs:
        for word in counts:
            df[word] += 1
    avg_len = sum(length for _, length, _ in docs) / max(1, n_docs)
    scored = []
    for counts, length, p in docs:
        score = 0.0
        for word in terms:
            freq = counts.get(word, 0)
            if not freq:
                continue
            idf = math.log(1.0 + (n_docs - df[word] + 0.5) / (df[word] + 0.5))
            score += idf * (freq * 2.2 / (
                freq + 1.2 * (0.25 + 0.75 * length / max(1.0, avg_len))))
        if score > 0.0:
            scored.append((score, p))
    scored.sort(key=lambda item: -item[0])
    return scored[:limit] if limit else scored


def build_chunks(ranked: Sequence[Any], support: Any = None,
                 limit: int = HANDOFF_CHUNK_LIMIT,
                 pool: Sequence[Any] = (),
                 query: str = "",
                 base_limit: int = HANDOFF_BASE_CHUNKS) -> List[Dict[str, Any]]:
    """Support + ranked passages first, then lexical pool chunks up to limit."""
    ordered: List[Any] = []
    origins: Dict[int, Tuple[str, Optional[float]]] = {}
    seen: set = set()

    def add(p: Any, front: bool = False) -> None:
        if p is None:
            return
        key = (str(getattr(p, "url", "") or ""),
               str(getattr(p, "text", "") or ""))
        if key in seen:
            return
        seen.add(key)
        if front:
            ordered.insert(0, p)
        else:
            ordered.append(p)

    add(support, front=True)
    base_cap = min(limit, max(0, int(base_limit)))
    for p in ranked or []:
        if len(ordered) >= base_cap:
            break
        add(p)
    for p in ordered:
        if support is not None and p is support:
            origins[id(p)] = ("support", None)
        else:
            origins[id(p)] = ("ranked", None)
    if pool and len(ordered) < limit:
        for score, p in lexical_order(
                pool, query, exclude=_ledger_keys(ordered),
                limit=max(0, limit - len(ordered))):
            ordered.append(p)
            seen.add((str(getattr(p, "url", "") or ""),
                      str(getattr(p, "text", "") or "")))
            origins[id(p)] = ("lexical", round(float(score), 4))
    out = []
    for i, p in enumerate(ordered[:limit], 1):
        selected = support is not None and p is support
        row = _passage_row(p, "P%d" % i, i, selected)
        origin, lex_score = origins.get(id(p), ("pool", None))
        row["origin"] = origin
        if lex_score is not None:
            row["lex_score"] = lex_score
        out.append(row)
    return out


def build_candidates(qa_candidates: Sequence[Dict[str, Any]],
                     selected_answer: str, selected_surface: str = "",
                     got: Optional[Dict[str, Any]] = None,
                     limit: int = 10) -> List[Dict[str, Any]]:
    """Reader candidate spans + the chosen answer, with provenance/scores."""
    rows: List[Dict[str, Any]] = []
    seen: set = set()
    chosen_norm = " ".join(str(selected_answer or "").split()).lower()

    def add_cand(answer: Any, score: Any, passage: Any,
                 context: str = "") -> None:
        raw = " ".join(str(answer or "").split())
        if not raw:
            return
        norm = raw.lower()
        if norm in seen:
            return
        seen.add(norm)
        rows.append({
            "answer": raw,
            "normalized": norm,
            "score": (float(score) if isinstance(score, (int, float))
                      or (isinstance(score, str) and _is_float(score))
                      else None),
            "url": str(getattr(passage, "url", "") or "") if passage else "",
            "title": (str(getattr(passage, "title", "") or "")
                      if passage else ""),
            "passage": (str(getattr(passage, "text", "") or "")
                        if passage else ""),
            "context": str(context or ""),
            "selected": bool(chosen_norm and norm == chosen_norm),
        })

    for cand in qa_candidates or []:
        if not isinstance(cand, dict):
            continue
        add_cand(cand.get("answer"), cand.get("score"),
                 cand.get("passage"), cand.get("context") or "")
    # Ensure the emitted answer itself is represented, even when it came from a
    # title/superlative/infobox path rather than the reader candidate list.
    surface = selected_surface or selected_answer
    if selected_answer and not any(r["selected"] for r in rows):
        add_cand(surface, (got or {}).get("score"),
                 (got or {}).get("passage"),
                 (got or {}).get("context") or "")
    rows.sort(key=lambda r: (not r["selected"], -(r["score"] or 0.0)))
    out = rows[:limit]
    for r in out:
        if " ".join(str(r["normalized"]).split()) == chosen_norm:
            r["selected"] = True
    return out


def _is_float(value: Any) -> bool:
    try:
        float(value)
        return True
    except Exception:
        return False


def attach_handoff(result: Dict[str, Any], *, answer_surface: str,
                   got: Optional[Dict[str, Any]],
                   ranked: Sequence[Any],
                   passages: Sequence[Any] = (),
                   pool: Sequence[Any] = (),
                   qa_candidates: Sequence[Dict[str, Any]] = (),
                   format_hint: str = "", resolved: Sequence[str] = (),
                   hops_expected: int = 0) -> None:
    """Attach composer-facing fields to a web result dict in place."""
    support = (got or {}).get("passage")
    if support is None and ranked:
        support = ranked[0]
    query = ((str(result.get("final_question") or "") + " "
              + str(result.get("question") or "")).strip())
    chunks = build_chunks(ranked, support, pool=pool, query=query)
    candidates = build_candidates(
        qa_candidates, str(result.get("answer") or ""),
        answer_surface, got)
    answer = str(result.get("answer") or "")
    answer_norm = " ".join(answer.split()).lower()
    alternatives = []
    for cand in candidates:
        raw = str(cand.get("answer") or "")
        if raw and raw.lower() != answer_norm and raw not in alternatives:
            alternatives.append(raw)
    evidence_texts = [str(ev.get("text") or "")
                      for ev in (result.get("evidence") or [])]
    try:
        from organ.web_answer_packet import _answer_in_text
        grounded = bool(answer) and any(
            _answer_in_text(answer, txt) for txt in evidence_texts)
    except Exception:
        grounded = bool(answer) and answer.lower() in " ".join(
            evidence_texts).lower()
    result["answer_raw"] = str(answer_surface or "")
    result["format_hint"] = str(format_hint or "")
    result["chunks"] = chunks
    result["candidates"] = candidates
    result["alternatives"] = alternatives[:8]
    result["abstain_recommended"] = not bool(answer or evidence_texts)
    result["confidence_signals"] = {
        "all_hops_resolved": bool(hops_expected and
                                  len(list(resolved or [])) >= hops_expected),
        "hops_resolved": len(list(resolved or [])),
        "hops_expected": int(hops_expected or 0),
        "grounded": bool(grounded),
        "reader_score": ((got or {}).get("score")),
        "n_candidates": len(candidates),
        "n_chunks": len(chunks),
    }
