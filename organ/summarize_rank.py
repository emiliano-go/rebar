from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .summarize_core import (Segment, _META, _PATH_RE, _STOP, _URL_RE,
                            _WORD_RE, _content, _words)

# ---------------------------------------------------------------------------
# Ranking: positional prior + LexRank/centroid + IDF/entity + query + MMR
# ---------------------------------------------------------------------------

_MAX_ANALYZED = 2500      # segments fully vectorised on a 1 MB document
_LEXRANK_POOL = 120       # segments the O(n^2) LexRank graph is built over
_MMR_POOL = 80            # candidates MMR chooses among
#: Past this many bytes the document is read block-first: sentence splitting
#: is the expensive stage, so only a bounded, representative block set is
#: split. Small documents keep every sentence.
_BIG_BYTES = 200_000
_MAX_BLOCKS = 400
_MAX_FACT_SEGS = 600     # segments the fact regexes scan on a large document

#: How the ranking features trade off.  Position and structure lead a little
#: because a document says what it is about at its top; LexRank is kept for
#: the sentences a section repeats (a dense passage is often boilerplate, so
#: it is one voice, not the majority).
_WEIGHTS = {"central": 0.22, "lex": 0.12, "pos": 0.18,
            "density": 0.13, "entity": 0.10, "query": 0.12,
            "cue": 0.08, "lead": 0.05}


def _vectorize(segments_: Sequence[Segment]) -> Tuple[Dict[str, float],
                                                     List[Dict[str, float]]]:
    tfs = [Counter(_content(s.text)) for s in segments_]
    df: Counter = Counter()
    for tf in tfs:
        df.update(tf.keys())
    n = max(1, len(tfs))
    idf = {t: math.log((n + 1.0) / (d + 1.0)) + 1.0 for t, d in df.items()}
    vecs: List[Dict[str, float]] = []
    for tf in tfs:
        v = {t: c * idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: x / norm for t, x in v.items()})
    return idf, vecs


def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


def _centroid(vecs: Sequence[Dict[str, float]]) -> Dict[str, float]:
    total: Dict[str, float] = {}
    for v in vecs:
        for t, x in v.items():
            total[t] = total.get(t, 0.0) + x
    norm = math.sqrt(sum(x * x for x in total.values())) or 1.0
    return {t: x / norm for t, x in total.items()}


def _lexrank(vecs: Sequence[Dict[str, float]],
             idxs: Sequence[int]) -> Dict[int, float]:
    n = len(idxs)
    if n < 2:
        return {i: 1.0 for i in idxs}
    sim: List[List[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        vi = vecs[idxs[i]]
        for j in range(i + 1, n):
            value = _cos(vi, vecs[idxs[j]])
            if value > 0.08:
                sim[i][j] = sim[j][i] = value
    deg = [sum(row) for row in sim]
    scores = [1.0 / n] * n
    for _ in range(10):
        nxt = [0.15 / n] * n
        for i in range(n):
            if deg[i] <= 0:
                continue
            share = 0.85 * scores[i] / deg[i]
            row = sim[i]
            for j, w in enumerate(row):
                if w:
                    nxt[j] += share * w
        delta = max(abs(a - b) for a, b in zip(nxt, scores))
        scores = nxt
        if delta < 1e-6:
            break
    return {idxs[i]: scores[i] for i in range(n)}


def _minmax(values: Dict[int, float]) -> Dict[int, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo < 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


_ENTITY_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9_]{2,}\b|\b\d[\d.,]*\b|`[^`]+`|\b[A-Z]{2,}-\d+\b")

_QUERY_CUE = re.compile(
    r"\b(?:cause|because|therefore|thus|hence|due to|so that|root cause|"
    r"fix|fixed|result(?:s|ed)? in|means|is a|are a|returns?|raises?)\b",
    re.I)


def query_terms(text: str) -> List[str]:
    """The subject words of a request: no task words, paths or URLs."""
    clean = _URL_RE.sub(" ", text or "")
    clean = _PATH_RE.sub(" ", clean)
    out = []
    for w in _WORD_RE.findall(clean):
        low = w.lower().strip(".-_")
        if not low or low in _STOP or low in _META:
            continue
        if len(low) == 1 and not low.isdigit():
            continue
        out.append(low)
    return out


def _query_vector(terms: Sequence[str], idf: Dict[str, float],
                  default: float = 1.0) -> Dict[str, float]:
    if not terms:
        return {}
    counts = Counter(terms)
    vec = {t: c * idf.get(t, default) for t, c in counts.items()}
    norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
    return {t: x / norm for t, x in vec.items()}


def _entities(text: str) -> int:
    return len(_ENTITY_RE.findall(text or ""))


def _positional(segs: Sequence[Segment], i: int) -> float:
    n = max(1, len(segs) - 1)
    pos = 1.0 - (i / n)
    score = 0.45 * pos
    if i == 0:
        score += 0.18
    elif i < 3:
        score += 0.10
    if segs[i].kind == "list":
        score += 0.1
    return min(1.0, score)


def _section_first(segs: Sequence[Segment]) -> Dict[int, bool]:
    first: Dict[int, bool] = {}
    seen = set()
    for i, seg in enumerate(segs):
        key = seg.section or ""
        first[i] = bool(key) and key not in seen
        seen.add(key)
    return first


def rank(segs: Sequence[Segment], query: str = "",
         max_analyzed: int = _MAX_ANALYZED) -> List[Tuple[int, float]]:
    """(segment index, score) for every candidate, best first.

    The document is capped to `max_analyzed` segments, sampled evenly but
    keeping section starts, so a 1 MB file costs bounded work.  LexRank runs
    on a smaller pool; the cheap features decide who enters it.
    """
    body = [i for i, s in enumerate(segs) if s.kind != "heading"]
    if not body:
        return []
    keep = _sample(segs, body, max_analyzed)
    sub = [segs[i] for i in keep]
    idf, vecs = _vectorize(sub)
    cent = _centroid(vecs)
    qterms = query_terms(query)
    qvec = _query_vector(qterms, idf)
    first = _section_first(sub)
    section_order: Dict[str, int] = {}
    for seg in sub:
        if seg.section and seg.section not in section_order:
            section_order[seg.section] = len(section_order)
    min_len = 3
    # tokenise and count once: the same sentence is scored by several
    # features, and re-running the regex per feature was most of the cost
    toks = [_content(seg.text) for seg in sub]
    n_words = [max(1, len(_words(seg.text))) for seg in sub]
    ents = [_entities(seg.text) for seg in sub]

    cheap: Dict[int, float] = {}
    for pos, seg in enumerate(sub):
        if seg.kind == "sentence" and n_words[pos] <= 3 \
                and not re.search(r"[.!?]", seg.text):
            # a title line ("Sleep and memory") is structure, not a sentence
            cheap[pos] = -1.0
            continue
        if n_words[pos] < min_len and seg.kind == "sentence":
            cheap[pos] = -1.0
            continue
        central = _cos(vecs[pos], cent)
        dens = sum(idf.get(t, 0.0) for t in set(toks[pos]))
        dens /= math.sqrt(max(1, len(toks[pos])))
        ent = ents[pos] / math.sqrt(n_words[pos])
        q = _cos(vecs[pos], qvec)
        pos_prior = _positional(sub, pos)
        sec = 0.08 if first.get(pos) else 0.0
        cue = 0.10 if _QUERY_CUE.search(seg.text) else 0.0
        cheap[pos] = (0.30 * central + 0.18 * pos_prior + 0.16 * dens
                      + 0.14 * ent + 0.22 * q + sec + cue)

    pool = sorted(cheap, key=lambda i: (-cheap[i], i))[:_LEXRANK_POOL]
    lex = _lexrank(vecs, pool)

    raw: Dict[int, Dict[str, float]] = {}
    for pos in cheap:
        raw[pos] = {
            "central": _cos(vecs[pos], cent),
            "lex": lex.get(pos, 0.0),
            "pos": _positional(sub, pos),
            "density": sum(idf.get(t, 0.0) for t in set(toks[pos]))
            / math.sqrt(max(1, len(toks[pos]))),
            "entity": ents[pos] / math.sqrt(n_words[pos]),
            "query": _cos(vecs[pos], qvec),
            "cue": 1.0 if _QUERY_CUE.search(sub[pos].text) else 0.0,
            "lead": (1.0 / (1.0 + section_order.get(sub[pos].section, 99))
                     if sub[pos].section else 0.0),
        }
    weights = dict(_WEIGHTS)
    if not qterms:
        weights["query"] = 0.0
    total_w = sum(weights.values())
    norm = {name: _minmax({i: vals[name] for i, vals in raw.items()})
            for name in weights}
    scores: Dict[int, float] = {}
    for pos in raw:
        if cheap[pos] < 0:
            scores[pos] = -1.0
            continue
        scores[pos] = sum(weights[name] * norm[name][pos]
                          for name in weights) / total_w
        if first.get(pos):
            scores[pos] += 0.03
    ordered = sorted(scores, key=lambda i: (-scores[i], i))
    return [(keep[i], scores[i]) for i in ordered]


def _sample(segs: Sequence[Segment], body: Sequence[int], cap: int) -> List[int]:
    """Evenly spaced body indices, always keeping section starts."""
    if len(body) <= cap:
        return list(body)
    keep = set()
    seen = set()
    for i in body:
        key = segs[i].section
        if key and key not in seen:
            keep.add(i)
            seen.add(key)
    stride = len(body) / float(max(1, cap - len(keep)))
    j = 0.0
    while int(j) < len(body) and len(keep) < cap:
        keep.add(body[int(j)])
        j += stride
    for i in body:  # fill if rounding left us short
        if len(keep) >= cap:
            break
        keep.add(i)
    return sorted(keep)


def _mmr(cands: Sequence[Tuple[int, float]], vecs: Dict[int, Dict[str, float]],
         k: int, lam: float = 0.72, sections: Optional[Dict[int, str]] = None,
         section_penalty: float = 0.0) -> List[int]:
    """Greedy maximal marginal relevance, optionally spreading over sections."""
    selected: List[int] = []
    used_sections: Dict[str, int] = {}
    pool = list(cands[:_MMR_POOL])
    while pool and len(selected) < k:
        best = None
        best_val = -1e9
        for idx, score in pool:
            red = max((_cos(vecs[idx], vecs[j]) for j in selected), default=0.0)
            value = lam * score - (1.0 - lam) * red
            if sections is not None:
                value -= section_penalty * used_sections.get(
                    sections.get(idx, ""), 0)
            if value > best_val:
                best_val = value
                best = idx
        selected.append(best)
        if sections is not None:
            key = sections.get(best, "")
            used_sections[key] = used_sections.get(key, 0) + 1
        pool = [(i, s) for i, s in pool if i != best]
    return selected

