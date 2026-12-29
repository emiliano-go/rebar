"""Regex-free answer-span candidates and learned span selection.

Candidate generation is domain-general: proper-name phrases, quantities/dates,
copula definition tails, and punctuation-delimited clauses. Selection uses the
learned question/span compatibility scorer, not closed vocabulary lists.
"""
from __future__ import annotations

from functools import lru_cache

from organ.grounded import compat, neural

SPAN_THRESHOLD = 0.5
_MAX_CANDIDATES = 48
_COPULAS = {"is", "are", "was", "were", "means", "mean", "refers", "called"}
_CLAUSE_BREAKS = {"and", "but", "or", "which", "who", "that", "where", "when", "because", "so", "then"}
_DATE_LINKS = neural._MONTH_DAY | neural._TIME_UNITS | neural._MONEY_UNITS


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    return start, end


def candidate_spans(sentence: str) -> list[tuple[str, str]]:
    """Return unique candidate answer spans with a coarse shape type."""
    tokens = neural.tokens_with_spans(sentence)
    if not tokens:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(text: str, kind: str = "") -> None:
        text = " ".join(text.split()).strip(" ,;:.!?\"()[]")
        if len(text) < 2 or len(neural.tokenize(text)) == 0:
            return
        if len(text) > 180:
            return
        if text.lower() == " ".join(sentence.split()).strip(" ,;:.!?\"()[]").lower():
            return
        low = text.lower()
        if low in seen:
            return
        seen.add(low)
        if not kind:
            kinds = neural._span_types(text)
            if "money" in kinds:
                kind = "money"
            elif "time" in kinds:
                kind = "time"
            elif "count" in kinds:
                kind = "count"
            elif "date" in kinds:
                kind = "date"
            elif "person" in kinds:
                kind = "person"
            elif "place" in kinds:
                kind = "place"
            else:
                kind = "phrase"
        out.append((text, kind))

    # Proper-name and date-like token groups.
    groups: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        tok, start, end = tokens[i]
        upper = bool(tok) and sentence[start].isupper()
        numberish = neural._has_number(tok)
        if upper or numberish or tok.lower() in _DATE_LINKS:
            j = i + 1
            while j < len(tokens):
                tok2, s2, e2 = tokens[j]
                gap = sentence[end + (tokens[j][1] - end) - 1: tokens[j][1]] if False else sentence[tokens[j - 1][2]:s2]
                if len(gap.strip()) > 0:
                    break
                if (sentence[s2].isupper() or neural._has_number(tok2)
                        or tok2.lower() in _DATE_LINKS or tok2.lower() in {"of", "the", "in", "on"}):
                    end = e2
                    j += 1
                else:
                    break
            if j - i >= 1:
                groups.append((start, end))
            i = j
        else:
            i += 1
    for start, end in groups:
        s, e = _trim_span(sentence, start, end)
        toks = [t for t in tokens if t[1] >= s and t[2] <= e]
        while len(toks) > 1 and toks[0][0].lower() in neural._INITIAL_STOP:
            s = toks[1][1]
            toks = toks[1:]
        if len(toks) == 1 and (toks[0][0].lower() in neural._INITIAL_STOP or len(toks[0][0]) < 3):
            continue
        text = sentence[s:e]
        if len(neural.tokenize(text)) > 8:
            # Keep long capitalized groups bounded to a plausible name/date span.
            toks = neural.tokens_with_spans(text)
            text = sentence[toks[0][1]: smallest_end(toks, 8)]
        add(text)
    # Numeric spans with an adjacent unit/month/day.
    for idx, (tok, start, end) in enumerate(tokens):
        if not neural._has_number(tok):
            continue
        s0, e0 = start, end
        for near in (idx - 1, idx + 1):
            if 0 <= near < len(tokens):
                t2, s2, e2 = tokens[near]
                gap = sentence[min(e0, e2):max(s0, s2)]
                next_word = near == idx + 1 and t2[:1].islower() and t2 not in neural._INITIAL_STOP
                if len(gap) <= 1 and gap.strip() == "" and (
                        t2.lower() in _DATE_LINKS or neural._has_number(t2) or next_word):
                    if s2 < s0:
                        s0 = s2
                    if e2 > e0:
                        e0 = e2
        s1, e1 = _trim_span(sentence, s0, e0)
        add(sentence[s1:e1], "count")
    # Copula definition tails.
    for tok, _s2, _e2 in tokens:
        if tok in _COPULAS:
            tail = sentence[_e2:]
            cut = len(tail)
            for ch in ".;:!?":
                p = tail.find(ch)
                if 0 <= p < cut:
                    cut = p
            if cut >= 4:
                add(tail[:cut], "phrase")
    # Punctuation-delimited clauses (captures action/definition answers).
    sentences = sentence
    start = 0
    for i, ch in enumerate(sentences):
        if ch in ",;:!?.":
            if i - start >= 4:
                add(sentences[start:i], "phrase")
            start = i + 1
    if len(sentences) - start >= 4:
        add(sentences[start:], "phrase")
    # Verb-object style clauses split on a few common conjunctions.
    clause_start = 0
    for tok, s2, e2 in tokens:
        if tok.lower() in _CLAUSE_BREAKS and s2 - clause_start >= 4:
            add(sentence[clause_start:s2], "phrase")
            clause_start = e2
    if len(sentence) - clause_start >= 4:
        add(sentence[clause_start:], "phrase")
    # Short verb/object-like n-grams capture action and definition phrases
    # without needing a POS tagger or a closed vocabulary list.
    for start_idx, (tok, _s2, _e2) in enumerate(tokens):
        low = tok.lower()
        if low in neural._INITIAL_STOP or low in neural._PRONOUNS:
            continue
        for length in (5, 4, 3, 2, 6):
            end_idx = start_idx + length - 1
            if end_idx >= len(tokens):
                continue
            if tokens[end_idx][0].lower() in neural._INITIAL_STOP:
                continue
            between = sentence[tokens[start_idx][1]:tokens[end_idx][2]]
            if any(ch in between for ch in ",;:.!?"):
                continue
            add(between, "phrase")
    # Individual content tokens are a last resort for single-word answers.
    for tok, s2, e2 in tokens:
        if len(tok) >= 3 and tok.lower() not in neural._INITIAL_STOP:
            add(sentence[s2:e2], "word")
    return out[:_MAX_CANDIDATES]


def smallest_end(tokens, limit: int) -> int:
    return tokens[min(limit, len(tokens)) - 1][2]


@lru_cache(maxsize=8192)
def best_span(question: str, sentence: str):
    """Return (span_text_or_none, probability_or_none) using the learned model."""
    if not compat.available():
        return None, None
    expected = neural._question_types(question)
    candidates = candidate_spans(sentence)
    if expected:
        preferred = []
        for text, kind in candidates:
            types = neural._span_types(text)
            if kind in expected or any(t in types for t in expected):
                preferred.append((text, kind, types))
        if preferred:
            candidates = [(t, k) for t, k, _ in preferred]
    q_tokens = set(neural.tokenize(question))
    best_text, best_score, best_raw = "", -1.0, 0.0
    for text, _kind in candidates:
        score = compat.probability(question, sentence, text)
        if score is None:
            return None, None
        words = len(neural.tokenize(text))
        content = {w for w in neural.tokenize(text)
                   if len(w) > 1 and w not in neural._INITIAL_STOP
                   and w not in neural._PRONOUNS}
        novel = len(content - q_tokens) / max(1, len(content))
        weighted = score * (1.0 + 0.04 * min(max(words - 1, 0), 5)) * (0.9 + 0.2 * novel)
        if weighted > best_score:
            best_text, best_score, best_raw = text, weighted, score
    if not best_text:
        return None, None
    cutoff = compat.threshold("span", SPAN_THRESHOLD)
    return (best_text if best_raw >= cutoff else None), best_raw


@lru_cache(maxsize=8192)
def sentence_score(question: str, sentence: str) -> float | None:
    """Sentence-level compatibility score used for candidate reranking."""
    if not compat.available():
        return None
    return compat.probability(question, sentence, "")
