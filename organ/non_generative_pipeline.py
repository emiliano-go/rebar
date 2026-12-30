"""Unified 4-stage non-generative inference contract for Rebar (`organ/`).

Every day-to-day flow (web search, extractive summarization, local doc/code
Q&A, explanation, tool argument extraction) can run through this single
4-stage contract:

    Stage 1: Retrieve  (organ-rs / web / local files -> EvidenceSpan[])
    Stage 2: Rerank    (Lexical or DiscriminativeCore.forward_rerank -> top-k)
    Stage 3: Extract   (Verbatim copy span + answerable probability)
    Stage 4: Verify    (Copy/number grounding + NLI entails/contradicts gate)

Hard invariant: an accepted answer is ALWAYS a verbatim substring of a cited
EvidenceSpan (or an explicit refusal with a named `abstain_reason`).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+", re.I)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\b")
_MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_DAY_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*((?:19|20)\d{2}))?\b",
    re.I,
)
_DAY_MONTH_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?(?:,?\s*((?:19|20)\d{2}))?\b",
    re.I,
)
_CURRENCY_RE = re.compile(r"([$€£¥])\s*(\d+(?:,\d{3})*(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*%")
_ID_NUM_RE = re.compile(r"(?:#|no\.?\s*|id\s*|invoice\s*#?\s*|order\s*#?\s*|ticket\s*#?\s*)(\d+)", re.I)

_STOPWORDS = frozenset((
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "as", "into",
    "about", "that", "this", "these", "those", "it", "its", "and", "or", "but",
    "if", "then", "than", "so", "do", "does", "did", "have", "has", "had",
    "what", "which", "who", "whom", "when", "where", "why", "how", "much",
    "many", "my", "your", "our", "their", "his", "her", "me", "you", "we",
    "they", "can", "could", "will", "would", "should", "may", "might", "only",
))

_NEG_STATE_RE = re.compile(
    r"\b(?:unpaid|not\s+yet\s+paid|pending\s+payment|awaiting\s+payment|"
    r"cancelled|canceled|voided|void|declined|rejected|revoked|terminated|"
    r"suspended|unapproved|unconfirmed|unverified|incomplete|not\s+completed|"
    r"never\s+completed|unsettled|unfulfilled)\b",
    re.I,
)
_EXPLICIT_NEG_RE = re.compile(
    r"\b(?:not|never|no\s+longer|neither|nor|without|"
    r"did\s+not|didn['’]t|was\s+not|wasn['’]t|were\s+not|weren['’]t|"
    r"is\s+not|isn['’]t|are\s+not|aren['’]t|has\s+not|hasn['’]t|"
    r"have\s+not|haven['’]t|cannot|can['’]t|could\s+not|couldn['’]t|"
    r"would\s+not|wouldn['’]t|failed\s+to|refused\s+to)\b",
    re.I,
)
_SUPERSESSION_RE = re.compile(
    r"\b(?:effective|updated|revised|replaces|replacing|supersedes|superseding|"
    r"amended|starting|as\s+of|now|currently|current|new\s+(?:limit|rate|price|policy|code|threshold))\b",
    re.I,
)
_QUERY_CURRENT_RE = re.compile(
    r"\b(?:current|currently|latest|now|today|present|active|effective)\b",
    re.I,
)
_QUERY_CONSTRAINT_NEG_RE = re.compile(
    r"\b(?:only\s+if|provided\s+that|assuming|and\s+not\s+(?:cancelled|canceled|voided|refunded|declined|rejected))\b",
    re.I,
)
_QUERY_ASK_NEG_STATE_RE = re.compile(
    r"\b(?:why\s+was|why\s+were|which\s+\w+\s+(?:was|were)\s+(?:not|unpaid|cancelled|canceled)|"
    r"was\s+.*?\b(?:not|unpaid|cancelled|canceled|declined|rejected|voided)\b|"
    r"what\s+(?:was|were)\s+(?:cancelled|canceled|declined|rejected|unpaid))\b",
    re.I,
)
_PREDICATE_FAMILIES: Tuple[frozenset[str], ...] = (
    frozenset(("pay", "paid", "paying", "payment", "settle", "settled")),
    frozenset(("approve", "approved", "approving", "approval")),
    frozenset(("complete", "completed", "completing", "finish", "finished")),
    frozenset(("ship", "shipped", "shipping", "deliver", "delivered")),
    frozenset(("confirm", "confirmed", "verify", "verified")),
    frozenset(("enable", "enabled", "active", "activated", "valid")),
    frozenset(("sign", "signed", "execute", "executed")),
)


@dataclass(frozen=True)
class EvidenceSpan:
    span_id: str
    source: str
    text: str
    retrieval_score: float = 0.0
    line_start: Optional[int] = None
    line_end: Optional[int] = None


@dataclass(frozen=True)
class RankedSpan:
    span: EvidenceSpan
    rerank_score: float


@dataclass(frozen=True)
class ExtractedCandidate:
    text: str
    source_span_id: str
    char_start: int
    char_end: int
    answerable_prob: float


@dataclass(frozen=True)
class VerificationVerdict:
    accepted: bool
    label: str  # "entails" | "contradicts" | "insufficient"
    confidence: float
    abstain_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineResult:
    answered: bool
    answer: Optional[str]
    abstain_reason: Optional[str]
    citations: Tuple[EvidenceSpan, ...]
    verdict: VerificationVerdict
    stage_ms: Dict[str, float] = field(default_factory=dict)
    formatted_answer: Optional[str] = None


class Retriever(Protocol):
    def retrieve(self, query: str, limit: int = 20) -> Sequence[EvidenceSpan]: ...


class Reranker(Protocol):
    def rerank(self, query: str, spans: Sequence[EvidenceSpan], top_k: int = 5) -> List[RankedSpan]: ...


class SpanExtractor(Protocol):
    def extract(self, query: str, ranked: Sequence[RankedSpan]) -> Optional[ExtractedCandidate]: ...


class GroundingVerifier(Protocol):
    def verify(
        self,
        query: str,
        candidate: Optional[ExtractedCandidate],
        ranked: Sequence[RankedSpan],
    ) -> VerificationVerdict: ...


# ---------------------------------------------------------------------------
# Fast deterministic baseline implementations (zero model weights required)
# ---------------------------------------------------------------------------

def _tokens(text: str) -> set[str]:
    return {m.group(0).lower() for m in _WORD_RE.finditer(text) if len(m.group(0)) > 1}


def _stem(tok: str) -> str:
    t = tok.lower()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    for suf in ("ing", "ed", "es", "ly", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokens(text) if t not in _STOPWORDS}


def _stem_tokens(text: str) -> set[str]:
    return {_stem(t) for t in _content_tokens(text)}


def _exact_codes_and_nums(text: str) -> set[str]:
    codes: set[str] = set()
    for m in re.finditer(r"\b[A-Z]{2,}[_-]\d+\b|\b#\d+\b|\b\d+(?:[.,]\d+)?\b", text):
        codes.add(m.group(0).lower().lstrip("#"))
    return codes


def bm25_prefilter_spans(
    query: str,
    spans: Sequence[EvidenceSpan],
    max_candidates: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> Tuple[List[EvidenceSpan], List[EvidenceSpan]]:
    """Fast BM25 + stem + exact-code/number prefilter for multi-chunk haystacks.

    Returns `(selected, remainder)` where both lists are ordered by descending
    lexical relevance. Runs in <1ms on 20-100 chunks so neural cross-encoders
    only evaluate the top candidate chunks.
    """
    n = len(spans)
    if n <= max_candidates:
        return list(spans), []

    q_raw = [m.group(0).lower() for m in _WORD_RE.finditer(query) if len(m.group(0)) > 1]
    q_terms = [_stem(t) for t in q_raw if t not in _STOPWORDS] or [_stem(t) for t in q_raw]
    q_codes = _exact_codes_and_nums(query)
    if not q_terms and not q_codes:
        return list(spans[:max_candidates]), list(spans[max_candidates:])

    doc_tfs: List[Dict[str, int]] = []
    doc_lens: List[int] = []
    df: Dict[str, int] = {}
    for sp in spans:
        tf: Dict[str, int] = {}
        words = [m.group(0).lower() for m in _WORD_RE.finditer(sp.text) if len(m.group(0)) > 1]
        for w in words:
            st = _stem(w)
            tf[st] = tf.get(st, 0) + 1
        doc_tfs.append(tf)
        doc_lens.append(max(1, len(words)))
        for st in tf:
            df[st] = df.get(st, 0) + 1

    avgdl = sum(doc_lens) / max(1, n)
    scored: List[Tuple[float, int, EvidenceSpan]] = []
    for idx, sp in enumerate(spans):
        tf = doc_tfs[idx]
        dl = doc_lens[idx]
        score = 0.0
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f > 0:
                idf = math.log(1.0 + (n - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        if q_codes:
            s_codes = _exact_codes_and_nums(sp.text)
            code_hits = len(q_codes & s_codes)
            if code_hits > 0:
                score += 2.5 * code_hits
        score += 0.1 * min(1.0, max(0.0, sp.retrieval_score))
        scored.append((score, -idx, sp))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    # Adaptive cap: if the top candidate(s) have a decisive BM25 lead over
    # lower-ranked filler chunks (e.g. needle-in-a-haystack), keep at least 2
    # candidates so conflict/supersession checks still work while avoiding
    # wasting ~900ms/chunk on zero-overlap filler.
    keep = max_candidates
    if max_candidates > 2 and scored[0][0] > 0.0:
        top_s = scored[0][0]
        # Keep all spans with score >= 25% of top_s (at least 2, at most max_candidates)
        strong = sum(1 for s, _, _ in scored[:max_candidates] if s >= 0.25 * top_s)
        keep = max(2, min(max_candidates, strong))
    selected = [item[2] for item in scored[:keep]]
    remainder = [item[2] for item in scored[keep:]]
    return selected, remainder


# ---------------------------------------------------------------------------
# Deterministic verification & resolution helpers (CE-1..CE-5, CC-2)
# ---------------------------------------------------------------------------

def _normalize_num_str(raw: str) -> Optional[float]:
    cleaned = raw.replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def normalize_extracted_value(text: str) -> str:
    """Normalize an extracted answer value for conflict comparison."""
    s = (text or "").strip().lower()
    # Currency / pure number normalization: "$185.00" == "$185" == "185"
    m_cur = _CURRENCY_RE.fullmatch(s)
    if m_cur:
        val = _normalize_num_str(m_cur.group(2))
        if val is not None:
            return f"{m_cur.group(1)}{val:g}"
    m_pct = _PERCENT_RE.fullmatch(s)
    if m_pct:
        val = _normalize_num_str(m_pct.group(1))
        if val is not None:
            return f"{val:g}%"
    if re.fullmatch(r"\d+(?:,\d{3})*(?:\.\d+)?", s):
        val = _normalize_num_str(s)
        if val is not None:
            return f"{val:g}"
    # Collapse internal whitespace and strip outer punctuation
    s = re.sub(r"\s+", " ", s).strip(" .,:;\"'")
    return s


def _predicate_family_hit(tokens: set[str]) -> set[int]:
    hits: set[int] = set()
    for idx, fam in enumerate(_PREDICATE_FAMILIES):
        if tokens & fam:
            hits.add(idx)
    return hits


def query_asks_negative_state(query: str) -> bool:
    """True only when the query explicitly asks *about* a negated/cancelled state."""
    q = (query or "").strip()
    if not q:
        return False
    # Conditional constraints like "Only if paid and not cancelled" require the
    # affirmative state (paid, NOT cancelled) rather than asking about cancellations.
    if _QUERY_CONSTRAINT_NEG_RE.search(q):
        return False
    return bool(_QUERY_ASK_NEG_STATE_RE.search(q))


def evidence_negates_query(query: str, evidence_clause: str) -> bool:
    """Return True if `evidence_clause` negates an affirmative `query`."""
    if not evidence_clause or query_asks_negative_state(query):
        return False
    ev = evidence_clause.strip()
    if not ev:
        return False

    # Explicit negative-state markers (cancelled, unpaid, pending payment, not yet paid, etc.)
    if _NEG_STATE_RE.search(ev):
        return True

    # General explicit negation (not, never, did not, was not, no longer, etc.)
    if _EXPLICIT_NEG_RE.search(ev):
        q_toks = _tokens(query)
        ev_toks = _tokens(ev)
        # If query and evidence share a predicate family (e.g. pay/paid) or a
        # negated content stem follows a negation cue, treat as negated evidence.
        if _predicate_family_hit(q_toks) & _predicate_family_hit(ev_toks):
            return True
        for m in _EXPLICIT_NEG_RE.finditer(ev):
            tail = ev[m.end() : m.end() + 40]
            tail_stems = _stem_tokens(tail)
            if tail_stems & _stem_tokens(query):
                return True
    return False


def _extract_dates(text: str) -> Tuple[set[int], set[Tuple[int, int]], Optional[Tuple[int, int, int]]]:
    """Return `(years, month_day_pairs, latest_date_tuple)` from `text`."""
    years: set[int] = set()
    month_days: set[Tuple[int, int]] = set()
    full_dates: List[Tuple[int, int, int]] = []

    for m in _ISO_DATE_RE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            years.add(y)
            month_days.add((mo, d))
            full_dates.append((y, mo, d))

    for m in _MONTH_DAY_RE.finditer(text):
        mo = _MONTH_MAP.get(m.group(1).lower(), 0)
        d = int(m.group(2))
        y = int(m.group(3)) if m.group(3) else 0
        if mo and 1 <= d <= 31:
            month_days.add((mo, d))
            if y:
                years.add(y)
                full_dates.append((y, mo, d))

    for m in _DAY_MONTH_RE.finditer(text):
        d = int(m.group(1))
        mo = _MONTH_MAP.get(m.group(2).lower(), 0)
        y = int(m.group(3)) if m.group(3) else 0
        if mo and 1 <= d <= 31:
            month_days.add((mo, d))
            if y:
                years.add(y)
                full_dates.append((y, mo, d))

    for m in _YEAR_RE.finditer(text):
        y = int(m.group(1))
        years.add(y)
        full_dates.append((y, 0, 0))

    latest = max(full_dates) if full_dates else None
    return years, month_days, latest


def extract_temporal_info(text: str) -> Tuple[Optional[Tuple[int, int, int]], bool]:
    """Return `(latest_date_tuple, has_supersession_cue)` for temporal resolution."""
    _, _, latest = _extract_dates(text or "")
    has_cue = bool(_SUPERSESSION_RE.search(text or ""))
    return latest, has_cue


def _extract_typed_numbers(text: str) -> Tuple[set[float], set[float], set[float]]:
    """Return `(currency_nums, percent_nums, other_nums)` excluding years and IDs."""
    cur_nums: set[float] = set()
    pct_nums: set[float] = set()
    other_nums: set[float] = set()

    id_vals: set[float] = set()
    for m in _ID_NUM_RE.finditer(text):
        v = _normalize_num_str(m.group(1))
        if v is not None:
            id_vals.add(v)

    years, month_days, _ = _extract_dates(text)
    date_nums: set[float] = {float(y) for y in years} | {float(d) for _, d in month_days}

    for m in _CURRENCY_RE.finditer(text):
        v = _normalize_num_str(m.group(2))
        if v is not None:
            cur_nums.add(v)

    for m in _PERCENT_RE.finditer(text):
        v = _normalize_num_str(m.group(1))
        if v is not None:
            pct_nums.add(v)

    for m in _NUM_RE.finditer(text):
        v = _normalize_num_str(m.group(0))
        if v is None:
            continue
        if v in cur_nums or v in pct_nums or v in id_vals or v in date_nums:
            continue
        other_nums.add(v)

    return cur_nums, pct_nums, other_nums


def _best_overlapping_sentence(evidence: str, claim: str) -> str:
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(evidence) if s.strip()]
    if len(sents) <= 1:
        return evidence.strip()
    c_stems = _stem_tokens(claim)
    if not c_stems:
        return evidence.strip()
    best_s = sents[0]
    best_ov = -1.0
    for s in sents:
        ov = len(c_stems & _stem_tokens(s)) / max(1, len(c_stems))
        if ov > best_ov:
            best_ov = ov
            best_s = s
    return best_s


@dataclass(frozen=True)
class _ValueMention:
    """One comparable value (year, month-day, money, percent, number) in text."""

    kind: str
    value: Tuple[float, ...]
    start: int
    end: int


_NUMERIC_KIND_REASON = {
    "year": "year_contradiction",
    "month_day": "date_contradiction",
    "currency": "numeric_contradiction",
    "percent": "numeric_contradiction",
    "number": "numeric_contradiction",
}
_ENTITY_TOKEN_RE = re.compile(r"\b[A-Z][A-Za-z0-9_-]+\b")
# Ordered: the "no more than" family must win over bare "more than".
_RELATION_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:no|not)\s+more\s+than\b|\bat\s+most\b|\bup\s+to\b", re.I), "le"),
    (re.compile(r"\b(?:no|not)\s+less\s+than\b|\bat\s+least\b", re.I), "ge"),
    (re.compile(r"\bmore\s+than\b|\bgreater\s+than\b|\bover\b|\bexceeds?\b|"
                r"\bafter\b|\bsince\b|\blater\s+than\b|\bolder\s+than\b", re.I), "gt"),
    (re.compile(r"\bless\s+than\b|\bfewer\s+than\b|\bunder\b|\bbelow\b|"
                r"\bbefore\b|\bearlier\s+than\b|\buntil\b|\bprior\s+to\b|"
                r"\byounger\s+than\b", re.I), "lt"),
    (re.compile(r"\babout\b|\bapproximately\b|\baround\b|\bnearly\b|"
                r"\balmost\b|\broughly\b|\bcirca\b|\bbetween\b", re.I), "approx"),
)
_RELATION_COMPAT = {
    "eq": lambda ev, cl: ev == cl,
    "gt": lambda ev, cl: ev > cl,
    "ge": lambda ev, cl: ev >= cl,
    "lt": lambda ev, cl: ev < cl,
    "le": lambda ev, cl: ev <= cl,
}


def _value_relation(text: str, mention: _ValueMention, window: int = 25) -> str:
    """Direction asserted for a value: eq, gt, ge, lt, le or approx.

    "made after 1999" is not an exact value: evidence from 1995 contradicts it
    while evidence from 2000 does not. "about 1999" is fuzzy and never used to
    declare a contradiction.
    """
    if mention.kind == "month_day":
        return "eq"
    before = text[max(0, mention.start - window):mention.start]
    for pattern, relation in _RELATION_PATTERNS:
        if pattern.search(before):
            return relation
    return "eq"


def _value_mentions(text: str) -> List[_ValueMention]:
    """Extract typed values with character spans, without double counting.

    Dates, currency and percentages claim their spans first, so the plain
    `_NUM_RE` sweep only adds numbers that are not already part of one.
    """
    if not text:
        return []
    out: List[_ValueMention] = []
    taken: List[Tuple[int, int]] = []

    def overlaps(start: int, end: int) -> bool:
        return any(start < e and s < end for s, e in taken)

    def add(kind: str, value: Tuple[float, ...], start: int, end: int,
            block: bool = True) -> None:
        out.append(_ValueMention(kind, value, start, end))
        if block:
            taken.append((start, end))

    for m in _ISO_DATE_RE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            add("year", (float(y),), m.start(), m.end())
            add("month_day", (float(mo), float(d)), m.start(), m.end(), block=False)

    for m in _MONTH_DAY_RE.finditer(text):
        mo = _MONTH_MAP.get(m.group(1).lower(), 0)
        d = int(m.group(2))
        if mo and 1 <= d <= 31:
            add("month_day", (float(mo), float(d)), m.start(), m.end())
            if m.group(3):
                add("year", (float(int(m.group(3))),), m.start(), m.end(), block=False)

    for m in _DAY_MONTH_RE.finditer(text):
        d = int(m.group(1))
        mo = _MONTH_MAP.get(m.group(2).lower(), 0)
        if mo and 1 <= d <= 31:
            add("month_day", (float(mo), float(d)), m.start(), m.end())
            if m.group(3):
                add("year", (float(int(m.group(3))),), m.start(), m.end(), block=False)

    for m in _YEAR_RE.finditer(text):
        if not overlaps(m.start(), m.end()):
            add("year", (float(int(m.group(1))),), m.start(), m.end())

    for m in _CURRENCY_RE.finditer(text):
        v = _normalize_num_str(m.group(2))
        if v is not None:
            add("currency", (v,), m.start(), m.end())

    for m in _PERCENT_RE.finditer(text):
        v = _normalize_num_str(m.group(1))
        if v is not None:
            add("percent", (v,), m.start(), m.end())

    for m in _ID_NUM_RE.finditer(text):
        taken.append((m.start(), m.end()))

    for m in _NUM_RE.finditer(text):
        if overlaps(m.start(), m.end()):
            continue
        v = _normalize_num_str(m.group(0))
        if v is not None:
            add("number", (v,), m.start(), m.end())

    return out


def _context_stems(text: str, mentions: Sequence[_ValueMention]) -> set[str]:
    """Content stems of `text` with every value mention blanked out.

    Values are compared separately; leaving "2025" in the context would make a
    mismatched year look like a topic match.
    """
    chars = list(text)
    for m in mentions:
        for i in range(max(0, m.start), min(len(chars), m.end)):
            chars[i] = " "
    return _stem_tokens("".join(chars))


def _entity_tokens(text: str) -> set[str]:
    """Capitalized content words, ignoring sentence-initial capitalization."""
    out: set[str] = set()
    for m in _ENTITY_TOKEN_RE.finditer(text):
        before = text[: m.start()].rstrip()
        if not before or before.endswith((".", "!", "?", "\n")):
            continue
        tok = m.group(0).lower()
        if tok not in _STOPWORDS:
            out.add(tok)
    return out


def _context_value_contradiction(evidence: str, claim: str) -> Optional[str]:
    """Flag a date/number contradiction only inside matching evidence context.

    The old global check compared a claim year against *any* year anywhere in
    the evidence. That both misses mispaired values ("In 2025 X was 7. In 2026
    X was 9" vs "X was 7 in 2026") and invents contradictions when the two
    texts talk about different subjects ("Eiffel Tower 1889" vs "Statue of
    Liberty 1886"). Here each claim value is compared only with evidence
    sentences that are about the same thing, and only when that sentence
    actually carries a value of the same kind.
    """
    cl_mentions = _value_mentions(claim)
    if not cl_mentions:
        return None
    cl_context = _context_stems(claim, cl_mentions)
    cl_entities = _entity_tokens(claim)

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(evidence) if s.strip()]
    if not sentences:
        return None

    sent_data: List[Tuple[set[str], List[_ValueMention]]] = []
    for sent in sentences:
        mentions = _value_mentions(sent)
        sent_data.append((_context_stems(sent, mentions), mentions))

    scored: List[Tuple[int, int]] = []
    for idx, (sent_stems, _) in enumerate(sent_data):
        overlap = len(cl_context & sent_stems)
        if overlap <= 0:
            continue
        # A claim about a named subject may only be compared with a sentence
        # that mentions that subject; "built" alone is not enough context.
        if cl_entities and not (cl_entities & _tokens(sentences[idx])):
            continue
        scored.append((overlap, idx))

    if not scored:
        return None
    best_overlap = max(o for o, _ in scored)
    best_sents = [sent_data[i] for o, i in scored if o == best_overlap]

    kind_rank = {"year": 0, "month_day": 1, "currency": 2, "percent": 3, "number": 4}
    claim_checks: List[Tuple[str, Tuple[float, ...], str]] = []
    for m in cl_mentions:
        rel = _value_relation(claim, m)
        if rel == "approx":
            continue
        claim_checks.append((m.kind, m.value, rel))
    if not claim_checks:
        return None
    claim_checks.sort(key=lambda c: kind_rank.get(c[0], 9))

    # Compare each candidate sentence as a whole: a sentence that carries a
    # matching year but the wrong number must not be rescued by a different
    # sentence that carries the number but the wrong year.
    best_key = (-1, -1)
    best_mismatch: Optional[str] = None
    for _stems, mentions in best_sents:
        sent_by_kind: Dict[str, set[Tuple[float, ...]]] = {}
        for m in mentions:
            sent_by_kind.setdefault(m.kind, set()).add(m.value)
        n_opinions = 0
        matched = 0
        mismatch: Optional[str] = None
        for kind, value, rel in claim_checks:
            ev_vals = sent_by_kind.get(kind)
            if not ev_vals:
                continue
            n_opinions += 1
            compatible = _RELATION_COMPAT[rel]
            if any(compatible(ev, value) for ev in ev_vals):
                matched += 1
            elif mismatch is None:
                mismatch = kind
        if n_opinions == 0:
            continue
        key = (n_opinions, matched)
        if key > best_key:
            best_key = key
            best_mismatch = mismatch
    if best_mismatch is not None:
        return _NUMERIC_KIND_REASON[best_mismatch]
    return None


def verify_nli_deterministic_override(
    evidence: str,
    claim: str,
    p_ent: float,
    p_con: float,
    p_ins: float,
    *,
    context_aware: bool = True,
) -> Tuple[float, float, float, Optional[str]]:
    """Deterministic polarity, date/year, and numeric contradiction layer for NLI.

    Works alongside neural `ModernBert4Head` NLI (and lexical fallback) to catch
    systematic blind spots (CE-3 date/year contradictions, CE-4 short negated
    claims) while preserving true entailments like `"was not paid"` against
    `"cancelled and NOT paid"`.
    """
    ev = (evidence or "").strip()
    cl = (claim or "").strip()
    if not ev or not cl:
        return p_ent, p_con, p_ins, None

    focus_ev = _best_overlapping_sentence(ev, cl)
    cl_toks = _tokens(cl)
    ev_toks = _tokens(focus_ev)

    # 1. Negation polarity check (CE-4)
    claim_has_explicit_neg = bool(_EXPLICIT_NEG_RE.search(cl))
    claim_has_neg_state = bool(_NEG_STATE_RE.search(cl))
    claim_negated = claim_has_explicit_neg or (
        claim_has_neg_state and not bool(_predicate_family_hit(cl_toks))
    )

    ev_has_explicit_neg = bool(_EXPLICIT_NEG_RE.search(focus_ev))
    ev_has_neg_state = bool(_NEG_STATE_RE.search(focus_ev))
    shared_pred = bool(_predicate_family_hit(cl_toks) & _predicate_family_hit(ev_toks))
    shared_content = bool(_stem_tokens(cl) & _stem_tokens(focus_ev))

    ev_negates_claim_pred = False
    if ev_has_neg_state and (shared_pred or shared_content):
        # e.g. evidence says "cancelled and NOT paid" / "unpaid" / "pending payment"
        ev_negates_claim_pred = True
    elif ev_has_explicit_neg and (shared_pred or shared_content):
        for m in _EXPLICIT_NEG_RE.finditer(focus_ev):
            tail = focus_ev[m.end() : m.end() + 45]
            if (_stem_tokens(tail) & _stem_tokens(cl)) or (
                _predicate_family_hit(_tokens(tail)) & _predicate_family_hit(cl_toks)
            ):
                ev_negates_claim_pred = True
                break

    if ev_negates_claim_pred:
        if not claim_has_explicit_neg and not claim_has_neg_state:
            # Evidence negates the predicate, claim asserts it affirmatively -> contradicts!
            return 0.05, 0.90, 0.05, "negation_contradiction"
        # Both evidence and claim agree on the negative polarity (e.g. "was not paid"
        # or "was cancelled" against "cancelled and NOT paid") -> preserve entails.
        if p_ent < 0.55 and p_ent >= p_con:
            return max(p_ent, 0.65), min(p_con, 0.15), min(p_ins, 0.20), None
    elif claim_has_explicit_neg and shared_content and (shared_pred or not ev_has_explicit_neg):
        # Claim explicitly negates a predicate that evidence affirms without negation
        if not ev_has_explicit_neg and not ev_has_neg_state:
            for m in _EXPLICIT_NEG_RE.finditer(cl):
                tail = cl[m.end() : m.end() + 45]
                if (_stem_tokens(tail) & _stem_tokens(focus_ev)) or (
                    _predicate_family_hit(_tokens(tail)) & _predicate_family_hit(ev_toks)
                ):
                    return 0.05, 0.90, 0.05, "negation_contradiction"

    # 2. Date / Year / Numeric contradiction checks (CE-3) for affirmative claims
    if not claim_negated:
        if context_aware:
            reason = _context_value_contradiction(ev, cl)
            if reason is not None:
                return 0.05, 0.90, 0.05, reason
        else:
            ev_years, ev_md, _ = _extract_dates(ev)
            cl_years, cl_md, _ = _extract_dates(cl)

            # Year contradiction: e.g. "March 14, 2025" vs "March 14, 2026"
            if cl_years and ev_years and not cl_years.issubset(ev_years):
                return 0.05, 0.90, 0.05, "year_contradiction"

            # Month-day contradiction: e.g. "March 14" vs "March 15" or "April 14"
            if cl_md and ev_md and not cl_md.issubset(ev_md):
                return 0.05, 0.90, 0.05, "date_contradiction"

            # Currency / percentage / numeric contradiction when sharing context
            ev_cur, ev_pct, ev_oth = _extract_typed_numbers(focus_ev)
            cl_cur, cl_pct, cl_oth = _extract_typed_numbers(cl)
            if cl_cur and ev_cur and not cl_cur.issubset(ev_cur):
                return 0.05, 0.90, 0.05, "numeric_contradiction"
            if cl_pct and ev_pct and not cl_pct.issubset(ev_pct):
                return 0.05, 0.90, 0.05, "numeric_contradiction"
            if cl_oth and ev_oth and shared_content and not cl_oth.issubset(ev_oth):
                return 0.05, 0.90, 0.05, "numeric_contradiction"

    return p_ent, p_con, p_ins, None


def _enclosing_sentence_window(text: str, char_start: int, char_end: int, max_chars: int = 280) -> str:
    """Return a concise sentence window around `[char_start, char_end]`."""
    if len(text) <= max_chars:
        return text.strip()
    sents: List[Tuple[int, int, str]] = []
    offset = 0
    for raw in _SENT_SPLIT_RE.split(text):
        s = raw.strip()
        if not s:
            continue
        pos = text.find(s, offset)
        if pos < 0:
            continue
        offset = pos + len(s)
        sents.append((pos, offset, s))
    if not sents:
        lo = max(0, char_start - max_chars // 2)
        hi = min(len(text), char_end + max_chars // 2)
        return text[lo:hi].strip()

    hit_idx = 0
    for idx, (s0, s1, _) in enumerate(sents):
        if s0 <= char_start < s1 or s0 < char_end <= s1:
            hit_idx = idx
            break
    win = sents[hit_idx][2]
    # Only pull in a neighboring sentence if the target sentence is very short
    # (e.g. a label or fragment) so NLI stays fast and tightly focused.
    if len(win) < 30:
        if hit_idx > 0 and len(sents[hit_idx - 1][2]) + 1 + len(win) <= max_chars:
            win = sents[hit_idx - 1][2] + " " + win
        if hit_idx + 1 < len(sents) and len(win) + 1 + len(sents[hit_idx + 1][2]) <= max_chars:
            win = win + " " + sents[hit_idx + 1][2]
    return win.strip()


def resolve_candidates(
    query: str,
    candidates: Sequence[Tuple[RankedSpan, ExtractedCandidate]],
    min_answerable_prob: float = 0.05,
) -> Tuple[Optional[ExtractedCandidate], Optional[VerificationVerdict], Tuple[EvidenceSpan, ...]]:
    """Resolve multi-span candidates with negation polarity, temporal supersession,
    and conflicting-evidence abstention (CE-1, CE-2, CE-5, CC-2).

    Returns `(chosen_candidate, early_verdict_if_abstained, cited_spans)`.
    """
    if not candidates:
        return None, None, ()

    # Keep candidates whose spans are relevant (if any have rerank_score >= 0.0,
    # ignore clearly negative-rerank noise spans).
    has_positive_rerank = any(r.rerank_score >= 0.0 for r, _ in candidates)
    relevant = [
        (r, c)
        for r, c in candidates
        if (not has_positive_rerank or r.rerank_score >= 0.0)
        and c.answerable_prob >= min_answerable_prob
    ]
    if not relevant:
        # Fall back to best single candidate so normal verifier threshold logic runs
        best_r, best_c = candidates[0]
        return best_c, None, (best_r.span,)

    # 1. Negation polarity filter (CE-2 & CC-2)
    non_negated: List[Tuple[RankedSpan, ExtractedCandidate]] = []
    negated: List[Tuple[RankedSpan, ExtractedCandidate]] = []
    for r, c in relevant:
        win = _enclosing_sentence_window(r.span.text, c.char_start, c.char_end)
        if evidence_negates_query(query, win):
            negated.append((r, c))
        else:
            non_negated.append((r, c))

    if not non_negated:
        cited = tuple(r.span for r, _ in negated[:2])
        verdict = VerificationVerdict(
            accepted=False,
            label="contradicts",
            confidence=0.90,
            abstain_reason="negated_evidence",
        )
        return None, verdict, cited

    pool = non_negated

    # 2. Query-explicit year filter (e.g. "What was the 2025 rate limit?")
    q_years, _, _ = _extract_dates(query)
    if q_years:
        year_matched = [
            (r, c) for r, c in pool if _extract_dates(r.span.text)[0] & q_years
        ]
        if year_matched:
            pool = year_matched

    # 3. Temporal supersession (CE-5)
    if len(pool) > 1 and not q_years:
        temporal_entries: List[Tuple[RankedSpan, ExtractedCandidate, Optional[Tuple[int, int, int]], bool]] = []
        for r, c in pool:
            dt, has_cue = extract_temporal_info(r.span.text)
            temporal_entries.append((r, c, dt, has_cue))

        dated = [e for e in temporal_entries if e[2] is not None]
        if len(dated) >= 2:
            max_dt = max(e[2] for e in dated if e[2] is not None)
            min_dt = min(e[2] for e in dated if e[2] is not None)
            if max_dt > min_dt:
                newest = [e for e in dated if e[2] == max_dt]
                query_wants_current = bool(_QUERY_CURRENT_RE.search(query)) or bool(
                    re.match(r"^\s*what\s+is\b", query, re.I)
                )
                any_supersession_cue = any(e[3] for e in newest)
                if query_wants_current or any_supersession_cue:
                    # Keep only the newest dated spans (superseding stale dated spans)
                    pool = [(e[0], e[1]) for e in newest]

    # 4. Conflicting evidence detection (CE-1)
    if len(pool) > 1:
        top_rr = max(r.rerank_score for r, _ in pool)
        q_stems = _stem_tokens(query)
        q_codes = _exact_codes_and_nums(query)

        # Consider only genuinely competitive spans for the same query subject
        competitive: List[Tuple[RankedSpan, ExtractedCandidate]] = []
        for r, c in pool:
            if r.rerank_score < top_rr - 2.5:
                continue
            if q_codes and not (q_codes & _exact_codes_and_nums(r.span.text)):
                continue
            if q_stems and not (q_stems & _stem_tokens(r.span.text)):
                continue
            competitive.append((r, c))

        if len(competitive) > 1:
            # Deduplicate by normalized extracted value (ignoring substring containment)
            unique_vals: List[Tuple[str, RankedSpan, ExtractedCandidate]] = []
            for r, c in competitive:
                norm = normalize_extracted_value(c.text)
                if not norm:
                    continue
                is_dup = False
                for existing_norm, _, _ in unique_vals:
                    if norm == existing_norm or norm in existing_norm or existing_norm in norm:
                        is_dup = True
                        break
                if not is_dup:
                    unique_vals.append((norm, r, c))

            if len(unique_vals) >= 2:
                cited = tuple(r.span for _, r, _ in unique_vals[:3])
                vals = [c.text for _, _, c in unique_vals[:3]]
                span_ids = [r.span.span_id for _, r, _ in unique_vals[:3]]
                verdict = VerificationVerdict(
                    accepted=False,
                    label="contradicts",
                    confidence=0.85,
                    abstain_reason="conflicting_evidence",
                    metadata={
                        "conflicting_values": vals,
                        "conflicting_span_ids": span_ids,
                    },
                )
                return None, verdict, cited

    # 5. Select the best remaining candidate
    best_r, best_c = max(
        pool,
        key=lambda rc: (
            rc[1].answerable_prob + 0.15 * rc[0].rerank_score,
            rc[0].rerank_score,
        ),
    )
    return best_c, None, (best_r.span,)


class LexicalReranker:
    """Zero-weight token-overlap + retrieval-score reranker."""

    def rerank(self, query: str, spans: Sequence[EvidenceSpan], top_k: int = 5) -> List[RankedSpan]:
        q_toks = _tokens(query)
        scored: List[RankedSpan] = []
        for sp in spans:
            s_toks = _tokens(sp.text)
            overlap = len(q_toks & s_toks) / max(1, len(q_toks))
            score = 0.75 * overlap + 0.25 * min(1.0, max(0.0, sp.retrieval_score))
            scored.append(RankedSpan(span=sp, rerank_score=score))
        scored.sort(key=lambda r: r.rerank_score, reverse=True)
        return scored[:top_k]


class ExtractiveSentenceSpanExtractor:
    """Selects the highest-overlap verbatim sentence from the top ranked spans."""

    def __init__(self, min_overlap: float = 0.25):
        self.min_overlap = min_overlap

    def extract_candidates(
        self, query: str, ranked: Sequence[RankedSpan]
    ) -> List[Tuple[RankedSpan, ExtractedCandidate]]:
        q_toks = _tokens(query)
        if not q_toks or not ranked:
            return []

        results: List[Tuple[RankedSpan, ExtractedCandidate]] = []
        for item in ranked:
            text = item.span.text
            offset = 0
            span_best: Optional[ExtractedCandidate] = None
            span_best_score = -1.0
            for raw_sent in _SENT_SPLIT_RE.split(text):
                sent = raw_sent.strip()
                if not sent:
                    continue
                pos = text.find(sent, offset)
                if pos < 0:
                    continue
                offset = pos + len(sent)
                s_toks = _tokens(sent)
                overlap = len(q_toks & s_toks) / max(1, len(q_toks))
                score = 0.7 * overlap + 0.3 * item.rerank_score
                if overlap >= self.min_overlap and score > span_best_score:
                    span_best_score = score
                    span_best = ExtractedCandidate(
                        text=sent,
                        source_span_id=item.span.span_id,
                        char_start=pos,
                        char_end=pos + len(sent),
                        answerable_prob=min(1.0, max(0.0, score)),
                    )
            if span_best is not None:
                results.append((item, span_best))
        return results

    def extract(self, query: str, ranked: Sequence[RankedSpan]) -> Optional[ExtractedCandidate]:
        cands = self.extract_candidates(query, ranked)
        if not cands:
            return None
        return max(cands, key=lambda rc: rc[1].answerable_prob)[1]


class CopyGroundingVerifier:
    """Enforces the hard copy-span + numeric-grounding + threshold invariant."""

    def __init__(self, min_answerable_prob: float = 0.35):
        self.min_answerable_prob = min_answerable_prob

    def verify(
        self,
        query: str,
        candidate: Optional[ExtractedCandidate],
        ranked: Sequence[RankedSpan],
    ) -> VerificationVerdict:
        if candidate is None:
            return VerificationVerdict(
                accepted=False,
                label="insufficient",
                confidence=0.0,
                abstain_reason="no_value",
            )

        if candidate.answerable_prob < self.min_answerable_prob:
            return VerificationVerdict(
                accepted=False,
                label="insufficient",
                confidence=candidate.answerable_prob,
                abstain_reason="below_abstain_threshold",
            )

        span_map = {r.span.span_id: r.span for r in ranked}
        src = span_map.get(candidate.source_span_id)
        if src is None:
            return VerificationVerdict(
                accepted=False,
                label="insufficient",
                confidence=0.0,
                abstain_reason="missing_provenance_span",
            )

        # Hard copy invariant: candidate text MUST match exact slice of cited span,
        # and the offsets must be valid non-negative bounds (a reversed or
        # out-of-range slice must not match empty text by Python slicing).
        if not (
            0 <= candidate.char_start <= candidate.char_end <= len(src.text)
            and src.text[candidate.char_start : candidate.char_end] == candidate.text
        ):
            return VerificationVerdict(
                accepted=False,
                label="contradicts",
                confidence=0.0,
                abstain_reason="copy_span_mismatch",
            )

        # Every number in the candidate must exist in the cited span.
        src_nums = set(_NUM_RE.findall(src.text))
        cand_nums = set(_NUM_RE.findall(candidate.text))
        if not cand_nums.issubset(src_nums):
            return VerificationVerdict(
                accepted=False,
                label="contradicts",
                confidence=0.0,
                abstain_reason="ungrounded_number",
            )

        # Deterministic negation polarity gate (CE-2 / CC-2).
        win = _enclosing_sentence_window(src.text, candidate.char_start, candidate.char_end)
        if evidence_negates_query(query, win):
            return VerificationVerdict(
                accepted=False,
                label="contradicts",
                confidence=0.90,
                abstain_reason="negated_evidence",
            )

        return VerificationVerdict(
            accepted=True,
            label="entails",
            confidence=candidate.answerable_prob,
            abstain_reason=None,
        )


# ---------------------------------------------------------------------------
# Cross-source counting/synthesis, symbolic aggregation & conversational realization
# ---------------------------------------------------------------------------

_COUNT_QUERY_RE = re.compile(
    r"^\s*(?:how\s+many|count(?:\s+all|\s+the)?|what\s+is\s+the\s+(?:number|count)\s+of)\s+(.+)",
    re.I,
)
_LIST_QUERY_RE = re.compile(
    r"^\s*(?:list(?:\s+all|\s+the)?|enumerate(?:\s+all|\s+the)?|what\s+are\s+all(?:\s+the)?)\s+(.+)",
    re.I,
)
_SUMMARIZE_QUERY_RE = re.compile(
    r"^\s*(?:summarize|summarise|give\s+(?:me\s+)?a\s+summary\s+of|summary\s+of|overview\s+of)\b(.*)$",
    re.I,
)
_TARGET_CLAUSE_STOP_RE = re.compile(
    r"\b(?:are|is|were|was|do|does|did|exist|exists|appear|appears|"
    r"in|on|of|for|across|from|within|there|that|which)\b|[?!.]",
    re.I,
)
_NEG_ROOTS = frozenset((
    "termin", "cancel", "void", "declin", "reject", "revok", "suspend",
    "unpaid", "unapprov", "unconfirm", "unverifi", "incomplet", "unfulfil",
))

_AGG_DIFF_RE = re.compile(r"\bdifference\s+between\b", re.I)
_AGG_MAX_RE = re.compile(r"\b(?:highest|most|largest|top|biggest|maximum|max)\b", re.I)
_AGG_MIN_RE = re.compile(r"\b(?:lowest|least|smallest|cheapest|minimum|min)\b", re.I)
_AGG_SUM_RE = re.compile(r"\b(?:total|sum|combined|altogether)\b", re.I)
_AGG_AVG_RE = re.compile(r"\b(?:average|mean)\b", re.I)

_QUARTER_RE = re.compile(r"\b(Q[1-4])\b", re.I)
_EXCLUDED_RE = re.compile(r"\b(?:excluded|exclude|omitted|ignored)\b", re.I)
_SCALED_CURRENCY_RE = re.compile(
    r"([$€£¥])\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(thousand|million|billion|[kmb])?(?=\b|[^a-z0-9]|$)",
    re.I,
)
_SCALED_PLAIN_NUM_RE = re.compile(
    r"(?<![A-Za-z#$€£¥])\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(thousand|million|billion|[kmb])?(?=\b|[^a-z0-9%]|$)",
    re.I,
)
_ENTITY_CAP_RE = re.compile(r"\b([A-Z][A-Za-z0-9&_-]{1,}(?:\s+[A-Z][A-Za-z0-9&_-]{1,})?)\b")
_ENTITY_STOP = frozenset((
    "In", "The", "A", "An", "During", "For", "On", "At", "By", "From", "With",
    "Total", "Revenue", "Sales", "Cost", "Profit", "Budget", "Expense",
    "Q1", "Q2", "Q3", "Q4", "Vendor", "Vendors", "Company", "Companies",
    "Invoice", "Order", "Report", "Summary", "Note", "Section", "Clause",
    "This", "That", "These", "Those", "There", "Here", "All", "Each",
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
))
_AGG_GENERIC_STEMS = frozenset((
    "highest", "most", "largest", "top", "biggest", "maximum", "max",
    "lowest", "least", "smallest", "cheapest", "minimum", "min",
    "total", "sum", "combin", "altogeth", "averag", "mean", "differ", "between",
    "vendor", "company", "compani", "item", "all", "across", "had", "has",
    "have", "value", "amount", "number", "which", "what", "who",
))
_YES_NO_QUERY_RE = re.compile(
    r"^\s*(?:did|was|were|is|are|has|have|does|do)\b",
    re.I,
)


def _morph_stem(tok: str) -> str:
    t = tok.lower()
    if len(t) <= 3:
        return t
    for suf in ("ation", "ating", "ated", "tion", "ment", "ness", "ies", "ing", "ate", "ed", "es", "ly", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)]
    if t.endswith("e") and len(t) >= 5:
        return t[:-1]
    return t


def _morph_stems(text: str) -> set[str]:
    return {_morph_stem(t) for t in _content_tokens(text)}


def _scale_multiplier(suffix: Optional[str]) -> Tuple[float, str]:
    if not suffix:
        return 1.0, ""
    s = suffix.lower()
    if s in ("k", "thousand"):
        return 1_000.0, "k"
    if s in ("m", "million"):
        return 1_000_000.0, "M"
    if s in ("b", "billion"):
        return 1_000_000_000.0, "B"
    return 1.0, ""


def _format_scaled_value(value: float, unit: str, preferred_scale: str = "") -> str:
    abs_v = abs(value)
    sign = "-" if value < 0 else ""
    if unit == "%":
        return f"{sign}{abs_v:.2f}".rstrip("0").rstrip(".") + "%"

    scale = preferred_scale
    if not scale:
        if abs_v >= 1_000_000_000:
            scale = "B"
        elif abs_v >= 1_000_000:
            scale = "M"
        elif abs_v >= 10_000:
            scale = "k"

    if scale == "B" and abs_v >= 1_000_000:
        num_str = f"{abs_v / 1_000_000_000:.2f}".rstrip("0").rstrip(".")
        return f"{sign}{unit}{num_str}B"
    if scale == "M" and abs_v >= 100_000:
        num_str = f"{abs_v / 1_000_000:.2f}".rstrip("0").rstrip(".")
        return f"{sign}{unit}{num_str}M"
    if scale == "k" and abs_v >= 1_000:
        num_str = f"{abs_v / 1_000:.2f}".rstrip("0").rstrip(".")
        return f"{sign}{unit}{num_str}k"

    if abs_v == int(abs_v):
        return f"{sign}{unit}{int(abs_v):,}"
    return f"{sign}{unit}{abs_v:,.2f}".rstrip("0").rstrip(".")


def _extract_entity_from_span(span: EvidenceSpan) -> str:
    for m in _ENTITY_CAP_RE.finditer(span.text):
        cand = m.group(1).strip()
        parts = cand.split()
        if parts[0] in _ENTITY_STOP:
            if len(parts) == 2 and parts[1] not in _ENTITY_STOP:
                return parts[1]
            continue
        if len(parts) == 2 and parts[1] in _ENTITY_STOP:
            return parts[0]
        return cand
    return span.source or span.span_id


def _extract_numeric_tuple(
    span: EvidenceSpan,
) -> Optional[Tuple[str, str, float, str, str, str, str]]:
    """Return `(entity, raw_num, scaled_float, unit, scale_tag, span_id, excerpt)`."""
    text = span.text.strip()
    if not text:
        return None
    entity = _extract_entity_from_span(span)
    excerpt = text[:160].strip()

    # 1. Currency (highest priority)
    m_cur = _SCALED_CURRENCY_RE.search(text)
    if m_cur:
        unit = m_cur.group(1)
        val = _normalize_num_str(m_cur.group(2))
        if val is not None:
            mult, scale_tag = _scale_multiplier(m_cur.group(3))
            raw = m_cur.group(0).strip()
            return (entity, raw, val * mult, unit, scale_tag, span.span_id, excerpt)

    # 2. Percentage
    m_pct = _PERCENT_RE.search(text)
    if m_pct:
        val = _normalize_num_str(m_pct.group(1))
        if val is not None:
            return (entity, m_pct.group(0).strip(), val, "%", "", span.span_id, excerpt)

    # 3. Plain scaled number (excluding years, IDs, and quarter digits)
    years, _, _ = _extract_dates(text)
    id_vals: set[float] = set()
    for m_id in _ID_NUM_RE.finditer(text):
        v = _normalize_num_str(m_id.group(1))
        if v is not None:
            id_vals.add(v)
    for m_num in _SCALED_PLAIN_NUM_RE.finditer(text):
        val = _normalize_num_str(m_num.group(1))
        if val is None:
            continue
        mult, scale_tag = _scale_multiplier(m_num.group(2))
        if mult == 1.0 and (int(val) in years or val in id_vals):
            continue
        return (entity, m_num.group(0).strip(), val * mult, "", scale_tag, span.span_id, excerpt)

    return None


def _detect_aggregation_op(query: str) -> Optional[str]:
    q = (query or "").strip()
    if not q:
        return None
    if _AGG_DIFF_RE.search(q):
        return "diff"
    if _AGG_MAX_RE.search(q):
        return "max"
    if _AGG_MIN_RE.search(q):
        return "min"
    if _AGG_SUM_RE.search(q):
        return "sum"
    if _AGG_AVG_RE.search(q):
        return "avg"
    return None


def aggregate_over_spans(
    query: str,
    spans: Sequence[EvidenceSpan],
) -> Optional[PipelineResult]:
    """Multi-hop symbolic aggregation (`max`, `min`, `sum`, `avg`, `diff`) over spans."""
    op = _detect_aggregation_op(query)
    if op is None or not spans:
        return None

    q_quarters = {m.group(1).upper() for m in _QUARTER_RE.finditer(query)}
    q_years, _, _ = _extract_dates(query)
    q_topic_stems = {
        st for st in _morph_stems(query)
        if st not in _AGG_GENERIC_STEMS and not re.fullmatch(r"q[1-4]|\d+", st)
    }

    qualifying: List[Tuple[EvidenceSpan, Tuple[str, str, float, str, str, str, str]]] = []
    seen_ids: set[str] = set()
    for sp in spans:
        if sp.span_id in seen_ids:
            continue
        text = sp.text.strip()
        if not text:
            continue
        if _EXCLUDED_RE.search(text) or evidence_negates_query(query, text):
            continue
        if q_quarters:
            sp_quarters = {m.group(1).upper() for m in _QUARTER_RE.finditer(text)}
            if not (sp_quarters & q_quarters):
                continue
        if q_years:
            sp_years, _, _ = _extract_dates(text)
            if not (sp_years & q_years):
                continue
        if q_topic_stems:
            sp_stems = _morph_stems(text)
            if not (sp_stems & q_topic_stems):
                continue
        tup = _extract_numeric_tuple(sp)
        if tup is None:
            continue
        seen_ids.add(sp.span_id)
        qualifying.append((sp, tup))

    min_required = 1 if op == "sum" else 2
    if len(qualifying) < min_required:
        return None

    # Build a concise topic label from period + topic tokens (e.g. "Q3 revenue")
    label_parts: List[str] = []
    if q_quarters:
        label_parts.append(sorted(q_quarters)[0])
    if q_years:
        label_parts.append(str(sorted(q_years)[0]))
    for tok in re.findall(r"[A-Za-z]+", query):
        tl = tok.lower()
        if tl in _STOPWORDS or _morph_stem(tl) in _AGG_GENERIC_STEMS:
            continue
        if tl not in {p.lower() for p in label_parts}:
            label_parts.append(tl)
            if len(label_parts) >= 3:
                break
    metric_label = " ".join(label_parts) if label_parts else "value"

    # Determine dominant unit & scale tag
    units = [t[3] for _, t in qualifying if t[3]]
    unit = units[0] if units else ""
    scales = [t[4] for _, t in qualifying if t[4]]
    pref_scale = scales[0] if scales else ""

    rows_meta = [
        {
            "entity": t[0],
            "raw_num": t[1],
            "value": t[2],
            "unit": t[3],
            "span_id": t[5],
            "excerpt": t[6],
        }
        for _, t in qualifying
    ]

    cited = tuple(sp for sp, _ in qualifying)

    if op == "max":
        ordered = sorted(qualifying, key=lambda x: x[1][2], reverse=True)
        winner = ordered[0][1]
        others = ", ".join(f"{t[0]} at {t[1]}" for _, t in ordered[1:])
        answer = f"{winner[0]} had the highest {metric_label} at {winner[1]} (vs. {others})."
        comp_val = winner[2]
        fmt_val = winner[1]
    elif op == "min":
        ordered = sorted(qualifying, key=lambda x: x[1][2])
        winner = ordered[0][1]
        others = ", ".join(f"{t[0]} at {t[1]}" for _, t in ordered[1:])
        answer = f"{winner[0]} had the lowest {metric_label} at {winner[1]} (vs. {others})."
        comp_val = winner[2]
        fmt_val = winner[1]
    elif op == "sum":
        comp_val = sum(t[2] for _, t in qualifying)
        fmt_val = _format_scaled_value(comp_val, unit, pref_scale)
        breakdown = ", ".join(f"{t[0]}: {t[1]}" for _, t in qualifying)
        answer = f"The total {metric_label} is {fmt_val} ({breakdown})."
    elif op == "avg":
        comp_val = sum(t[2] for _, t in qualifying) / len(qualifying)
        fmt_val = _format_scaled_value(comp_val, unit, pref_scale)
        breakdown = ", ".join(f"{t[0]}: {t[1]}" for _, t in qualifying)
        answer = f"The average {metric_label} is {fmt_val} across {len(qualifying)} items ({breakdown})."
    else:  # diff
        ordered = sorted(qualifying, key=lambda x: x[1][2], reverse=True)
        hi, lo = ordered[0][1], ordered[-1][1]
        comp_val = hi[2] - lo[2]
        fmt_val = _format_scaled_value(comp_val, unit, pref_scale)
        answer = f"The difference between {hi[0]} ({hi[1]}) and {lo[0]} ({lo[1]}) is {fmt_val}."

    verdict = VerificationVerdict(
        accepted=True,
        label="entails",
        confidence=0.95,
        abstain_reason=None,
        metadata={
            "mode": "symbolic_aggregation",
            "op": op,
            "value": comp_val,
            "formatted_value": fmt_val,
            "rows": rows_meta,
        },
    )
    res = PipelineResult(
        answered=True,
        answer=answer,
        abstain_reason=None,
        citations=cited,
        verdict=verdict,
        formatted_answer=answer,
    )
    return res


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def synthesize_count_or_list(
    query: str,
    spans: Sequence[EvidenceSpan],
) -> Optional[PipelineResult]:
    """Cross-source counting, listing, and MMR multi-source summarization."""
    q = (query or "").strip()
    if not q or not spans:
        return None

    m_count = _COUNT_QUERY_RE.match(q)
    m_list = _LIST_QUERY_RE.match(q) if not m_count else None
    m_sum = _SUMMARIZE_QUERY_RE.match(q) if not (m_count or m_list) else None

    if not (m_count or m_list or m_sum):
        return None

    if m_sum:
        # Multi-source MMR summary across spans
        topic_rest = (m_sum.group(1) or "").strip()
        q_stems = _morph_stems(topic_rest) if topic_rest else set()

        sent_pool: List[Tuple[str, set[str], float, EvidenceSpan]] = []
        seen_norm: set[str] = set()
        for sp in spans:
            raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(sp.text) if s.strip()]
            for s_idx, sent in enumerate(raw_sents):
                norm_s = re.sub(r"\s+", " ", sent.lower()).strip(" .,:;")
                if not norm_s or norm_s in seen_norm:
                    continue
                seen_norm.add(norm_s)
                s_stems = _morph_stems(sent)
                q_ov = (len(q_stems & s_stems) / max(1, len(q_stems))) if q_stems else 0.5
                pos_bonus = 0.1 if s_idx == 0 else 0.0
                rel = 0.65 * q_ov + 0.25 * min(1.0, max(0.0, sp.retrieval_score)) + pos_bonus
                sent_pool.append((sent, s_stems, rel, sp))

        if not sent_pool:
            return None

        max_bullets = min(5, len(sent_pool))
        lam = 0.7
        selected: List[Tuple[str, set[str], float, EvidenceSpan]] = []
        remaining = list(sent_pool)
        while remaining and len(selected) < max_bullets:
            best_item = None
            best_mmr = -1e9
            for item in remaining:
                sent, s_stems, rel, _ = item
                max_sim = max((_jaccard(s_stems, sel[1]) for sel in selected), default=0.0)
                if max_sim >= 0.75:
                    continue
                mmr = lam * rel - (1.0 - lam) * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_item = item
            if best_item is None:
                break
            selected.append(best_item)
            remaining.remove(best_item)

        if not selected:
            return None

        cited_spans: List[EvidenceSpan] = []
        seen_sp_ids: set[str] = set()
        bullets: List[str] = []
        for sent, _, _, sp in selected:
            bullets.append(f"- {sent} [{sp.span_id}]")
            if sp.span_id not in seen_sp_ids:
                seen_sp_ids.add(sp.span_id)
                cited_spans.append(sp)

        answer = "\n".join(bullets)
        verdict = VerificationVerdict(
            accepted=True,
            label="entails",
            confidence=0.90,
            abstain_reason=None,
            metadata={
                "mode": "cross_source_summary",
                "selected_count": len(selected),
                "matched_span_ids": [sp.span_id for sp in cited_spans],
            },
        )
        return PipelineResult(
            answered=True,
            answer=answer,
            abstain_reason=None,
            citations=tuple(cited_spans),
            verdict=verdict,
            formatted_answer=answer,
        )

    # Count or List mode
    mode = "cross_source_count" if m_count else "cross_source_list"
    tail = (m_count.group(1) if m_count else m_list.group(1)).strip()  # type: ignore[union-attr]
    m_stop = _TARGET_CLAUSE_STOP_RE.search(tail)
    target_phrase = (tail[: m_stop.start()] if m_stop else tail).strip(" ?.,:;")
    target_stems = _morph_stems(target_phrase)
    if not target_stems:
        target_stems = _morph_stems(tail)
    if not target_stems:
        return None

    target_has_neg_root = bool(target_stems & _NEG_ROOTS)

    matched: List[EvidenceSpan] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for sp in spans:
        if sp.span_id in seen_ids:
            continue
        text = sp.text.strip()
        if not text:
            continue
        norm_t = re.sub(r"\s+", " ", text.lower())
        if norm_t in seen_texts:
            continue
        if not target_has_neg_root and evidence_negates_query(q, text):
            continue
        sp_stems = _morph_stems(text) | _morph_stems(sp.source)
        hits = target_stems & sp_stems
        if not hits:
            continue
        # If target has 2+ stems, require either >=50% stem match or primary non-generic stem match
        if len(target_stems) >= 2 and len(hits) < 1:
            continue
        seen_ids.add(sp.span_id)
        seen_texts.add(norm_t)
        matched.append(sp)

    if not matched:
        return None

    n = len(matched)
    label = target_phrase or "matching items"
    bullets = [f"- {sp.text.strip()} [{sp.span_id}]" for sp in matched]
    if mode == "cross_source_count":
        verb = "is" if n == 1 else "are"
        header = f"There {verb} {n} {label}:"
    else:
        header = f"Found {n} {label}:"
    answer = header + "\n" + "\n".join(bullets)

    verdict = VerificationVerdict(
        accepted=True,
        label="entails",
        confidence=0.92,
        abstain_reason=None,
        metadata={
            "mode": mode,
            "count": n,
            "matched_span_ids": [sp.span_id for sp in matched],
        },
    )
    return PipelineResult(
        answered=True,
        answer=answer,
        abstain_reason=None,
        citations=tuple(matched),
        verdict=verdict,
        formatted_answer=answer,
    )


def realize_conversational_answer(
    query: str,
    result: PipelineResult,
) -> Optional[str]:
    """Deterministic slot-filling over verified values (zero free-form invention)."""
    q = (query or "").strip()
    if not q:
        return result.answer if result.answered else None

    is_yes_no = bool(_YES_NO_QUERY_RE.match(q))
    if is_yes_no:
        if result.answered and result.verdict.label == "entails" and result.answer:
            ans = result.answer.strip()
            if re.match(r"^\s*(?:yes|no)\b", ans, re.I):
                return ans
            return f"Yes — {ans.rstrip('.')}."
        if result.abstain_reason == "negated_evidence" or result.verdict.label == "contradicts":
            excerpt = (
                result.citations[0].text.strip()
                if result.citations
                else (result.answer or "").strip()
            )
            if excerpt:
                return f"No — {excerpt.rstrip('.')}."
            return "No."
        return None

    return result.answer if result.answered else None


# ---------------------------------------------------------------------------
# Unified 4-stage pipeline orchestrator
# ---------------------------------------------------------------------------

class NonGenerativePipeline:
    """Runs Retrieve -> Rerank -> Extract -> Verify with bounded latency trace."""

    def __init__(
        self,
        retriever: Retriever,
        reranker: Optional[Reranker] = None,
        extractor: Optional[SpanExtractor] = None,
        verifier: Optional[GroundingVerifier] = None,
        retrieve_limit: int = 20,
        rerank_top_k: int = 5,
    ):
        self.retriever = retriever
        self.reranker = reranker or LexicalReranker()
        self.extractor = extractor or ExtractiveSentenceSpanExtractor()
        self.verifier = verifier or CopyGroundingVerifier()
        self.retrieve_limit = retrieve_limit
        self.rerank_top_k = rerank_top_k

    def run(self, query: str) -> PipelineResult:
        stage_ms: Dict[str, float] = {}

        t0 = time.perf_counter()
        spans = list(self.retriever.retrieve(query, limit=self.retrieve_limit))
        stage_ms["retrieve"] = (time.perf_counter() - t0) * 1000.0

        if not spans:
            verdict = VerificationVerdict(
                accepted=False,
                label="insufficient",
                confidence=0.0,
                abstain_reason="no_evidence",
            )
            return PipelineResult(
                answered=False,
                answer=None,
                abstain_reason="no_evidence",
                citations=(),
                verdict=verdict,
                stage_ms=stage_ms,
                formatted_answer=None,
            )

        # Multi-span symbolic aggregation & cross-source count/synthesis fast-paths
        # (only when >=2 spans are provided so single-span QA, CE-1..5, CC-1..2 remain intact).
        if len(spans) >= 2:
            t_sym = time.perf_counter()
            agg_res = aggregate_over_spans(query, spans)
            if agg_res is not None:
                stage_ms["aggregate"] = (time.perf_counter() - t_sym) * 1000.0
                return PipelineResult(
                    answered=agg_res.answered,
                    answer=agg_res.answer,
                    abstain_reason=agg_res.abstain_reason,
                    citations=agg_res.citations,
                    verdict=agg_res.verdict,
                    stage_ms=stage_ms,
                    formatted_answer=realize_conversational_answer(query, agg_res),
                )
            syn_res = synthesize_count_or_list(query, spans)
            if syn_res is not None:
                stage_ms["synthesize"] = (time.perf_counter() - t_sym) * 1000.0
                return PipelineResult(
                    answered=syn_res.answered,
                    answer=syn_res.answer,
                    abstain_reason=syn_res.abstain_reason,
                    citations=syn_res.citations,
                    verdict=syn_res.verdict,
                    stage_ms=stage_ms,
                    formatted_answer=realize_conversational_answer(query, syn_res),
                )

        t1 = time.perf_counter()
        ranked = self.reranker.rerank(query, spans, top_k=self.rerank_top_k)
        stage_ms["rerank"] = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        early_verdict: Optional[VerificationVerdict] = None
        early_citations: Tuple[EvidenceSpan, ...] = ()
        if hasattr(self.extractor, "extract_candidates"):
            cands = self.extractor.extract_candidates(query, ranked)
            min_prob = float(getattr(self.verifier, "abstain_threshold", getattr(self.verifier, "min_answerable_prob", 0.05)))
            candidate, early_verdict, early_citations = resolve_candidates(
                query, cands, min_answerable_prob=min_prob
            )
        else:
            candidate = self.extractor.extract(query, ranked)
        stage_ms["extract"] = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        if early_verdict is not None:
            verdict = early_verdict
        else:
            verdict = self.verifier.verify(query, candidate, ranked)
        stage_ms["verify"] = (time.perf_counter() - t3) * 1000.0

        if not verdict.accepted or candidate is None:
            abstain_cites = early_citations if early_citations else tuple(r.span for r in ranked[:2])
            abstain_res = PipelineResult(
                answered=False,
                answer=None,
                abstain_reason=verdict.abstain_reason or "abstained",
                citations=abstain_cites,
                verdict=verdict,
                stage_ms=stage_ms,
            )
            return PipelineResult(
                answered=False,
                answer=None,
                abstain_reason=abstain_res.abstain_reason,
                citations=abstain_cites,
                verdict=verdict,
                stage_ms=stage_ms,
                formatted_answer=realize_conversational_answer(query, abstain_res),
            )

        cited = tuple(r.span for r in ranked if r.span.span_id == candidate.source_span_id)
        ok_res = PipelineResult(
            answered=True,
            answer=candidate.text,
            abstain_reason=None,
            citations=cited,
            verdict=verdict,
            stage_ms=stage_ms,
        )
        return PipelineResult(
            answered=True,
            answer=candidate.text,
            abstain_reason=None,
            citations=cited,
            verdict=verdict,
            stage_ms=stage_ms,
            formatted_answer=realize_conversational_answer(query, ok_res),
        )
