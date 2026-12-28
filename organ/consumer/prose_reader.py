"""Prose-mode typed sentence reader.

The episodic reader in :mod:`episodic_scoring` was written for transcript
turns: dated, speaker-tagged windows scored against a question.  A prose
archive (a SQuAD paragraph, a Wikipedia section) is the same reading problem
without the turn metadata, and the typed extraction ladder - ``_want`` /
``_fits`` / ``_typed_value`` / ``_entities`` / ``_named_answer`` /
``_residual`` - is what actually finds an answer phrase inside a sentence.

This module is the prose port of that reader, with the one thing the turn
reader could not have: a **coverage support gate**.  A sentence may contain
one capitalised name and still be about something else entirely; requiring
that the sentence carries a large share of the question's own content stems
is what turns "extract the best-looking phrase" into "answer, or abstain".
The default ``tau`` is 0.7, the value measured on a dev split disjoint from
the reported benchmark slices: at 0.7 the reader answered at EM 5.5 with
P-none 78.9 on that split (the research prototype measured 5.7 / 80.5).

Set ``REBAR_PROSE_READER=0`` to disable, ``REBAR_PROSE_TAU`` to override the
gate (for a paired measurement only - the reported slices are never the
place a threshold is chosen).
"""
import os
import re

try:
    from . import episodic_scoring as ES
    from . import episodic_extract as EE
    from .consumer_text import body_of, md_clean
except ImportError:  # flat import path (script/test)
    import episodic_scoring as ES
    import episodic_extract as EE
    from consumer_text import body_of, md_clean

try:
    from ..policy_config import value as _policy_value
except ImportError:  # flat import path (script/test)
    from policy_config import value as _policy_value

#: Versioned in configs/runtime_policy.json (provenance: dev split disjoint
#: from reported benchmark slices).  Neutral fallback is 0.5.
DEFAULT_TAU = float(_policy_value("prose_reader", "tau_default", 0.5))


def enabled():
    return str(os.environ.get("REBAR_PROSE_READER") or "1").strip() != "0"


def tau():
    raw = os.environ.get("REBAR_PROSE_TAU")
    if raw in (None, ""):
        return DEFAULT_TAU
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return DEFAULT_TAU


def support(question, sentence, terms=None):
    """Fraction of the question's content stems the sentence carries.

    This is the support gate's measure.  It is deliberately a share, not a
    sum: a long sentence that repeats one question word must not outrank a
    short one that answers it, and a sentence that carries half the question
    is not evidence for the half it lacks.
    """
    terms = terms if terms is not None else ES._qterms(question)
    if not terms:
        return 0.0
    stems = set(ES._stem_seq(sentence))
    return len([t for t in terms if t in stems]) / float(len(terms))


def _sentences(text):
    """Sentence units of a span body, with markdown decoration removed."""
    return ES._sentences(md_clean(str(text or "")))


def _idf(sents, terms):
    df = {}
    for s in sents:
        for st in set(ES._stem_seq(s)):
            if st in terms:
                df[st] = df.get(st, 0) + 1
    n = max(1, len(sents))
    return {st: 1.0 + n / (1.0 + df.get(st, 0)) for st in terms}


def _texts(spans):
    out = []
    for sp in spans or ():
        text = sp[0] if isinstance(sp, (tuple, list)) and sp else sp
        if not isinstance(text, str):
            continue
        out.append(body_of(text))
    return out


def rank(question, spans):
    """Sentences of the evidence, best first, with their support.

    Returns ``[(support, score, sentence)]`` sorted by reader score.  The
    caller keeps the support gate explicit, so a diagnostic can see what a
    sentence would have needed instead of only that it was rejected.
    """
    terms = ES._qterms(question)
    if not terms:
        return []
    sents = []
    for text in _texts(spans):
        sents.extend(_sentences(text))
    if not sents:
        return []
    idf = _idf(sents, terms)
    qt = ES._qtype(question)
    out = []
    for s in sents:
        out.append((support(question, s, terms),
                    ES._score(s, terms, idf, {}, question, qt), s))
    out.sort(key=lambda row: (-row[1], -row[0]))
    return out


def _refine(value, sentence, terms):
    """Boundary refinement for a typed candidate.

    The extractor is good at finding the phrase and careless about where it
    stops: a value keeps a prepositional tail ("Hereford in 1050"), a leading
    possessive ("Its counties") or a trailing clause.  Refinement is
    type-agnostic and only removes what cannot be part of the answer: a
    dangling tail after the head, surrounding quotes, list furniture.
    """
    v = ES._trim(value, 16)
    v = re.sub(r"^[\"\u201c\u201d'`]+|[\"\u201c\u201d'`]+$", "", v).strip()
    v = re.sub(r"^(?:its|their|his|her|the|a|an)\s+", "", v, flags=re.I)
    # a tail introduced by a preposition is not part of the head when the
    # tail is a date, a number or a bare common noun: "Hereford in 1050"
    # answers with Hereford, not with the year.
    v = re.split(r"\s+(?:in|on|at|during|from|by)\s+"
                 r"(?:\d|the\s+\d|January|February|March|April|May|June|July|"
                 r"August|September|October|November|December)\b", v)[0]
    v = re.sub(r"[\s,;:.!?]+$", "", v)
    return v.strip()


def _place(sentence):
    """The place phrase of a sentence: a capitalised prepositional object
    first, then a capitalised name that is not merely the sentence's first
    word."""
    for m in re.finditer(
            r"\b(?:in|at|on|near|from|to|inside|under|by)\s+"
            r"((?:the|a|an)\s+)?([A-Z][A-Za-z0-9'&.-]*"
            r"(?:\s+(?:[A-Z][A-Za-z0-9'&.-]*|of|the|de|del))*)", sentence):
        obj = (m.group(2) or "").strip()
        if obj and not re.fullmatch(r"\d+", obj):
            return obj
    ents = ES._entities(sentence)
    return ents[0] if ents else None


def _person(sentence, terms):
    ents = ES._entities(sentence)
    if not ents:
        return None
    stems = set(ES._stem_seq(sentence))
    focus = []
    low = sentence.lower()
    try:
        from .episodic_turns import _lit_positions
    except ImportError:
        from episodic_turns import _lit_positions
    for st, w in (terms or {}).items():
        if st in stems:
            focus.extend(_lit_positions(low, w.lower()))
    if not focus:
        return ents[0]
    return min(ents, key=lambda e: min(
        (abs(low.find(e.lower()) - p) for p in focus), default=500))


def propose(sentence, question, terms):
    """The typed answer phrase of one sentence, or None.

    The ladder is the episodic extractor's, in the order that respects the
    asked type: a strict want owns the sentence; a named/place/person shape
    is read from its own surface form; the general extractor and the
    residual come last.
    """
    want = ES._want(question)
    qtype = ES._qtype(question)
    place_q = bool(re.search(
        r"\b(?:what|which)\s+(?:city|country|state|province|region|town|"
        r"county|place)\b|^\s*where\b", question, re.I))
    typed = ES._typed_value(sentence, want, terms, question)
    if typed and ES._fits(typed, want):
        return typed
    if want == "place" or qtype == "where" or place_q:
        v = _place(sentence)
        if v:
            return v
    if want == "person" or qtype == "who":
        v = _person(sentence, terms)
        if v:
            return v
    v = ES._named_answer(sentence, terms)
    if v:
        return v
    v = EE._extract(sentence, question, qtype, terms)
    if v:
        return v
    return ES._residual(sentence, terms)


def read(question, spans, tau_override=None):
    """The best grounded answer phrase over ``spans``, or None.

    A sentence is a candidate only when its support is at least ``tau``;
    among those the reader score decides.  Every candidate is refined and
    checked by the episodic plausibility gate, so an extraction made only of
    question words or archive chrome is not an answer.
    """
    limit = tau() if tau_override is None else tau_override
    terms = ES._qterms(question)
    ranked = rank(question, spans)
    top = ranked[0][1] if ranked else 0.0
    for cov, score, sentence in ranked:
        if cov < limit:
            continue
        value = propose(sentence, question, terms)
        if not value:
            continue
        value = _refine(value, sentence, terms)
        if not value or len(value.split()) > 20 or value == sentence.strip():
            continue
        if not EE._plausible(value, ES._qtype(question), question, terms):
            continue
        return {"value": value, "sentence": sentence,
                "support": round(cov, 4), "score": round(score, 4),
                "margin": round((top - score) / top, 4) if top > 0 else 0.0}
    return None
