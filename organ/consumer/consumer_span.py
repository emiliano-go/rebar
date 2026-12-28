"""Minimal-span extractive view of a consumer answer.

The consumer's normal answer is explanatory prose (useful for a chat
reply).  Extractive QA callers ask for the phrase itself; this module
returns such a phrase only when the answer text contains a clear,
question-shaped span, otherwise abstains rather than guessing.

The reader here is the episodic typed extractor
(:mod:`episodic_scoring`), not a ladder of per-question regexes: the
question's asked type (``_want``) decides which surface form to read
(``_typed_value`` / ``_fits``), and the generic named/entity/residual
readers cover the shapes that have no single type.  A sentence is read
only when it shares at least one content stem with the question, and the
boundary is refined afterwards by :func:`answer_select.refine`.
"""
from core_py.loud import fell_back as _fell_back
import re

try:
    from . import episodic_scoring as ES
    from . import episodic_extract as EE
    from .consumer_text import md_clean
except ImportError:  # flat import path (script/test)
    import episodic_scoring as ES
    import episodic_extract as EE
    from consumer_text import md_clean

_STOP = set(
    "what which who whom whose when where why how did do does is are was were "
    "be been being a an the of to in on at for from by with as and or that "
    "this these those it its he she they them his her their i we you my our "
    "about into over under after before during through between can could "
    "would should will".split())


def _content(text):
    return [w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if w not in _STOP and len(w) > 2]


def _best_sentence(question, text):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
             if s.strip()]
    if not sents:
        return text
    qc = set(_content(question))
    scored = [(len(qc & set(_content(s))), -i, s)
              for i, s in enumerate(sents)]
    scored.sort(reverse=True)
    return scored[0][2]


def _clean(value):
    value = value.strip(" ,;")
    if value.endswith(".") and not re.search(r"[A-Z]\.$", value):
        value = value.rstrip(".")
    return value


def _refine(question, value):
    """Boundary refinement lives in the selection stage; never fail a span on it."""
    try:
        from . import answer_select as _as
    except ImportError:
        import answer_select as _as
    try:
        return _as.refine(question, value)
    except Exception:
        _fell_back()
        return value


# ------------------------------------------------------------- typed ladder

def _copula_subject(sent):
    """The subject of a definitional copula: 'A Turing machine is ...'."""
    m = re.match(r"^\s*((?:A|An|The)\s+[^.;:!?]{1,70}?)\s+"
                 r"(?:is|are|was|were)\b", sent)
    return m.group(1).strip() if m else None


def _copula_object(sent):
    """The object of a copula: 'The population is 3,792,621.'."""
    m = re.search(r"\b(?:is|are|was|were|equals?)\s+"
                  r"((?:the\s+)?[\d][\d,.]*(?:\s*[A-Za-z%]+)?)", sent)
    return m.group(1).strip() if m else None


def _called(sent):
    """The thing a sentence says something is called/named/known as."""
    m = re.search(r"\b(?:called|named|known as|referred to as|termed)\s+"
                  r"(?:the\s+|a\s+|an\s+)?([A-Za-z][^.;,]{2,60})", sent)
    return m.group(1).strip() if m else None


def _meaning(sent, question):
    """The meaning of the word the question asks about."""
    mq = re.search(r"\bmeaning of (?:the )?(?:word|term|name)?\s*['\"]?"
                   r"([a-z][a-z'-]+)", question, re.I)
    if not mq:
        return None
    m = re.search(r'\b(?:means?|to mean)\s+["\u201c]?([^"\u201d.;]+)', sent,
                  re.I)
    if not m:
        return None
    if mq.group(1).lower() not in sent[:m.start()].lower():
        return None
    return m.group(1).strip()


def _examples(sent, question):
    """The listed examples when the question asks for one (not for a non-one)."""
    if re.search(r"\bnot\s+(?:an?\s+)?examples?\b", question, re.I):
        return None
    mq = re.search(r"\bexample of (?:an? )?([a-z][a-z-]+)", question, re.I)
    if not mq:
        return None
    m = re.search(r"\b(?:The\s+)?([^.]{5,200}?)\s+are examples?\b[^.]*", sent,
                  re.I)
    if not m:
        return None
    if mq.group(1).lower() not in m.group(0).lower():
        return None
    return m.group(1).strip()


def _list_category(sent, question):
    """'Its counties of A, B and C are ...' for 'What are A, B and C?'."""
    if not question.lower().startswith("what are "):
        return None
    asked = set(_content(question)) - {"what"}
    if not asked:
        return None
    m = re.search(r"\b(?:Its|The)\s+([a-z]+)\s+of\s+([^.]+?)\s+are\b", sent,
                  re.I)
    if not m:
        return None
    if not asked <= set(_content(m.group(2))):
        return None
    return m.group(1)


def _number(sent):
    """A single number in the sentence, with its source surface (commas kept)."""
    nums = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", sent)
    return nums[0] if len(nums) == 1 else None


def _place(sent):
    """A place phrase: a capitalised prepositional object first, then a name."""
    for m in re.finditer(
            r"\b(?:in|at|on|near|from|to|inside|under|by)\s+"
            r"((?:the|a|an)\s+)?([A-Z][A-Za-z0-9'&.-]*"
            r"(?:\s+(?:[A-Z][A-Za-z0-9'&.-]*|of|the|de|del))*)", sent):
        obj = (m.group(2) or "").strip()
        if obj and not re.fullmatch(r"\d+", obj):
            return obj
    ents = ES._entities(sent)
    return ents[0] if ents else None


_MEASURE = re.compile(
    r"\b(?:population|area|height|length|width|depth|elevation|altitude|"
    r"number|count|total|percent|percentage|age|capacity|distance|weight)\b",
    re.I)


def _overlap(value, terms):
    stems = set(ES._stem_seq(value))
    return bool(stems & set(terms))


def _abbrev(sent):
    m = re.search(r"\b(?:abbreviated|shortened|short for|stands? for)\s+"
                  r"(?:(?:as|to)\s+)?([A-Za-z0-9][A-Za-z0-9.'-]*)", sent,
                  re.I)
    return m.group(1) if m else None


def _typed(question, sent, terms):
    """The first plausible typed phrase of one sentence, or None.

    The question's own naming of a shape picks the reader (abbreviation,
    definition, meaning, example, list); after that the asked type owns the
    sentence (strict want, place, person, name), then the numeric/copula and
    the named reader.  This is type-driven: no branch is written for a
    benchmark question, and the extractor closes every shape it cannot read.
    """
    want = ES._want(question)
    qtype = ES._qtype(question)
    ql = question.lower()
    if "abbreviat" in ql:
        v = _abbrev(sent)
        if v:
            return v
    if re.search(r"\bterm for\b", ql):
        v = _copula_subject(sent)
        if v:
            return v
    if re.search(r"\bmeaning of\b", ql):
        v = _meaning(sent, question)
        if v:
            return v
    if re.search(r"\bexamples?\b", ql):
        # a negated example question has no answer here: returning the list
        # would answer the opposite of what was asked
        return _examples(sent, question)
    if ql.startswith("what are "):
        v = _list_category(sent, question)
        if v:
            return v
    typed = ES._typed_value(sent, want, terms, question)
    if typed and ES._fits(typed, want):
        return typed
    if want == "place" or qtype == "where":
        v = _place(sent)
        if v:
            return v
    if want == "person" or qtype == "who":
        ents = ES._entities(sent)
        if ents:
            return ents[0]
    if re.search(r"\b(?:name|called|known as)\b", ql):
        v = _called(sent)
        if v and (v[:1].isupper() or _overlap(v, terms)):
            return v
    if _MEASURE.search(question):
        v = _copula_object(sent) or _number(sent)
        if v:
            return v
    v = _copula_object(sent)
    if v and _overlap(v, terms):
        return v
    v = ES._named_answer(sent, terms)
    if v:
        return v
    return _number(sent)


def minimal_span(question, value):
    """The phrase answering question inside value, or None."""
    if not isinstance(value, str):
        return None
    body = re.sub(r"^\*\*[^*]+\*\*\s*", "", value).strip()
    body = re.split(r"\n- From \*|\n\nWant to know about", body)[0].strip()
    if not body:
        return None
    terms = ES._qterms(question)
    want = ES._want(question)
    qtype = ES._qtype(question)
    # An answer the reader already reduced to a typed phrase is final: it is
    # short, it fits the asked type, and re-reading it as prose would only
    # lose it (its sentence no longer carries the question's words).
    short = _clean(body)
    # A phrase, not a sentence: a finite verb with more than a determiner
    # around it means this is prose to read, not a value to pass through.
    phrase = not (len(short.split()) > 2 and re.search(
        r"\b(?:is|are|was|were|has|have|had|do|does|did|can|could|will|"
        r"would|should)\b", short, re.I))
    if (phrase and len(short.split()) <= 5 and ES._fits(short, want)
            and EE._plausible(short, qtype, question, terms)):
        return _drop_det(short)
    sent = _best_sentence(question, md_clean(body))
    if not terms or not (set(ES._stem_seq(sent)) & set(terms)):
        # no shared subject: the sentence is not about the question, so any
        # phrase read out of it would be a coincidence
        return None
    v = _typed(question, sent, terms)
    if not v:
        return None
    v = _clean(v)
    v = _refine(question, v)
    v = _drop_det(v)
    if not v or len(v.split()) > 20 or v == sent.strip():
        return None
    if not EE._plausible(v, qtype, question, terms):
        return None
    return v


def _drop_det(v):
    """A leading possessive is not part of the answer: 'Its counties' -> 'counties'."""
    return re.sub(r"^(?:its|their|his|her)\s+", "", v, flags=re.I).strip()
