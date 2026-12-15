"""Minimal-span extractive view of a consumer answer.

The consumer's normal answer is explanatory prose (useful for a chat
reply).  Extractive QA callers ask for the phrase itself; this module
returns such a phrase only when the answer text contains a clear,
question-shaped span, otherwise abstains rather than guessing.
"""
import re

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


def minimal_span(question, value):
    """The phrase answering question inside value, or None."""
    if not isinstance(value, str):
        return None
    body = re.sub(r"^\*\*[^*]+\*\*\s*", "", value).strip()
    body = re.split(r"\n- From \*|\n\nWant to know about", body)[0].strip()
    if not body:
        return None
    ql = question.lower().strip()
    qcontent = set(_content(question))
    sent = _best_sentence(question, body)

    def overlaps(v):
        return bool(set(_content(v)) & qcontent)

    if re.search(r"\b(?:abbreviated|shortened|short for|stand(?:s)? for)\b",
                 ql):
        m = re.search(
            r"\b(?:abbreviated|shortened)\s+(?:(?:as|to)\s+)?"
            r"([A-Za-z0-9][A-Za-z0-9.'-]*)", body, re.I)
        if m:
            return _clean(m.group(1))
    if re.search(r"\b(?:name|term|known as|called)\b", ql):
        m = re.search(
            r"\b(?:called|named|known as|referred to as|termed)\s+"
            r"(?:(?:the|a|an)\s+)?([A-Za-z][A-Za-z0-9.' -]{2,40}?)"
            r"(?=\s+(?:of|in|on|for|that|which|is|was|are|were)\b|[,.;]|$)",
            body, re.I)
        if m:
            v = _clean(m.group(1))
            if v[:1].isupper() or overlaps(v):
                return v
    if "population" in ql:
        m = re.search(
            r"\bpopulation\b[^.]{0,80}?\b(?:is|was|of)\s+([\d,]+)",
            body, re.I)
        if m:
            return m.group(1).rstrip(",")
    mq = re.search(
        r"\bmeaning of (?:the )?(?:word|term|name)?\s*['\"]?"
        r"([a-z][a-z'-]+)", ql)
    if mq:
        m = re.search(r'\bto mean\s+["\u201c]?([^"\u201d.;]+)', body, re.I)
        if m and mq.group(1) in body[:m.start()].lower():
            return _clean(m.group(1))
    mq = re.search(r"\bexample of (?:an? )?([a-z][a-z-]+)", ql)
    if mq and not re.search(r"\bnot\s+(?:an?\s+)?examples?\b", ql):
        m = re.search(
            r"\b(?:The\s+)?([^.]{5,200}?)\s+are examples?\b[^.]*",
            body, re.I)
        if m and mq.group(1) in m.group(0).lower():
            return _clean(m.group(1))
    if ql.startswith("what are "):
        m = re.search(
            r"\b(?:Its|The)\s+([a-z]+)\s+of\s+([^.]+?)\s+are\b",
            body, re.I)
        if m and qcontent and qcontent <= set(_content(m.group(2))):
            return _clean(m.group(1))
    if ql.startswith("where"):
        mrel = re.search(
            r"\bwhere\s+(?:was|is|were|are)\s+.*?\b([a-z]+)\s+of\s*\?", ql)
        if mrel:
            m = re.search(
                r"\b%s\s+of\s+(?:the\s+)?"
                r"([A-Z][A-Za-z0-9.'-]*(?:\s+[A-Z][A-Za-z0-9.'-]*){0,3})"
                % re.escape(mrel.group(1)), body)
            if m:
                return _clean(m.group(1))
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            if not qcontent or not qcontent <= set(_content(sentence)):
                continue
            m = re.search(
                r"\b(?:in|on|at|near)\s+((?:the\s+)?"
                r"[A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,3})",
                sentence)
            if m:
                value = _clean(m.group(1))
                if value.lower().startswith("the "):
                    value = value[4:]
                if value:
                    return value
    if re.search(r"\bterm for\b", ql):
        m = re.match(
            r"^\s*(A|An|The)\s+([^.]{2,60}?)\s+(?:is|are|was|were)\b",
            sent)
        if m:
            v = (m.group(1) + " " + m.group(2)).strip(" ,.;")
            if overlaps(v):
                return v
    return None
