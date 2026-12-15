"""Personal-memory span reader over an ingested dated archive.

Personal-history questions ("what degree did I graduate with", "how many
pages have I read") usually have no local definition in the archive; the
answer is a phrase in the user's own sessions. This reader finds the
strongest sentence by content-word overlap and extracts a single
question-shaped phrase. It requires at least five content words in
common, and abstains when the question is not personal or when no
candidate span can be formed.
"""
import re

MIN_OVERLAP = 5

_STOP = set(
    "what which who whom whose when where why how did do does is are was were "
    "be been being a an the of to in on at for from by with as and or that "
    "this these those it its he she they them his her their i we you my our "
    "about into over under after before during through between can could "
    "would should will have has had done".split())

_DATE_RE = re.compile(
    r"\b(?:\d{1,2}:\d{2}\s*(?:am|pm)?"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:January|February|March|April|"
    r"May|June|July|August|September|October|November|December)"
    r"(?:\s+\d{4})?"
    r"|(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2}(?:,?\s+\d{4})?"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d+\s+(?:days?|weeks?|months?|years?|hours?|minutes?)"
    r"|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"\s+(?:days?|weeks?|months?|years?|hours?|minutes?))", re.I)

_NUM_RE = re.compile(
    r"\b(?:\d[\d,]*(?:\.\d+)?"
    r"|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s+(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?|times?"
    r"|items?|points?|percent|%|dollars?|\$|pounds?))?", re.I)

_CAP_RE = re.compile(
    r"\b(?:[A-Z][a-z]+(?:\s+(?:of|the|de|van|von)?\s*[A-Z][a-z]+){0,3})\b")

_PERSONAL_RE = re.compile(
    r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|we|we're|we've|our|us)\b", re.I)

_EXPLICIT_PATTERNS = [
    (r"\b(?:called|named|known as|referred to as)\s+"
     r"([A-Za-z][A-Za-z0-9.' -]{2,40}?)"
     r"(?=\s+(?:of|in|on|for|that|which|is|was|are|were)\b|[,.;]|$)"),
    (r"\bdegree in\s+([A-Za-z][A-Za-z0-9.' &-]{2,40}?)"
     r"(?=\s+(?:from|at|in|and)\b|[,.;]|$)"),
    (r"\b(?:play|production|show)\s+(?:of\s+)?(?:the\s+)?"
     r"([A-Z][A-Za-z0-9.' -]{2,40}?)"
     r"(?=\s+(?:at|in|on|by)\b|[,.;]|$)"),
    (r"\b(?:is|was|are|were)\s+([A-Z][A-Za-z0-9.' -]{2,40}?)"
     r"(?=\s+(?:of|in|on|for|that|which)\b|[,.;]|$)"),
]


def _toks(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _content(text):
    return [w for w in _toks(text) if w not in _STOP and len(w) > 1]


def _qtype(question):
    ql = question.lower().strip()
    if re.match(r"^how (?:many|much|long|old|often)\b", ql):
        return "num"
    if re.match(r"^(?:when|what year|what date)\b", ql):
        return "date"
    if re.match(r"^(?:who|whom)\b", ql):
        return "who"
    if re.match(r"^where\b", ql):
        return "where"
    return "what"


def _extract(question, sentence):
    kind = _qtype(question)
    qc = set(_content(question))
    if kind == "num":
        for m in _NUM_RE.finditer(sentence):
            return m.group(0).strip(" ,.;")
    if kind == "date":
        for m in _DATE_RE.finditer(sentence):
            return m.group(0).strip(" ,.;")
    if kind == "who":
        for m in _CAP_RE.finditer(sentence):
            ws = _toks(m.group(0))
            if any(w not in qc for w in ws) \
                    and m.group(0).lower() not in ("i", "the", "a"):
                return m.group(0).strip(" ,.;")
    if kind == "where":
        m = re.search(
            r"\b(?:in|at|from|to|near)\s+"
            r"([A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,3})",
            sentence)
        if m:
            return m.group(1).strip(" ,.;")
    for pat in _EXPLICIT_PATTERNS:
        m = re.search(pat, sentence, re.I)
        if m:
            return m.group(1).strip(" ,.;")
    for m in _CAP_RE.finditer(sentence):
        ws = _toks(m.group(0))
        if ws and all(w not in qc for w in ws) \
                and not (len(ws) == 1
                         and ws[0] in ("the", "a", "an", "i", "my")):
            return m.group(0).strip(" ,.;")
    return None


def _sentences(doc):
    if not isinstance(doc, (bytes, bytearray, str)):
        try:
            doc = bytes(doc)
        except Exception:
            try:
                doc = doc[:]
            except Exception:
                doc = ""
    if isinstance(doc, (bytes, bytearray)):
        try:
            text = bytes(doc).decode("utf-8")
        except UnicodeDecodeError:
            text = bytes(doc).decode("latin-1")
    else:
        text = str(doc)
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("**") \
                or line.startswith("- "):
            continue
        line = re.sub(
            r"^(?:User|Assistant|Human|System|user|assistant|human|system)"
            r"\s*:\s*", "", line)
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if len(sent) > 15:
                out.append(sent)
    return out


def memory_span(question, doc, min_overlap=MIN_OVERLAP):
    """Return (answer_phrase, evidence_sentence) or None."""
    if not question or not doc:
        return None
    if not _PERSONAL_RE.search(question):
        return None
    qcontent = set(_content(question))
    if not qcontent:
        return None
    best_score, best_sentence = 0, None
    for sentence in _sentences(doc):
        score = len(qcontent & set(_content(sentence)))
        if score > best_score:
            best_score, best_sentence = score, sentence
    if best_score < min_overlap or best_sentence is None:
        return None
    candidate = _extract(question, best_sentence)
    if not candidate:
        return None
    return candidate, best_sentence
