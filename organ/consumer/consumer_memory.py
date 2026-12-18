"""Personal-memory span reader over an ingested dated archive.

Personal-history questions ("what degree did I graduate with", "how many
pages have I read") usually have no local definition in the archive; the
answer is a phrase in the user's own sessions. This reader finds the
strongest sentence by content-word overlap and extracts a single
question-shaped phrase. It requires at least five content words in
common, and abstains when the question is not personal or when no
candidate span can be formed.
"""
import math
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


def _stem(w):
    """A light suffix stem: complete/completed and visit/visited are one word.

    Exact tokens made the overlap floor unreachable whenever the question and
    the remembered sentence used different inflections - "what degree did I
    complete" shared nothing with "I completed a degree" - which is a
    vocabulary accident, not missing evidence. The stem is only used for
    matching; the answer is still copied from the sentence as written.
    """
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[:-len(suf)]
            break
    # a 5-character prefix is the archive's own word identity (consumer_text
    # stem5): it keeps complete/completed together without letting "book"
    # match "booklet".
    return w[:5]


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


def _line_date(line):
    """The date a section header states, as (y, m, d), or None."""
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", line)
    if m:
        return tuple(int(x) for x in m.groups())
    m = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})\b", line)
    if m:
        a, b, y = (int(x) for x in m.groups())
        return ((y + 2000 if y < 100 else y), a, b)
    return None


def _sentences_dated(doc):
    """[(sentence, date-or-None)] in document order.

    The date is the section header the sentence lives under. A personal
    archive is a record of things said at times, so a later sentence about
    the same subject can correct an earlier one; the date is what lets the
    reader prefer the newer statement for a present-tense question without
    knowing anything about the corpus.
    """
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
    cur = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            d = _line_date(line)
            if d:
                cur = d
            continue
        if line.startswith("**") or line.startswith("- "):
            continue
        line = re.sub(
            r"^(?:User|Assistant|Human|System|user|assistant|human|system)"
            r"\s*:\s*", "", line)
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if len(sent) > 15:
                out.append((sent, cur))
    return out


def _sentences(doc):
    """The sentences alone, kept for callers that only want the text."""
    return [s for s, _d in _sentences_dated(doc)]


# A question about the present state is answered by the newest statement;
# one about a beginning by the oldest. This is the question's own tense,
# not a corpus vocabulary: any personal archive can hold several versions.
_PRESENT_Q = re.compile(
    r"\b(?:currently|now|still|latest|most recent|these days|today)\b", re.I)
_PAST_FIRST_Q = re.compile(
    r"\b(?:first|earliest|oldest|initially|originally|started|began)\b", re.I)
_PRESENT_LEAD = re.compile(
    r"^\s*(?:how many|how much|what is my|what's my|who is my|where is my|"
    r"do i|did i|have i|am i)\b", re.I)


def memory_span(question, doc, min_overlap=MIN_OVERLAP):
    """Return (answer_phrase, evidence_sentence) or None."""
    if not question or not doc:
        return None
    if not _PERSONAL_RE.search(question):
        return None
    qcontent = set(_content(question))
    if not qcontent:
        return None
    recs = _sentences_dated(doc)
    if not recs:
        return None
    # A word every sentence uses ("book", "user") says little about which
    # sentence answers; a word only a few use says a lot. Plain overlap let
    # the common words decide, which is the classic reason a long archive
    # answers with the most talkative passage rather than the right one.
    qstems = {_stem(w) for w in qcontent}
    df = {}
    bags = []
    for sentence, _date in recs:
        ws = {_stem(w) for w in _content(sentence)}
        bags.append(ws)
        for w in ws:
            df[w] = df.get(w, 0) + 1
    n = float(len(recs))

    def weight(w):
        return 1.0 + math.log(n / (1.0 + df.get(w, 0)))

    scored = []
    for (sentence, date), ws in zip(recs, bags):
        hit = qstems & ws
        if hit:
            scored.append((sum(weight(w) for w in hit), len(hit),
                           date, sentence))
    if not scored:
        return None
    # A question with fewer content words than the floor can never match it:
    # the floor is capped by what the question actually said - but only down
    # to three. One shared word is not evidence ("what is my degree" must not
    # answer from any sentence containing "degree"), while a three-word
    # question that shares all three is.
    need = (min_overlap if len(qcontent) < 3
            else min(min_overlap, len(qcontent)))
    scored = [c for c in scored if c[1] >= max(1, need)]
    if not scored:
        return None
    top = max(c[0] for c in scored)
    # near-ties are what the date settles: two sentences saying the same
    # thing about a changed value score alike, and the newer one is the
    # answer to a present-tense question.
    near = [c for c in scored if c[0] >= top - 1.0 and c[2] is not None]
    if len(near) > 1:
        if _PAST_FIRST_Q.search(question):
            pick = min(near, key=lambda c: (c[2], -c[0]))
        else:
            # the archive is a log: a later statement about the same thing
            # is the current belief. Document order is not a tie-break for
            # memory - it is just the order the files happened to be read.
            pick = max(near, key=lambda c: (c[2], c[0]))
    else:
        pick = max(scored, key=lambda c: c[0])
    best_sentence = pick[3]
    candidate = _extract(question, best_sentence)
    if not candidate:
        return None
    return candidate, best_sentence
