"""Personal-memory reader over an ingested dated archive.

Personal-history questions ("what degree did I graduate with", "how many
pages have I read") usually have no local definition in the archive; the
answer is a phrase in the user's own sessions. This reader parses the dated
conversation archive into dated turns, ranks sentences against the question
by IDF-weighted overlap, extracts answer-shaped spans, and verifies the
winner before returning it.

General mechanisms only:
- dated segments: a session heading dates every turn under it, so a later
  statement can supersede an earlier one (knowledge updates) and relative
  dates ("last Sunday", "two months ago") resolve against the session date;
- role and tense weighting: a first-person user statement outranks an
  assistant's generic advice for questions about the user's own life, and
  assistant statements are preferred when the question asks what *you* said;
- span extraction: contiguous informative runs beside the question's own
  words, scored by shape (numbers, names, units, proximity), never by a
  table of known answers;
- aggregation: count/sum questions read every strongly matching segment,
  not just the top one;
- supersession: when several segments state a value for the same question,
  the latest dated one wins unless the question asks about the past.

It returns None (abstain) when no candidate span is grounded in evidence
that shares enough rare content with the question.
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
# Question-syntax words: they may score a sentence (a count question's
# evidence says "many") but they are never the answer.
_QWORDS = set(
    "many much long often old first last earliest latest earlier later "
    "currently current now still originally before after ago next previous "
    "recently total altogether combined average".split())
_PRONOUNS = set(
    "i me my mine we us our ours you your yours he him his she her hers it "
    "its they them their theirs this that these those there here".split())
_GENERIC = set(
    "sure okay ok yes no well great good nice thanks thank hi hello "
    "congratulations absolutely definitely certainly".split())
# Words that may sit inside a noun phrase without breaking it.
_NP_JOIN = set("of the and de van von for in on at with".split())
# Words a span may not end on.
_BAD_TAIL = set("of and or the a an to in on at for with by from as but".split())
_CONTRACTION = set("ve m s t re ll d".split())
_PRONOUN_FORMS = set("ive im ill youre youve weve".split())

_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
           "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
_MONTH_RE = (r"(?:january|february|march|april|may|june|july|august|"
             r"september|october|november|december)")

_DATE_RE = re.compile(
    r"\b(?:(?:%s)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:%s)(?:\s+\d{4})?"
    r"|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?"
    r"|\d{1,2}:\d{2}\s*(?:am|pm)?)"
    % (_MONTH_RE, _MONTH_RE), re.I)

_FREQ_RE = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|once|twice|daily|weekly|monthly)\s*(?:times?|x)?\s*(?:a|per|each|every)\s*"
    r"(?:day|week|month|year)\b", re.I)
_RANGE_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*[-\u2013]\s*\d+(?:\.\d+)?"
                       r"(?:\s*(?:hours?|minutes?|days?|weeks?|months?|years?|%))?", re.I)
_ORD_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:st|nd|rd|th)(?![A-Za-z])", re.I)

_DUR_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|a couple of|a few)\s+"
    r"(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?)\b", re.I)

_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\d[\d,]*(?:\.\d+)?|one|two|three|four|five|six|"
    r"seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s+(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?|times?"
    r"|items?|points?|percent|%|dollars?|pounds?))?(?![A-Za-z])",
    re.I)

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "eleven": 11, "twelve": 12}

_REL_DAY = {"yesterday": -1, "today": 0, "tomorrow": 1}

_TARGET_RE = re.compile(
    r"\b(?:what|which)\s+([a-z][a-z' -]{1,30}?)\s+(?:did|do|does|have|has|"
    r"had|am|is|was|were|will|would|can|could)\b")

_TYPE_WORDS = {
    "number": {"many", "much", "number", "count", "total"},
    "money": {"spend", "spent", "money", "worth", "cost", "paid", "pay",
              "price", "raise", "raised", "earn", "earned", "total"},
    "date": {"when", "date", "day", "year", "month", "time"},
    "time": {"time", "wake", "bed", "clock", "hour"},
    "duration": {"long", "duration", "hours", "minutes", "weeks", "days"},
    "place": {"where", "place", "location", "city", "store", "shop"},
    "person": {"who", "person", "someone"},
    "name": {"name", "called"},
    "color": {"color", "colour"},
    "speed": {"speed", "fast"},
    "size": {"size", "big", "large", "height", "weight"},
}
_TYPE_RX = {
    "money": re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*\s*(?:dollars|bucks|usd)\b", re.I),
    "date": _DATE_RE,
    "time": re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b", re.I),
    "duration": _DUR_RE,
    "speed": re.compile(r"\b\d+(?:\.\d+)?\s*(?:mbps|gbps|kbps|mph|km/h|g)\b", re.I),
    "size": re.compile(r"\b\d+(?:\.\d+)?\s*(?:inch(?:es)?|\"|cm|mm|ft|feet|kg|lbs?|gb|tb)\b", re.I),
    "color": re.compile(r"\b(?:red|blue|green|gray|grey|black|white|yellow|"
                        r"orange|purple|pink|brown|navy|beige|teal|gold|silver)\b", re.I),
    "number": _NUM_RE,
}


def expected_type(qa):
    low = qa["low"]
    toks = set(_toks(low))
    if qa["kind"] == "count":
        if re.search(r"how much|money|spend|cost|worth|pay", low):
            return "money"
        return "number"
    if qa["kind"] == "date":
        return "date"
    if qa["kind"] == "duration":
        return "duration" if re.search(r"how long", low) else "number"
    if qa["kind"] == "where":
        return "place"
    if qa["kind"] == "who":
        return "person"
    for t, words in _TYPE_WORDS.items():
        if toks & words:
            return t
    return "generic"


_CAP_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:'[a-z]+)?"
    r"(?:\s+(?:of|the|de|van|von|and)?\s*[A-Z][a-z0-9]+(?:'[a-z]+)?){0,4})\b")

_LOC_PREP = re.compile(r"\b(?:in|at|from|to|near|outside|inside|downtown)\s+",
                       re.I)


def _text(doc):
    if isinstance(doc, str):
        return doc
    if isinstance(doc, (bytes, bytearray)):
        try:
            return bytes(doc).decode("utf-8")
        except UnicodeDecodeError:
            return bytes(doc).decode("latin-1")
    try:
        return bytes(doc).decode("utf-8", "replace")
    except Exception:
        return str(doc)


def _toks(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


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
def _content(text, keep_qwords=False):
    out = []
    for w in _toks(text):
        if w in _STOP or len(w) < 2:
            continue
        if not keep_qwords and w in _QWORDS:
            continue
        out.append(w)
    return out


# --------------------------------------------------------------------------
# dated archive
# --------------------------------------------------------------------------

_DATE_HEAD = re.compile(
    r"^#\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s*\([A-Za-z]+\))?"
    r"(?:\s+(\d{1,2}):(\d{2}))?")
_ROLE_LINE = re.compile(r"^(User|Assistant|Human|System)\s*:\s*(.*)$", re.I)
# A conversation archive writes a turn as its own heading --
# "## 04 User (2023/05/21 (Sun) 13:14)" -- instead of a "User:" line.
# The heading carries both the speaker and the date, so it dates the turn
# it opens and needs no separate session line.
_TURN_HEAD = re.compile(
    r"^##\s+(?:\d+\s+)?(User|Assistant|Human|System)\s*\((.*)\)\s*$", re.I)
_ANY_DATE = re.compile(
    r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s*\([A-Za-z]+\))?"
    r"(?:\s+(\d{1,2}):(\d{2}))?")


class Segment:
    """One conversation turn, dated by the session heading above it."""
    __slots__ = ("date", "role", "text", "si")

    def __init__(self, date, role, text, si):
        self.date = date
        self.role = role
        self.text = text
        self.si = si

    def __repr__(self):
        return "Segment(%r, %r, %r)" % (self.date, self.role, self.text[:40])


def parse_archive(doc):
    """Dated turns: a heading with a date dates every turn under it.

    Two archive spellings are the same log: a prose/transcript archive with
    '# YYYY/MM/DD' section headings and 'User:' lines, and a conversation
    archive where each turn is a '## NN User (date)' heading. Both become
    dated segments, because a later turn can correct an earlier one in
    either.
    """
    segments = []
    date = None
    si = -1
    cur = None
    for raw in _text(doc).splitlines():
        line = raw.rstrip()
        if line.startswith("### "):
            si += 1
            continue
        m = _DATE_HEAD.match(line.strip())
        if m:
            y, mo, da = (int(x) for x in m.group(1, 2, 3))
            hh = int(m.group(4) or 0)
            mm = int(m.group(5) or 0)
            date = (y, mo, da, hh, mm)
            continue
        tm = _TURN_HEAD.match(line.strip())
        if tm:
            if cur is not None:
                segments.append(cur)
            dm = _ANY_DATE.search(tm.group(2))
            if dm:
                y, mo, da = (int(x) for x in dm.group(1, 2, 3))
                date = (y, mo, da, int(dm.group(4) or 0),
                        int(dm.group(5) or 0))
            cur = Segment(date, tm.group(1).lower(), "", si)
            continue
        if line.startswith("#"):
            dm = _ANY_DATE.search(line)
            if dm:
                y, mo, da = (int(x) for x in dm.group(1, 2, 3))
                date = (y, mo, da, int(dm.group(4) or 0),
                        int(dm.group(5) or 0))
                continue
        rm = _ROLE_LINE.match(line.strip())
        if rm:
            if cur is not None:
                segments.append(cur)
            cur = Segment(date, rm.group(1).lower(), rm.group(2), si)
            continue
        if cur is not None and line.strip():
            cur.text += "\n" + line.strip()
    if cur is not None:
        segments.append(cur)
    return segments


def _sentence_segments(segments):
    """(date, role, sentence, segment_index) for every sentence."""
    out = []
    for idx, seg in enumerate(segments):
        for sent in re.split(r"(?<=[.!?])\s+|\n+", seg.text):
            sent = sent.strip()
            if len(sent) > 12 and not re.fullmatch(r"[|\s:-]+", sent):
                out.append((seg.date, seg.role, sent, idx))
    return out


# --------------------------------------------------------------------------
# question analysis
# --------------------------------------------------------------------------

def analyze(question):
    q = " ".join(str(question).split())
    low = q.lower()
    a = {"q": q, "low": low}
    a["personal"] = bool(re.search(
        r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|we|we're|we've|our|us)\b", low))
    if re.match(r"^how (?:many|much)\b", low):
        a["kind"] = "count"
    elif re.match(r"^how (?:long|old)\b", low):
        a["kind"] = "duration"
    elif re.match(r"^(?:when|what year|what date|what time|which month)\b", low):
        a["kind"] = "date"
    elif re.match(r"^where\b", low):
        a["kind"] = "where"
    elif re.match(r"^(?:who|whom)\b", low):
        a["kind"] = "who"
    elif re.search(r"\b(?:recommend|suggest|advice|resources?|tips?)\b", low):
        a["kind"] = "preference"
    elif re.match(r"^(?:is|are|was|were|do|does|did|have|has|had|am|can|"
                  r"will|would|should)\b", low):
        a["kind"] = "yesno"
    elif re.match(r"^(?:which|what)\b.*\b(?:first|earliest|latest|last)\b", low):
        a["kind"] = "order"
    else:
        a["kind"] = "what"
    a["content"] = _content(q)
    a["content_q"] = _content(q, keep_qwords=True)
    a["stems"] = {_stem(w) for w in a["content"]}
    a["stems_q"] = {_stem(w) for w in a["content_q"]}
    a["tokens"] = set(_toks(q))
    a["numbers"] = {int(n) for n in re.findall(r"\b(\d{1,4})\b", q)}
    a["quoted"] = [m.strip() for m in re.findall(r"['\"]([^'\"]{2,60})['\"]", q)]
    a["caps"] = [c for c in (m.group(0) for m in re.finditer(
        r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)*\b", q))
        if c.lower() not in _STOP and c.lower() not in _PRONOUNS]
    a["source_hint"] = ("assistant" if re.search(
        r"\b(?:you|your|our (?:chat|conversation)|remind me|previous chat)\b", low)
        else "user")
    a["latest"] = bool(re.search(
        r"\b(?:currently|current|now|still|latest|most recent|these days)\b", low))
    a["earliest"] = bool(re.search(
        r"\b(?:first|earliest|original|originally|initially|initial|"
        r"previous|previously|used to|before|prior)\b", low))
    m = _TARGET_RE.search(low)
    a["target"] = m.group(1).strip() if m else ""
    a["etype"] = expected_type(a)
    if not a["target"]:
        m = re.match(r"^(?:where|who|when)\b", low)
        a["target"] = ""
    return a


# --------------------------------------------------------------------------
# evidence ranking
# --------------------------------------------------------------------------

def _idf(sentences):
    df = {}
    for _d, _r, sent, _i in sentences:
        for w in {_stem(t) for t in _toks(sent)}:
            df[w] = df.get(w, 0) + 1
    n = max(len(sentences), 1)
    return {w: math.log(1.0 + n / c) for w, c in df.items()}


def _sentence_stems(sent):
    return {_stem(t) for t in _toks(sent)}


def rank_evidence(sents, qa, idf, limit=40):
    """Score every sentence by IDF-weighted stem overlap with the question.

    The score is evidence about the QUESTION'S subject, not a bag-of-words
    similarity: a sentence that merely shares a common word with the
    question ranks far below one that shares the rare ones. First-person
    statements are what a question about the user's own life is answered by,
    so role weighs in; the assistant is preferred only when the question
    asks what it said.
    """
    want = qa["stems"]
    want_q = qa["stems_q"]
    target_st = {_stem(w) for w in _toks(qa["target"])} if qa["target"] else set()
    scored = []
    for date, role, sent, idx in sents:
        st = _sentence_stems(sent)
        hit = want & st
        if not hit:
            continue
        score = sum(idf.get(s, 0.1) for s in hit)
        score += 0.2 * sum(idf.get(s, 0.1) for s in (want_q - want) & st)
        for cap in qa["caps"] + qa["quoted"]:
            ctoks = [t for t in _toks(cap) if t not in _STOP]
            if ctoks and all(t in st for t in ctoks):
                # a named entity from the question is the strongest single
                # cue: the line that names it is about it, however many
                # topic words an intro sentence repeats
                score += 5.0 + 1.5 * len(ctoks)
        if target_st & st:
            score += 1.0
        if qa["source_hint"] == "assistant":
            score *= 1.3 if role == "assistant" else 0.9
        else:
            score *= 1.15 if role == "user" else 0.75
        # a list of recommendations is assistant prose, not a memory of the
        # user's life: many bullets/commas with few first-person statements
        if role == "assistant" and sent.count(",") > 8:
            score *= 0.7
        scored.append((score, len(hit), date, role, sent, idx))
    scored.sort(key=lambda x: (-x[0], x[2] or (0, 0, 0, 0, 0)))
    return scored[:limit]


# --------------------------------------------------------------------------
# span extraction
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
# Clause boundaries inside one sentence: a span that crosses one is a
# fragment of two thoughts, not an answer ("... on Spotify already, and I'm
# looking ..."). Dates and decimals keep their dots because only a dot
# followed by a space splits.
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:[;!?]|\.\s|,\s*(?:and|but|so|which|who|whom|because|although|"
    r"though|while|when|where|if|since|as)\b|\s+[-\u2013\u2014]{1,2}\s+)\s*",
    re.I)
_COPULA = {"is", "was", "are", "were", "am", "be", "been", "being"}
_NAME_VERB = {"called", "named", "titled", "dubbed", "known"}


class Tok:
    __slots__ = ("w", "low", "start", "end", "cls", "stem")

    def __init__(self, w, start, end, cls, stem):
        self.w = w
        self.low = w.lower()
        self.start = start
        self.end = end
        self.cls = cls
        self.stem = stem


def _clauses(sentence):
    out = []
    pos = 0
    for m in _CLAUSE_SPLIT.finditer(sentence):
        if m.start() > pos:
            out.append((pos, m.start()))
        pos = m.end()
    if pos < len(sentence):
        out.append((pos, len(sentence)))
    return out or [(0, len(sentence))]


def _classify(sentence, qa, lo=0, hi=None):
    hi = len(sentence) if hi is None else hi
    toks = []
    for m in _TOKEN_RE.finditer(sentence, lo, hi):
        w = m.group(0)
        low = w.lower()
        if low in _CONTRACTION and m.start() > 0 and sentence[m.start() - 1] in "'’":
            cls = "P"
        elif low.replace("'", "").replace("’", "") in _PRONOUN_FORMS:
            cls = "P"
        elif low in _QWORDS:
            cls = "Q"
        elif _stem(low) in qa["stems"]:
            cls = "Q"
        elif low in _PRONOUNS:
            cls = "P"
        elif low in _STOP:
            cls = "S"
        elif low in _GENERIC:
            cls = "G"
        else:
            cls = "N"
        toks.append(Tok(w, m.start(), m.end(), cls, _stem(low)))
    return toks


def _span_text(sentence, toks, i, j):
    return sentence[toks[i].start:toks[j].end]


def _span_quality(sentence, toks, i, j, qa, frame="run"):
    """How answer-shaped is toks[i:j] (inclusive) for this question.

    Specificity beats length: a number, a date, a unit or a proper name is
    what an answer looks like, while a long run of ordinary words is usually
    the surrounding prose ("already spent 10-12" is context around 12 hours).
    """
    words = [t.low for t in toks[i:j + 1]]
    if not words:
        return -99
    text = _span_text(sentence, toks, i, j)
    q = 0.0
    value_like = bool(
        _NUM_RE.search(text) or _DATE_RE.search(text) or _FREQ_RE.search(text)
        or _RANGE_RE.search(text) or _ORD_RE.search(text)
        or any(ch.isdigit() for ch in text))
    if value_like:
        q += 1.2
    elif text[:1].isupper():
        q += 0.9
    elif j > i:
        q += 0.4
    n_inf = sum(1 for t in toks[i:j + 1] if t.cls == "N")
    q += min(n_inf, 3) * 0.25
    if len(words) > 5:
        q -= 0.6 * (len(words) - 5)
    if words[-1] in _BAD_TAIL or words[0] in _CONTRACTION:
        q -= 3
    if toks[i].cls == "P" and toks[i].low != "i":
        q -= 2
    if any(w in _GENERIC for w in words):
        q -= 1.5
    if "|" in text or re.search(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", text):
        q -= 4
    if frame == "copula":
        q += 0.7
    elif frame == "name":
        q += 1.0
    elif frame == "loc":
        q += 0.5
    elif frame == "apposition":
        q += 0.8
    elif frame == "head":
        q += 0.8
    if frame == "loc" and qa["kind"] != "where" \
            and text.lower() in str(qa.get("q", "")).lower():
        # A place the question itself names is context ("at the state
        # university"), not the value being asked for.
        q -= 2.0
    n_q = sum(1 for t in toks[i:j + 1] if t.cls == "Q")
    q -= 0.45 * max(0, n_q - 1)
    qpos = [k for k, t in enumerate(toks) if t.cls == "Q"]
    if qpos:
        dist = min(abs(k - j) if k < i else abs(k - i) if k > j else 0
                   for k in qpos)
        q += max(0.0, 1.2 - dist / 8.0)
    kind = qa["kind"]
    et = qa.get("etype") or "generic"
    rx = _TYPE_RX.get(et)
    if rx is not None:
        if rx.search(text):
            q += 1.5
        elif et in ("number", "money", "date", "time", "duration", "speed",
                    "size"):
            q -= 0.6
    elif et in ("place", "person", "name"):
        if frame in ("loc", "copula", "name"):
            q += 0.6
    if kind == "where":
        pre = sentence[:toks[i].start].rstrip().lower()
        if _LOC_PREP.search(pre[-24:] + " "):
            q += 1.5
        elif frame == "loc":
            q += 0.5
    if kind == "count":
        if _NUM_RE.fullmatch(text.strip()):
            q += 2.0
        elif _NUM_RE.search(text):
            q += 0.3
        if len(words) > 5:
            q -= 0.8
    if kind == "date":
        if _DATE_RE.search(text):
            q += 1.5
    if kind == "duration":
        if _DUR_RE.search(text) or _FREQ_RE.search(text) \
                or _NUM_RE.fullmatch(text.strip()):
            q += 1.2
    if kind == "who":
        if text[:1].isupper() and not any(w in _PRONOUNS for w in words):
            q += 0.8
    if qa["target"]:
        tgt = {_stem(w) for w in _toks(qa["target"])}
        if tgt & {t.stem for t in toks[i:j + 1]}:
            q += 0.8
    return q


def _runs(toks, qa):
    """Informative runs inside one clause, trimmed to phrase edges."""
    n = len(toks)
    out = []
    i = 0
    while i < n:
        if toks[i].cls not in ("N", "Q", "G"):
            i += 1
            continue
        j = i
        k = i + 1
        while k < n:
            t = toks[k]
            if t.cls in ("N", "Q", "G"):
                j = k
                k += 1
                continue
            if t.cls == "S" and t.low in _NP_JOIN and k + 1 < n \
                    and toks[k + 1].cls in ("N", "Q"):
                k += 1
                continue
            break
        lo = i
        while lo > 0 and toks[lo - 1].cls == "S" and toks[lo - 1].low in (
                "a", "an", "the", "my", "our", "your", "some", "new", "other"):
            lo -= 1
        while lo <= j and toks[lo].cls in ("Q", "P", "G", "S"):
            lo += 1
        while j >= lo and (toks[j].cls in ("Q", "P", "G", "S")
                           or toks[j].low in _BAD_TAIL):
            j -= 1
        if lo <= j:
            out.append((lo, j))
        i = max(j + 1, i + 1)
    return out


_APPOS_RE = re.compile(
    r"(?:[-–—]|\bwhich (?:is|was|makes?|brings?|means?)\b|"
    r"\bthat (?:is|was|makes?|brings?)\b|\btotal(?:s|ing)?\s+(?:to|of|is)\b)"
    r"\s*([^.;!?]{2,60})")


def _frame_spans(sentence, toks, qa):
    """Spans bound by an explicit frame: copula complements, naming verbs and
    locative prepositional objects. Frames are the grammar of an answer, so
    they are preferred over a bare run beside the cue."""
    out = []
    n = len(toks)
    qstems = {_stem(w) for w in qa.get("content", [])}
    for k, t in enumerate(toks):
        if t.low in _COPULA or t.low in _NAME_VERB:
            j = k + 1
            while j < n and toks[j].cls == "S" and toks[j].low in (
                    "a", "an", "the", "my", "our", "your", "some", "new",
                    "other", "of", "in", "from", "at"):
                j += 1
            if j >= n or toks[j].cls not in ("N", "Q"):
                continue
            e = j
            while e + 1 < n:
                nt = toks[e + 1]
                if nt.cls in ("N", "Q", "G"):
                    e += 1
                elif nt.cls == "S" and nt.low in _NP_JOIN and e + 2 < n \
                        and toks[e + 2].cls in ("N", "Q"):
                    e += 1
                else:
                    break
            frame = "name" if t.low in _NAME_VERB else "copula"
            out.append((j, e, frame))
        if t.low in ("in", "at", "from", "to", "near") and k + 1 < n:
            j = k + 1
            while j < n and toks[j].cls == "S" and toks[j].low in (
                    "a", "an", "the", "my", "our", "your", "some", "new"):
                j += 1
            if j >= n or toks[j].cls not in ("N", "Q"):
                continue
            e = j
            while e + 1 < n:
                nt = toks[e + 1]
                if nt.cls in ("N", "Q", "G"):
                    e += 1
                elif nt.cls == "S" and nt.low in _NP_JOIN and e + 2 < n \
                        and toks[e + 2].cls in ("N", "Q"):
                    e += 1
                else:
                    break
            out.append((j, e, "loc"))
        # "a degree in Economics", "my major is in CS": the question's own
        # noun followed by in/of names the value, independent of any tool
        if t.low in ("in", "of") and k > 0 \
                and _stem(toks[k - 1].low) in qstems and k + 1 < n:
            j = k + 1
            while j < n and toks[j].cls == "S" and toks[j].low in (
                    "a", "an", "the", "my", "our", "your", "some", "new"):
                j += 1
            if j < n and toks[j].cls in ("N", "Q"):
                e = j
                while e + 1 < n:
                    nt = toks[e + 1]
                    if nt.cls in ("N", "Q", "G"):
                        e += 1
                    elif nt.cls == "S" and nt.low in _NP_JOIN and e + 2 < n \
                            and toks[e + 2].cls in ("N", "Q"):
                        e += 1
                    else:
                        break
                out.append((j, e, "head"))
    return out


def candidate_spans(sentence, qa, limit=14):
    """Answer-shaped spans in one sentence, best first."""
    out = []
    seen = set()
    for lo, hi in _clauses(sentence):
        toks = _classify(sentence, qa, lo, hi)
        if not toks:
            continue
        frames = _frame_spans(sentence, toks, qa)
        spans = [(i, j, "run") for i, j in _runs(toks, qa)] + frames
        for i, j, frame in spans:
            text = _span_text(sentence, toks, i, j)
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            qv = _span_quality(sentence, toks, i, j, qa, frame)
            if qv > 0:
                out.append((qv, text, toks[i].start, toks[j].end))
    # standalone numbers/dates the run walker may have folded into a span
    for rx, base in ((_NUM_RE, 0.5), (_DATE_RE, 0.8)):
        for m in rx.finditer(sentence):
            p = m.group(0).strip()
            if not p or any(p in o[1] for o in out):
                continue
            qv = base
            if qa["kind"] in ("count", "duration", "date"):
                qv += 1.0
            out.append((qv, p, m.start(), m.end()))
    out.sort(key=lambda x: (-x[0], -len(x[1])))
    return out[:limit]


def _explicit_value(sentence, qa):
    """Patterns that state a value directly about the question's target."""
    out = []
    tgt = qa["target"]
    if tgt:
        pats = [
            r"\b(?:my|our|the)\s+" + re.escape(tgt) + r"\s+(?:is|was|are|were)"
            r"\s+([^.;!?]{2,60})",
            r"\b" + re.escape(tgt) + r"\s+(?:is|was|are|were)\s+([^.;!?]{2,60})",
            r"\b" + re.escape(tgt) + r"\s+(?:of|in)\s+([^.;!?]{2,50}?)"
            r"(?=\s+(?:at|from|in|on|for|with|during)\b|[.;!?]|$)",
        ]
        for p in pats:
            for m in re.finditer(p, sentence, re.I):
                out.append((1.5, m.group(1).strip()))
    for m in re.finditer(r"\b(?:I|I've|I'm)\s+(?:have|had|got|own)\s+"
                         r"([^.;!?]{2,60})", sentence, re.I):
        out.append((0.8, m.group(1).strip()))
    return out


# --------------------------------------------------------------------------
# dates
# --------------------------------------------------------------------------

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
             "saturday", "sunday"]
_REL_UNIT = {"day": 1, "week": 7, "month": 30, "year": 365, "hour": 0}
_REL_RX = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"a few|a couple of)\s+(days?|weeks?|months?|years?)\s+(ago|before|later|after)\b",
    re.I)
_LAST_RX = re.compile(r"\b(last|this|next)\s+(%s|week|month|year|weekend)\b"
                      % "|".join(_WEEKDAYS), re.I)


def _num_value(s):
    s = s.lower()
    if s in _NUM_WORDS:
        return _NUM_WORDS[s]
    if s == "a few":
        return 3
    if s == "a couple of":
        return 2
    try:
        return int(s)
    except ValueError:
        return None


def _mk_date(y, mo, da):
    import datetime
    try:
        return datetime.datetime(y, mo, da)
    except ValueError:
        return None


def _base_ymd(base):
    return base[:3] if base else None


def parse_dates(text, base=None):
    """Explicit and relative dates in text, resolved against the segment date."""
    import datetime
    out = []
    by = _base_ymd(base)
    bdt = _mk_date(*by) if by else None
    for m in re.finditer(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", text):
        dt = _mk_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if dt:
            out.append((m.start(), dt, m.group(0)))
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", text):
        mo, da = int(m.group(1)), int(m.group(2))
        y = m.group(3)
        if y:
            y = int(y)
            y = y + 2000 if y < 100 else y
        elif bdt:
            y = bdt.year
        else:
            continue
        dt = _mk_date(y, mo, da)
        if dt:
            out.append((m.start(), dt, m.group(0)))
    months = _MONTH_RE
    for m in re.finditer(r"\b(%s)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?"
                         % months, text, re.I):
        mo = _MONTHS[m.group(1).lower()[:3]]
        y = int(m.group(3)) if m.group(3) else (bdt.year if bdt else None)
        if y:
            dt = _mk_date(y, mo, int(m.group(2)))
            if dt:
                out.append((m.start(), dt, m.group(0)))
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(%s)"
                         r"(?:\s+(\d{4}))?" % months, text, re.I):
        mo = _MONTHS[m.group(2).lower()[:3]]
        y = int(m.group(3)) if m.group(3) else (bdt.year if bdt else None)
        if y:
            dt = _mk_date(y, mo, int(m.group(1)))
            if dt:
                out.append((m.start(), dt, m.group(0)))
    if bdt:
        for m in _REL_RX.finditer(text):
            n = _num_value(m.group(1))
            unit = m.group(2).lower().rstrip("s")
            if n is None or unit not in _REL_UNIT:
                continue
            delta = datetime.timedelta(days=n * _REL_UNIT[unit])
            sign = -1 if m.group(3).lower() in ("ago", "before") else 1
            out.append((m.start(), bdt + sign * delta, m.group(0)))
        for m in _LAST_RX.finditer(text):
            word, what = m.group(1).lower(), m.group(2).lower()
            sign = {"last": -1, "this": 0, "next": 1}[word]
            if what in _WEEKDAYS:
                wd = _WEEKDAYS.index(what)
                delta = (bdt.weekday() - wd) % 7
                dt = bdt - datetime.timedelta(days=delta)
                if word == "next":
                    dt += datetime.timedelta(days=7)
                out.append((m.start(), dt, m.group(0)))
            elif what == "week":
                out.append((m.start(), bdt + datetime.timedelta(days=7 * sign),
                            m.group(0)))
            elif what == "weekend":
                delta = (bdt.weekday() - 5) % 7
                out.append((m.start(), bdt - datetime.timedelta(days=delta)
                            + datetime.timedelta(days=7 * sign), m.group(0)))
            elif what == "month":
                out.append((m.start(), bdt + datetime.timedelta(days=30 * sign),
                            m.group(0)))
            elif what == "year":
                out.append((m.start(), bdt + datetime.timedelta(days=365 * sign),
                            m.group(0)))
        for word, delta in _REL_DAY.items():
            for m in re.finditer(r"\b%s\b" % word, text):
                out.append((m.start(), bdt + datetime.timedelta(days=delta),
                            m.group(0)))
    out.sort()
    return out


# --------------------------------------------------------------------------
# temporal reasoning
# --------------------------------------------------------------------------

_OPT_STRIP = set("the a an my our i did do was were have had".split())


def _tail_option(part):
    words = [w for w in re.split(r"\s+", part.strip(" ,.?!;:")) if w]
    if len(words) > 5:
        words = words[-5:]
    while words and words[0].lower() in ("the", "a", "an", "or", "and"):
        words = words[1:]
    return " ".join(words)


def _options(qa):
    """The two alternatives a comparison question names, in question order."""
    q = qa["q"]
    quoted = re.findall(r"['\"]([^'\"]{2,60})['\"]", q)
    if len(quoted) >= 2:
        return [quoted[0], quoted[1]]
    m = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)\s*\??$", q, re.I)
    if m:
        return [_tail_option(m.group(1)), _tail_option(m.group(2))]
    m = re.search(r"\bbefore\s+(.+?)\s+did\s+(.+?)\s*\??$", q, re.I)
    if m:
        return [_tail_option(m.group(1)), _tail_option(m.group(2))]
    if " or " in q:
        left, right = re.split(r"\s+or\s+", q, maxsplit=1)
        return [_tail_option(left), _tail_option(right)]
    return []


def _option_stems(option):
    return {_stem(w) for w in _content(option)}


def _event_mentions(option, sents, q_stems):
    """Dated mentions of an event named by option, best first.

    The option's own words find the sentence; the rest of the question
    decides between its mentions ("take care of" + "February" picks the
    service visit over an incidental ride), and an explicit date in the
    sentence is the event's date while the session date is the fallback.
    """
    want = _option_stems(option)
    if not want:
        return []
    out = []
    for date, role, sent, idx in sents:
        st = _sentence_stems(sent)
        hit = want & st
        if not hit:
            continue
        cov = len(hit) / float(len(want))
        ctx = len(q_stems & st) / float(max(len(q_stems), 1))
        score = cov + 0.6 * ctx
        if option.lower() in sent.lower():
            score += 0.6
        dates = parse_dates(sent, date)
        if dates:
            dt = dates[0][1]
            score += 0.5
        elif date:
            dt = _mk_date(*_base_ymd(date))
        else:
            continue
        if dt:
            out.append((score, dt, sent))
    out.sort(key=lambda x: (-x[0], x[1]))
    return out


def _pair_dates(m1, m2):
    """Best (score, d1, s1, d2, s2) using distinct dates when possible."""
    if not m1 or not m2:
        return None
    best = None
    for a in m1[:4]:
        for b in m2[:4]:
            if a[1] == b[1] and len(m1) > 1 and len(m2) > 1:
                continue
            sc = a[0] + b[0]
            if best is None or sc > best[0]:
                best = (sc, a[1], a[2], b[1], b[2])
    return best


def _fmt_duration(days):
    if days >= 28 and days % 7 == 0:
        weeks = days // 7
        if weeks >= 8 and weeks % 4 == 0:
            return "%d months" % (weeks // 4)
        return "%d weeks" % weeks
    if days >= 14 and days % 7 == 0:
        return "%d weeks" % (days // 7)
    return "%d days" % days


def temporal_answer(qa, sents):
    """Order, interval and elapsed-time questions over dated events."""
    low = qa["low"]
    opts = _options(qa)
    if len(opts) < 2:
        return None
    q_stems = qa["stems"]
    pair = _pair_dates(_event_mentions(opts[0], sents, q_stems),
                       _event_mentions(opts[1], sents, q_stems))
    if not pair:
        return None
    _ps, d1, s1, d2, s2 = pair
    if re.search(r"\b(?:which|who|what)\b.*\b(?:first|earliest)\b|\bfirst,", low) \
            or re.search(r"did i\b.*\bfirst\b", low):
        pick = opts[0] if d1 < d2 else opts[1]
        return pick, (s1 if d1 < d2 else s2)
    if re.search(r"\b(?:which|who|what)\b.*\b(?:last|latest|most recent)\b", low):
        pick = opts[0] if d1 > d2 else opts[1]
        return pick, (s1 if d1 > d2 else s2)
    if re.search(r"\bhow many (?:days|weeks|months)\b", low):
        days = abs((d1 - d2).days)
        if re.search(r"\bweeks\b", low):
            return "%d weeks" % max(1, round(days / 7.0)), s1 + " " + s2
        if re.search(r"\bmonths\b", low):
            return "%d months" % max(1, round(days / 30.0)), s1 + " " + s2
        return "%d days" % days, s1 + " " + s2
    if re.search(r"\bhow long\b", low):
        days = abs((d1 - d2).days)
        return _fmt_duration(days), s1 + " " + s2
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
# --------------------------------------------------------------------------
# counting and aggregation
# --------------------------------------------------------------------------

_UNIT_WORDS = {"hour", "day", "week", "month", "year", "minute", "dollar",
               "time", "item", "point", "percent", "mile", "km", "page"}


def _counted_stems(qa):
    """Stems of the noun phrase being counted in 'how many X'."""
    m = re.search(r"how (?:many|much)\s+(.+?)(?:\s+(?:did|do|does|have|has|"
                  r"had|in|on|for|this|last|past|from|were|was|am|is|are|of my|"
                  r"to|since|at|by)\b|\?|$)", qa["low"])
    if not m:
        return set(), set()
    words = _content(m.group(1))
    unit = {_stem(w) for w in words if w.rstrip("s") in _UNIT_WORDS}
    return {_stem(w) for w in words}, unit


def count_answer(qa, ranked):
    """The number the archive states for the thing being counted.

    A count question is answered by the statement that counts the same
    noun, not by any nearby number: the number must sit within three words
    of the counted noun (or its unit), and when several statements exist the
    best-supported one wins while sums add up only when asked for a total.
    """
    counted, unit = _counted_stems(qa)
    if not counted:
        return None
    want_sum = bool(re.search(r"\b(?:total|altogether|combined|in total|sum)\b",
                              qa["low"]))
    top = ranked[0][0]
    found = []
    for score, hits, date, role, sent, idx in ranked[:25]:
        if score < 0.5 * top:
            break
        st = _sentence_stems(sent)
        if not (counted & st):
            continue
        for m in _NUM_RE.finditer(sent):
            raw = m.group(0).strip()
            n = _num_value(raw.split()[0].rstrip(","))
            if n is None:
                try:
                    n = int(float(raw.split()[0].replace(",", "")))
                except ValueError:
                    continue
            tail = sent[m.end():m.end() + 40]
            tail_st = {_stem(w) for w in _toks(tail)}
            near = bool((counted | unit) & tail_st)
            if not near and not _NUM_RE.fullmatch(raw.strip()):
                continue
            if not near:
                continue
            found.append((score + (0.5 if near else 0), n, raw, sent, date))
    if not found:
        return None
    if want_sum:
        total = sum(f[1] for f in found)
        return str(total), found[0][3]
    found.sort(key=lambda f: (-f[0], f[4] or (0, 0, 0, 0, 0)))
    best = found[0]
    # several statements count the same thing on different dates: the newest
    # is the current number unless an older one is explicitly larger and the
    # question asks about the past
    if not qa["earliest"]:
        same = [f for f in found if f[1] != best[1] and f[0] >= 0.85 * best[0]]
        if same and same[0][4] and best[4] and same[0][4] > best[4]:
            best = same[0]
    return str(best[1]), best[3]


# --------------------------------------------------------------------------
# preference questions
# --------------------------------------------------------------------------

_PREF_RX = re.compile(
    r"\b(?:i (?:like|love|enjoy|prefer|use|have|own|work with|switched to|"
    r"stick to)|i've been (?:using|loving|enjoying)|my favorite|"
    r"i'm (?:using|a fan of)|thanks to)\s+([^.;!?]{2,60})", re.I)


def preference_answer(qa, ranked):
    """What the user would prefer, from what they said they use and like.

    A recommendation question is answered by the person's own stated
    preferences, not by a shipped fact: collect the entities named in
    preference statements near the question's topic and name the strongest.
    """
    topic = qa["stems"]
    ents = {}
    ev = {}
    for score, hits, date, role, sent, idx in ranked[:24]:
        if role != "user":
            continue
        for m in _PREF_RX.finditer(sent):
            tail = m.group(1)
            for cm in _CAP_RE.finditer(tail):
                p = cm.group(0).strip()
                if p.lower() in _STOP or p.lower() in _PRONOUNS or len(p) < 2:
                    continue
                ents[p] = ents.get(p, 0.0) + score
                ev.setdefault(p, sent)
        if topic:
            for cm in _CAP_RE.finditer(sent):
                p = cm.group(0).strip()
                if p.lower() in _STOP or p.lower() in _PRONOUNS or len(p) < 2:
                    continue
                ents[p] = ents.get(p, 0.0) + 0.2 * score
                ev.setdefault(p, sent)
    if not ents:
        return None
    best = max(ents, key=ents.get)
    return ("You would prefer suggestions about %s." % best), ev.get(best, "")


# --------------------------------------------------------------------------
# answer selection
# --------------------------------------------------------------------------

def _clean(phrase):
    phrase = phrase.strip(" \t\n\r,.;:!?\"'`()[]{}")
    phrase = re.sub(r"\s+", " ", phrase)
    return phrase


_HEDGE = {"around", "about", "roughly", "approximately", "actually", "really",
          "just", "also", "still", "only", "probably", "maybe", "definitely"}
_TRAIL_TIME = re.compile(
    r"\s+(?:(?:on|in|at|during)\s+)?(?:last|this|next|that)\s+"
    r"(?:week|weekend|month|year|night|morning|evening|sunday|monday|tuesday|"
    r"wednesday|thursday|friday|saturday|time|spring|summer|fall|winter)\b"
    r"(?:\s+[a-z0-9,]+){0,3}$|\s+(?:yesterday|today|recently|lately|ago)$",
    re.I)


def _trim_value(text, qa):
    """Cut a span to its value: no table cells, no leading hedge/verb, no
    trailing time modifier (unless the answer IS a time)."""
    text = text.split("|")[0].strip()
    text = re.sub(r"\s+", " ", text)
    words = text.split()
    while len(words) > 1 and words[0].lower() in _HEDGE:
        words = words[1:]
    if qa["kind"] not in ("date", "duration"):
        trimmed = _TRAIL_TIME.sub("", " ".join(words))
        if trimmed.strip() and len(trimmed.split()) >= 1:
            words = trimmed.split()
    text = " ".join(words).strip(" ,.;:-")
    # a typed value inside a longer run ("5K with 25:50") is the value
    et = qa.get("etype") or "generic"
    rx = _TYPE_RX.get(et)
    if rx is not None and text:
        m = rx.search(text)
        if m and m.group(0).strip() and len(m.group(0).split()) < len(text.split()):
            text = m.group(0).strip(" ,.;:-")
    return text


def _key(value):
    v = value.lower()
    v = re.sub(r"^(?:a|an|the|my|our|your)\s+", "", v)
    return re.sub(r"[^a-z0-9 ]", "", v).strip()


def _neighbour_map(segments):
    """segment index -> the reply/statement it answers (same session)."""
    out = {}
    for i, seg in enumerate(segments):
        for j in (i + 1, i - 1):
            if 0 <= j < len(segments) and segments[j].si == seg.si \
                    and segments[j].role != seg.role:
                out[i] = j
                break
    return out


def best_answer(qa, ranked, idf=None, segments=None):
    """Pick one verified (value, sentence) from ranked evidence, or None."""
    if not ranked:
        return None
    top = ranked[0][0]
    pool = [r for r in ranked[:14] if r[0] >= 0.4 * top]
    raw = []
    for score, hits, date, role, sent, idx in pool:
        for qv, text, _i, _j in candidate_spans(sent, qa):
            value = _trim_value(_clean(text), qa)
            if value:
                raw.append([score, value, sent, date, role, qv])
        for b, text in _explicit_value(sent, qa):
            value = _trim_value(_clean(text), qa)
            if value:
                raw.append([score, value, sent, date, role, b])
    if not raw:
        return None
    # cross-sentence support: a value the archive states more than once is a
    # better answer than a one-off fragment, and this is what lets a weakly
    # matching sentence ("... my undergrad in CS from UCLA") beat a strongly
    # matching distractor that is never repeated.
    neighbours = _neighbour_map(segments) if segments else {}
    pair_ok = {}
    if neighbours:
        for c in raw:
            k = _key(c[1])
            if not k or len(k) < 3:
                continue
            if k in pair_ok:
                continue
            pair_ok[k] = 0.0
            for score, hits, date, role, sent, idx in pool:
                other = neighbours.get(idx)
                if other is None:
                    continue
                if k in _key(segments[other].text):
                    pair_ok[k] = 1.0
                    break
    support = {}
    for c in raw:
        k = _key(c[1])
        if k and (len(k.split()) > 1 or any(ch.isdigit() for ch in k)):
            support.setdefault(k, 0.0)
    for k in support:
        support[k] = sum(r[0] for r in pool if k in _key(r[4]))
    cands = []
    for score, value, sent, date, role, qv in raw:
        k = _key(value)
        if not k:
            continue
        sup = 0.12 * min(support.get(k, 0.0), 12.0)
        final = 0.5 * score + 1.5 * qv + sup + 0.8 * pair_ok.get(k, 0.0)
        cands.append((final, value, sent, date, role, qv, score))
    cands.sort(key=lambda c: -c[0])
    # supersession: when the archive states different values for the same
    # question at different dates, the question's tense picks the current one
    head = cands[0]
    near = [c for c in cands[1:] if c[0] >= 0.85 * head[0]
            and c[5] >= 0.8 and c[3] is not None and head[3] is not None
            and _key(c[1]) != _key(head[1])]
    if near:
        # a conflict: the same question has several stated values on
        # different dates, so the newest statement is the current fact and
        # the oldest is the original one - the question's tense decides,
        # and past tense ("first", "originally", "previous") is explicit.
        dated = sorted([head] + near,
                       key=lambda c: c[3], reverse=not qa["earliest"])
        if dated[0][5] >= 0.8:
            head = dated[0]
    if head[5] < 0.4:
        return None
    return head[1], head[2]


def memory_span(question, doc, min_overlap=MIN_OVERLAP):
    """Return (answer_phrase, evidence_sentence) or None."""
    if not question or doc is None:
        return None
    qa = analyze(question)
    segments = parse_archive(doc)
    if not segments:
        return None
    # a dated multi-turn conversation IS the user's own history even when the
    # question leaves the pronoun out ("how many days between X and Y?"); a
    # flat document is only personal when the question says so
    if not qa["personal"] and not any(seg.date for seg in segments):
        return None
    sents = _sentence_segments(segments)
    if not sents:
        return None
    idf = _idf(sents)
    ranked = rank_evidence(sents, qa, idf)
    if not ranked:
        return None
    if qa["kind"] == "preference":
        p = preference_answer(qa, ranked)
        if p:
            return p
    if qa["kind"] in ("order", "duration", "count") or re.search(
            r"\bhow many (?:days|weeks|months)\b|\bwhich\b.*\bfirst\b",
            qa["low"]):
        t = temporal_answer(qa, sents)
        if t:
            return t
        if qa["kind"] == "count":
            c = count_answer(qa, ranked)
            if c:
                return c
    best = ranked[0]
    n_stem = len(qa["stems"])
    need = 1 if n_stem <= 2 else min(min_overlap, max(2, (n_stem + 1) // 2))
    if best[1] < need:
        return None
    # subject presence: the question's RAREST words are what it is about, so
    # at least one of them must appear in the best evidence. A near-miss
    # archive (it mentions a cat, not the hamster asked about) matches only
    # common words and must be refused, not answered with the nearest thing.
    if qa["stems"] and idf:
        vals = sorted(idf.get(st, max(idf.values()) if idf else 1.0)
                      for st in qa["stems"])
        cut = vals[-(len(vals) + 2) // 3]
        rare = {st for st in qa["stems"]
                if idf.get(st, max(idf.values()) if idf else 1.0) >= cut}
        if rare and not (rare & _sentence_stems(best[4])):
            return None
    return best_answer(qa, ranked, idf, segments)
